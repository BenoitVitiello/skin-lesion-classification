import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from scripts.paired_comparison import DELTA, compare_runs
from src import config
from src.provenance import build_inference_protocol, sha256_file


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cnn = Path(tmp.name) / "cnn"
        self.eff = Path(tmp.name) / "eff"
        # Two images of the same melanoma lesion, one per other test lesion.
        labels = [0, 0, 0, 1, 1, 2, 3, 4, 5, 6]
        self.splits = pd.DataFrame({
            "image_id": [f"private_{i}" for i in range(len(labels))],
            "lesion_id": ["train", "val", *[f"cluster_{k}" for k in labels[2:]]],
            "label": labels, "dx": [config.INDEX_TO_CLASS[k] for k in labels],
            "age": 50, "sex": "female", "localization": "back", "dx_type": "histo",
            "split": ["train", "val"] + ["test"] * 8,
        })
        self.imperfect = [0, 3, 3, 2, 3, 4, 5, 6]
        self.write_run(self.cnn, self.imperfect)

    def write_run(self, path, predictions, *, size=160, scaling="enabled"):
        path.mkdir()
        transfer = path == self.eff
        splits = self.splits.assign(image_path=str(path))
        frame = splits.loc[splits["split"] == "test"].rename(columns={"label": "true_label"})
        frame["pred_label"] = predictions
        for i, name in config.INDEX_TO_CLASS.items():
            frame[f"prob_{name}"] = (frame["pred_label"] == i).astype(float)
        if transfer:
            frame = frame.iloc[::-1]
            splits = splits.iloc[::-1]
        splits.to_csv(path / "splits.csv", index=False)
        frame.to_csv(path / "predictions_test.csv", index=False)

        protocol = build_inference_protocol(
            model_records=[{"name": path.name, "sha256": path.name}], tta_rounds=0,
            image_size=size, resize_mode="pad", use_tabular=False,
            class_to_index=config.CLASS_TO_INDEX, tabular_preprocessor_sha256=None,
            tta_scheme="dihedral_v2", tta_views=["identity"],
        )
        split_hash = sha256_file(path / "splits.csv")
        calibration = {
            "protocol_fingerprint": protocol["fingerprint"], "calibrated_on": "validation",
            "validation_split_manifest_sha256": split_hash,
            "inference_scales": {"enabled": True, "scales": [1.0] * config.NUM_CLASSES},
            "temperature_calibration": {"enabled": False},
        }
        (path / "postprocessing.json").write_text(json.dumps(calibration), encoding="utf-8")
        run = {
            "model_type": "transfer" if transfer else "custom_cnn", "backbone": "efficientnetb0",
            "class_to_index": config.CLASS_TO_INDEX, "finalized": True, "schema_version": 7,
            "final_inference": {"protocol_fingerprint": protocol["fingerprint"]},
            "provenance": {"split_manifest_sha256": split_hash,
                           "postprocessing_sha256": sha256_file(path / "postprocessing.json")},
        }
        test = {
            "postprocessing_status": "matched_finalized_protocol", "inference_protocol": protocol,
            "inference_scaling": scaling, "temperature_calibration": "disabled",
            "confusion_matrix": confusion_matrix(frame["true_label"], frame["pred_label"]).tolist(),
        }
        (path / "run_config.json").write_text(json.dumps(run), encoding="utf-8")
        (path / "test_metrics.json").write_text(json.dumps(test), encoding="utf-8")

    def test_paired_draws_align_predictions_by_image_id(self):
        self.write_run(self.eff, self.imperfect)
        summary = compare_runs(self.cnn, self.eff, replicates=100)
        self.assertEqual((summary["n_images"], summary["n_lesions"]), (8, 7))
        accuracy = summary["comparison"][DELTA]["accuracy"]
        self.assertEqual([accuracy[k] for k in ("estimate", "lower", "upper")], [0.0] * 3)
        serialized = json.dumps(summary, allow_nan=False)
        for private in ("private_", "cluster_", str(self.cnn.parent)):
            self.assertNotIn(private, serialized)

    def test_delta_is_efficientnet_minus_cnn_with_exact_class_recall(self):
        self.write_run(self.eff, self.splits["label"].iloc[2:])
        summary = compare_runs(self.cnn, self.eff, replicates=100)
        self.assertEqual(summary, compare_runs(self.cnn, self.eff, replicates=100))
        self.assertEqual(
            summary["correct_predictions"],
            {"both": 6, "custom_cnn_only": 0, "efficientnetb0_only": 2, "neither": 0},
        )
        delta = summary["comparison"][DELTA]
        self.assertAlmostEqual(delta["accuracy"]["estimate"], 2 / 8)
        self.assertAlmostEqual(delta["balanced_accuracy"]["estimate"], 1 / 7)
        self.assertAlmostEqual(delta["macro_f1"]["estimate"], 1.5 / 7)
        self.assertAlmostEqual(delta["malignant_class_recall"]["estimate"], 1 / 3)
        self.assertLess(delta["malignant_class_recall"]["valid_replicates"], 100)
        # Each draw of seven lesions contains k melanoma lesions with two images each.
        counts = np.random.default_rng(20260907).integers(7, size=(100, 7))
        k = (counts == 1).sum(axis=1)
        self.assertAlmostEqual(delta["accuracy"]["upper"], np.quantile(2 * k / (7 + k), 0.975))

    def test_mismatch_outside_test_partition_is_rejected(self):
        self.splits.loc[[0, 1], "split"] = ["val", "train"]
        self.write_run(self.eff, self.imperfect)
        with self.assertRaisesRegex(ValueError, "Split assignments"):
            compare_runs(self.cnn, self.eff)

    def test_mismatched_label_is_rejected(self):
        self.splits.loc[1, ["label", "dx"]] = [2, "bkl"]
        self.write_run(self.eff, self.imperfect)
        with self.assertRaisesRegex(ValueError, "labels"):
            compare_runs(self.cnn, self.eff)

    def test_different_inference_settings_are_rejected(self):
        self.write_run(self.eff, self.imperfect, size=224)
        with self.assertRaisesRegex(ValueError, "Inference settings"):
            compare_runs(self.cnn, self.eff)

    def test_bypassed_postprocessing_is_rejected(self):
        self.write_run(self.eff, self.imperfect, scaling="disabled")
        with self.assertRaisesRegex(ValueError, "overrode"):
            compare_runs(self.cnn, self.eff)

    def test_stale_predictions_are_rejected(self):
        self.write_run(self.eff, self.imperfect)
        path = self.eff / "predictions_test.csv"
        frame = pd.read_csv(path)
        frame.loc[0, ["pred_label", "prob_df", "prob_nv"]] = [0, 0.0, 1.0]
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "confusion matrix"):
            compare_runs(self.cnn, self.eff)


if __name__ == "__main__":
    unittest.main()
