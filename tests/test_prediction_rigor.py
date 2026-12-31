import unittest

import numpy as np
import pandas as pd

from scripts.audit_prediction_rigor import (
    binary_scores,
    bootstrap_comparison,
    interval_summary,
    lesion_blocks,
    sample_lesion_indices,
    score_predictions,
    subgroup_audit,
    validate_inputs,
)
from src import config


class PredictionRigorTests(unittest.TestCase):
    def make_frame(self):
        labels = np.repeat(np.arange(config.NUM_CLASSES), 2)
        frame = pd.DataFrame({
            "image_id": [f"image_{i}" for i in range(len(labels))],
            "lesion_id": [f"lesion_{i // 2}" for i in range(len(labels))],
            "true_label": labels,
            "pred_label": np.zeros(len(labels), dtype=int),
            "age": 50.0, "sex": "female", "localization": "back", "dx_type": "histo",
        })
        for class_id, name in config.INDEX_TO_CLASS.items():
            frame[f"prob_{name}"] = float(class_id == 0)
        return frame

    def test_bootstrap_draw_repeats_whole_lesions_not_individual_images(self):
        ids = np.array(["a", "b", "a", "c", "c", "c"])
        blocks = lesion_blocks(ids)
        rng = np.random.default_rng(8)
        saw_repetition = False
        for _ in range(50):
            draw = sample_lesion_indices(blocks, rng)
            counts = np.bincount(draw, minlength=len(ids))
            for block in blocks:
                self.assertTrue(np.all(counts[block] == counts[block[0]]))
            self.assertEqual(sum(counts[block[0]] for block in blocks), len(blocks))
            saw_repetition |= bool(np.any(counts > 1))
        self.assertTrue(saw_repetition)

    def test_missing_cluster_ids_are_rejected(self):
        for ids in (np.array([]), np.array(["a", None]), np.array(["a", " "])):
            with self.assertRaises(ValueError):
                lesion_blocks(ids)

    def test_binary_sensitivity_counts_malignant_class_confusion_as_positive(self):
        scores = score_predictions(np.array([1, 3, 4, 0]), np.array([3, 4, 0, 0]))
        self.assertEqual(scores["malignant_class_recall"], 0.0)
        self.assertAlmostEqual(scores["malignant_sensitivity"], 2 / 3)
        self.assertEqual(scores["benign_specificity"], 1.0)
        self.assertTrue(np.isnan(scores["balanced_accuracy"]))

    def test_undefined_denominators_are_not_reported_as_zero(self):
        scores = binary_scores(np.array([0, 0]), np.array([0, 0]))
        self.assertTrue(np.isnan(scores["malignant_sensitivity"]))
        self.assertTrue(np.isnan(scores["malignant_precision"]))
        summary = interval_summary({"x": np.nan}, [{"x": np.nan}, {"x": 0.5}], 0.95)
        self.assertIsNone(summary["x"]["estimate"])
        self.assertEqual(summary["x"]["valid_replicates"], 1)

    def test_paired_bootstrap_is_reproducible_and_identical_predictions_have_zero_delta(self):
        frame = self.make_frame()
        first = bootstrap_comparison(frame, 0, 12, 123, 0.95)
        second = bootstrap_comparison(frame, 0, 12, 123, 0.95)
        self.assertEqual(first, second)
        delta = first["paired_model_minus_baseline"]["accuracy"]
        self.assertEqual([delta[k] for k in ("estimate", "lower", "upper")], [0.0, 0.0, 0.0])

    def test_single_lesion_subgroup_does_not_claim_a_confidence_interval(self):
        frame = self.make_frame().iloc[:2]
        groups = subgroup_audit(frame, 10, 123, 0.95)
        for group in groups:
            self.assertIn("insufficient_clusters_for_interval", group["cautions"])
            self.assertIsNone(group["metrics"]["accuracy"]["lower"])
            self.assertIsNone(group["metrics"]["malignant_sensitivity"]["estimate"])

    def test_baseline_uses_training_labels_and_manifest_guards_hold(self):
        frame = self.make_frame()
        test = frame.rename(columns={"true_label": "label"}).assign(split="test")
        train = test.iloc[:3].copy()
        train["image_id"] = ["train_1", "train_2", "train_3"]
        train["lesion_id"] = ["train_l1", "train_l2", "train_l3"]
        train["label"] = [3, 3, 0]
        train["split"] = "train"
        splits = pd.concat([train, test], ignore_index=True)
        saved_config = {"class_to_index": config.CLASS_TO_INDEX}
        self.assertEqual(validate_inputs(frame, splits, saved_config), 3)
        changed = frame.copy()
        changed.loc[0, "sex"] = "male"
        with self.assertRaisesRegex(ValueError, "subgroup field sex"):
            validate_inputs(changed, splits, saved_config)
        changed = splits.copy()
        changed.loc[0, "lesion_id"] = frame.iloc[0]["lesion_id"]
        with self.assertRaisesRegex(ValueError, "lesion leakage"):
            validate_inputs(frame, changed, saved_config)


if __name__ == "__main__":
    unittest.main()
