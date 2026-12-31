import json
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

import numpy as np

from src.inference import load_bound_postprocessing, select_calibration_steps, select_unique_model_paths
from src.provenance import sha256_file


class InferenceSelectionTests(unittest.TestCase):
    def _model_fixture(self, root: Path):
        best = root / "best.keras"
        duplicate = root / "duplicate.keras"
        second = root / "second.keras"
        third = root / "third.keras"
        best.write_bytes(b"best-state")
        duplicate.write_bytes(b"best-state")
        second.write_bytes(b"second-state")
        third.write_bytes(b"third-state")
        manifest = root / "top_k_checkpoints.json"
        manifest.write_text(
            json.dumps(
                {
                    "checkpoints": [
                        {"path": str(duplicate)},
                        {"path": str(second)},
                        {"path": str(third)},
                    ]
                }
            ),
            encoding="utf-8",
        )
        return best, manifest

    def test_top_k_counts_unique_model_states_including_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            best, manifest = self._model_fixture(Path(tmp))
            paths, records = select_unique_model_paths(
                best_model_path=best,
                manifest_path=manifest,
                top_k=3,
                strict=True,
            )
            self.assertEqual([path.name for path in paths], ["best.keras", "second.keras", "third.keras"])
            self.assertEqual(len({record["sha256"] for record in records}), 3)

    def test_strict_selection_fails_when_unique_states_are_insufficient(self):
        with tempfile.TemporaryDirectory() as tmp:
            best, manifest = self._model_fixture(Path(tmp))
            with self.assertRaisesRegex(RuntimeError, "only 3 unique"):
                select_unique_model_paths(
                    best_model_path=best,
                    manifest_path=manifest,
                    top_k=4,
                    strict=True,
                )

    def test_keras_save_dates_do_not_give_the_best_epoch_two_votes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            best, manifest = self._model_fixture(root)
            for name, config, weights in [
                ("best", "a", "1"), ("duplicate", "a", "1"),
                ("second", "a", "2"), ("third", "b", "2"),
            ]:
                with zipfile.ZipFile(root / f"{name}.keras", "w") as archive:
                    archive.writestr("metadata.json", json.dumps({"date_saved": name}))
                    archive.writestr("config.json", config)
                    archive.writestr("model.weights.h5", weights)
            self.assertNotEqual(sha256_file(best), sha256_file(root / "duplicate.keras"))
            paths, records = select_unique_model_paths(
                best_model_path=best, manifest_path=manifest, top_k=3, strict=True,
            )
            self.assertEqual([path.stem for path in paths], ["best", "second", "third"])
            self.assertEqual([record["sha256"] for record in records], [sha256_file(path) for path in paths])


class PostprocessingBindingTests(unittest.TestCase):
    def test_removing_class_scaling_also_removes_dependent_temperature(self):
        scales = np.array([0.5, 2.0])
        options = {"disable_scaling": True, "disable_temperature": False}
        self.assertEqual(select_calibration_steps(scales, 0.8, **options), (None, None))
        self.assertEqual(select_calibration_steps(None, 0.8, **options), (None, 0.8))
        selected, temp = select_calibration_steps(scales, 0.8, disable_scaling=False, disable_temperature=True)
        np.testing.assert_array_equal(selected, scales)
        self.assertIsNone(temp)

    def _paths(self, root: Path) -> dict[str, Path]:
        return {
            "postprocessing": root / "postprocessing.json",
            "inference_scales": root / "inference_scales.json",
            "temperature_calibration": root / "temperature_calibration.json",
        }

    def _finalized_artifact(self, paths, **changes):
        payload = {
            "protocol_fingerprint": "abc",
            "calibrated_on": "validation",
            "validation_split_manifest_sha256": "split",
            "inference_scales": {"enabled": True, "scales": [0.5, 2.0]},
            "temperature_calibration": {"enabled": True, "temperature": 0.8},
            **changes,
        }
        paths["postprocessing"].write_text(json.dumps(payload), encoding="utf-8")
        return {
            "schema_version": 7,
            "finalized": True,
            "provenance": {
                "split_manifest_sha256": "split",
                "postprocessing_sha256": sha256_file(paths["postprocessing"]),
            },
        }

    def _check_rejected(self, paths, run_config, status, message, error=RuntimeError):
        def load(strict):
            return load_bound_postprocessing(
                paths, {"fingerprint": "abc"}, run_config, num_classes=2,
                strict=strict, allow_legacy=True, split_manifest_sha256="split",
            )

        with self.assertRaisesRegex(error, message):
            load(True)
        with self.assertWarnsRegex(RuntimeWarning, message):
            self.assertEqual(load(False), (None, None, status))

    def test_matching_protocol_loads_scales_and_temperature(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            run_config = self._finalized_artifact(paths)
            scales, temperature, status = load_bound_postprocessing(
                paths,
                {"fingerprint": "abc"},
                run_config,
                num_classes=2,
                strict=True,
                allow_legacy=False,
            )
            np.testing.assert_allclose(scales, [0.5, 2.0])
            self.assertEqual(temperature, 0.8)
            self.assertEqual(status, "matched_finalized_protocol")

    def test_edited_or_unverified_artifact_never_reuses_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            run_config = self._finalized_artifact(paths)
            self._finalized_artifact(paths, temperature_calibration={"enabled": True, "temperature": 1.2})
            self._check_rejected(paths, run_config, "disabled_postprocessing_hash_mismatch", "SHA-256 mismatch")
            run_config["provenance"].pop("postprocessing_sha256")
            self._check_rejected(paths, run_config, "disabled_postprocessing_hash_mismatch", "missing hash")

    def test_validation_source_and_training_split_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            for source in ("test", "train", None):
                with self.subTest(source=source):
                    run_config = self._finalized_artifact(paths, calibrated_on=source)
                    self._check_rejected(paths, run_config, "disabled_invalid_calibration_source", "calibrated_on")
            run_config = self._finalized_artifact(paths)
            run_config["provenance"]["split_manifest_sha256"] = "different"
            self._check_rejected(paths, run_config, "disabled_validation_split_mismatch", "validation split mismatch")

    def test_invalid_parameters_disable_both_processing_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            for invalid in (float("nan"), float("inf"), 0.0, -1.0, None):
                for field, settings in (
                    ("inference_scales", {"enabled": True, "scales": [0.5, invalid]}),
                    ("temperature_calibration", {"enabled": True, "temperature": invalid}),
                ):
                    with self.subTest(field=field, invalid=invalid):
                        run_config = self._finalized_artifact(paths, **{field: settings})
                        self._check_rejected(
                            paths, run_config, "disabled_invalid_calibration", "Invalid calibration", ValueError
                        )

    def test_malformed_artifact_is_disabled_in_non_strict_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            run_config = self._finalized_artifact(paths)
            paths["postprocessing"].write_text("{", encoding="utf-8")
            self._check_rejected(paths, run_config, "disabled_invalid_artifact", "Invalid post-processing", ValueError)

    def test_legacy_postprocessing_still_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            paths["inference_scales"].write_text(json.dumps({"enabled": True, "scales": [0.5, 2.0]}), encoding="utf-8")
            with self.assertWarnsRegex(RuntimeWarning, "unmatched legacy"):
                scales, temperature, status = load_bound_postprocessing(
                    paths, {"fingerprint": "abc"}, {"schema_version": 6},
                    num_classes=2, strict=True, allow_legacy=True,
                )
            np.testing.assert_allclose(scales, [0.5, 2.0])
            self.assertIsNone(temperature)
            self.assertEqual(status, "legacy_unmatched_explicitly_allowed")

    def test_protocol_mismatch_fails_in_strict_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            paths["postprocessing"].write_text(
                json.dumps({"protocol_fingerprint": "saved"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "protocol mismatch"):
                load_bound_postprocessing(
                    paths,
                    {"fingerprint": "requested"},
                    {"schema_version": 7, "finalized": True},
                    num_classes=2,
                    strict=True,
                    allow_legacy=False,
                )

    def test_validation_split_mismatch_fails_in_strict_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            paths["postprocessing"].write_text(
                json.dumps(
                    {
                        "protocol_fingerprint": "abc",
                        "validation_split_manifest_sha256": "saved-split",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "validation split mismatch"):
                load_bound_postprocessing(
                    paths,
                    {"fingerprint": "abc"},
                    {"schema_version": 7, "finalized": True},
                    num_classes=2,
                    strict=True,
                    allow_legacy=False,
                    split_manifest_sha256="requested-split",
                )

    def test_legacy_postprocessing_is_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            with warnings.catch_warnings(record=True) as caught:
                scales, temperature, status = load_bound_postprocessing(
                    paths,
                    {"fingerprint": "requested"},
                    {"schema_version": 6},
                    num_classes=2,
                    strict=True,
                    allow_legacy=False,
                )
            self.assertIsNone(scales)
            self.assertIsNone(temperature)
            self.assertEqual(status, "disabled_unmatched_legacy")
            self.assertTrue(caught)

    def test_unfinalized_new_run_cannot_reuse_legacy_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(Path(tmp))
            paths["inference_scales"].write_text(
                json.dumps({"enabled": True, "scales": [0.5, 2.0]}),
                encoding="utf-8",
            )
            with warnings.catch_warnings(record=True):
                scales, temperature, status = load_bound_postprocessing(
                    paths,
                    {"fingerprint": "requested"},
                    {"schema_version": 7, "finalized": False},
                    num_classes=2,
                    strict=False,
                    allow_legacy=True,
                )
            self.assertIsNone(scales)
            self.assertIsNone(temperature)
            self.assertEqual(status, "disabled_unfinalized_run")


if __name__ == "__main__":
    unittest.main()
