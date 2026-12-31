import json
import os
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

from src.provenance import sha256_file


@unittest.skipUnless(
    os.environ.get("RUN_TENSORFLOW_TESTS") == "1",
    "Set RUN_TENSORFLOW_TESTS=1 to run TensorFlow integration tests.",
)
class TensorFlowPipelineTests(unittest.TestCase):
    def _write_image(self, path: Path, value: int) -> None:
        import tensorflow as tf

        pixels = tf.fill((12, 12, 3), tf.cast(value, tf.uint8))
        tf.io.write_file(str(path), tf.io.encode_jpeg(pixels))

    def test_finalize_refuses_modified_training_inputs_before_writing_artifacts(self):
        from scripts.finalize_run import finalize, parse_args
        from src import config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = config.resolve_results_paths(root, "synthetic")
            paths["model_dir"].mkdir(parents=True)
            paths["split_manifest"].write_text("image_id,split\na,val\nb,test\n", encoding="utf-8")
            paths["best_model_path"].write_bytes(b"trained model")
            args = parse_args(["--results-dir", str(root), "--run-name", "synthetic", "--ensemble-top-k", "1"])
            settings = {
                "schema_version": 7,
                "model_type": "custom_cnn",
                "provenance": {
                    "split_manifest_sha256": sha256_file(paths["split_manifest"]),
                    "best_model_sha256": sha256_file(paths["best_model_path"]),
                },
            }
            paths["run_config"].write_text(json.dumps(settings), encoding="utf-8")
            paths["postprocessing"].write_bytes(b"prior calibration")

            for key, message in (("split_manifest", "split manifest"), ("best_model_path", "best model")):
                with self.subTest(key=key):
                    original = paths[key].read_bytes()
                    paths[key].write_bytes(original + b"changed")
                    with self.assertRaisesRegex(RuntimeError, f"{message} SHA-256 mismatch"):
                        finalize(args)
                    self.assertEqual(paths["run_config"].read_text(encoding="utf-8"), json.dumps(settings))
                    self.assertEqual(paths["postprocessing"].read_bytes(), b"prior calibration")
                    self.assertFalse(paths["inference_protocol"].exists())
                    paths[key].write_bytes(original)

            settings["provenance"].pop("split_manifest_sha256")
            paths["run_config"].write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "missing hash"):
                finalize(args)

    def test_finalize_is_validation_only_and_evaluation_reuses_protocol(self):
        import pandas as pd
        import tensorflow as tf

        from scripts.finalize_run import finalize, parse_args as parse_finalize_args
        from src import config
        from src.evaluate import evaluate, parse_args as parse_evaluate_args

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            results_dir = root / "results"
            run_name = "synthetic"
            data_dir.mkdir()
            paths = config.resolve_results_paths(
                results_dir,
                run_name=run_name,
                model_family="custom_cnn",
            )
            paths["model_dir"].mkdir(parents=True)

            inputs = tf.keras.Input(shape=(8, 8, 3), name="image")
            pooled = tf.keras.layers.GlobalAveragePooling2D()(inputs)
            outputs = tf.keras.layers.Dense(
                config.NUM_CLASSES,
                activation="softmax",
                kernel_initializer="zeros",
                bias_initializer="zeros",
            )(pooled)
            tf.keras.Model(inputs, outputs).save(paths["best_model_path"])

            rows = [
                {
                    "image_id": "train-placeholder",
                    "lesion_id": "train-lesion",
                    "image_path": str(data_dir / "train-missing.jpg"),
                    "label": 0,
                    "dx": config.INDEX_TO_CLASS[0],
                    "age": 30.0,
                    "sex": "female",
                    "localization": "back",
                    "split": "train",
                }
            ]
            test_paths = []
            for class_index in range(config.NUM_CLASSES):
                val_path = data_dir / f"val-{class_index}.jpg"
                test_path = data_dir / f"test-{class_index}.jpg"
                self._write_image(val_path, 20 + class_index)
                test_paths.append(test_path)
                shared = {
                    "label": class_index,
                    "dx": config.INDEX_TO_CLASS[class_index],
                    "age": float(30 + class_index),
                    "sex": "female" if class_index % 2 == 0 else "male",
                    "localization": "back",
                }
                rows.append(
                    {
                        **shared,
                        "image_id": f"val-{class_index}",
                        "lesion_id": f"val-lesion-{class_index}",
                        "image_path": str(val_path),
                        "split": "val",
                    }
                )
                rows.append(
                    {
                        **shared,
                        "image_id": f"test-{class_index}",
                        "lesion_id": f"test-lesion-{class_index}",
                        "image_path": str(test_path),
                        "split": "test",
                    }
                )
            pd.DataFrame(rows).to_csv(paths["split_manifest"], index=False)
            paths["run_config"].write_text(
                json.dumps(
                    {
                        "schema_version": 7,
                        "run_name": run_name,
                        "model_type": "custom_cnn",
                        "resize_mode": "pad",
                        "test_size": config.NUM_CLASSES,
                        "finalized": False,
                        "provenance": {
                            "split_manifest_sha256": sha256_file(paths["split_manifest"]),
                            "best_model_sha256": sha256_file(paths["best_model_path"]),
                        },
                    }
                ),
                encoding="utf-8",
            )

            finalized = finalize(
                parse_finalize_args(
                    [
                        "--data-dir",
                        str(data_dir),
                        "--results-dir",
                        str(results_dir),
                        "--run-name",
                        run_name,
                        "--ensemble-top-k",
                        "1",
                        "--tta-rounds",
                        "0",
                        "--batch-size",
                        "7",
                    ]
                )
            )
            self.assertTrue(paths["postprocessing"].exists())
            self.assertTrue(all(not path.exists() for path in test_paths))

            for class_index, test_path in enumerate(test_paths):
                self._write_image(test_path, 80 + class_index)
            metrics = evaluate(
                parse_evaluate_args(
                    [
                        "--data-dir",
                        str(data_dir),
                        "--results-dir",
                        str(results_dir),
                        "--run-name",
                        run_name,
                        "--ensemble-top-k",
                        "1",
                        "--tta-rounds",
                        "0",
                        "--batch-size",
                        "7",
                        "--no-tabular",
                    ]
                )
            )
            self.assertEqual(
                finalized["inference_protocol"]["fingerprint"],
                metrics["inference_protocol"]["fingerprint"],
            )
            self.assertEqual(
                metrics["postprocessing_status"],
                "matched_finalized_protocol",
            )
            self.assertEqual(metrics["ensemble_models"], 1)

            # A separate manifest must use the same calibration and leave the internal results intact.
            from scripts.evaluate_external import main as external_evaluation

            internal = paths["test_metrics"].read_bytes()
            manifest = data_dir / "external.csv"
            external = []
            for label in range(config.NUM_CLASSES):
                path = data_dir / f"external-{label}.jpg"
                self._write_image(path, 160 + label)
                external.append({"image_path": str(path), "label": label})
            pd.DataFrame(external).to_csv(manifest, index=False)
            cli = [
                "evaluate_external", "--manifest", str(manifest), "--results-dir", str(results_dir),
                "--run-name", run_name, "--ensemble-top-k", "1", "--tta-rounds", "0", "--output-prefix", "heldout",
            ]
            with patch("sys.argv", cli):
                self.assertEqual(external_evaluation(), 0)
            report = json.loads((paths["run_dir"] / "heldout_metrics.json").read_text())
            self.assertEqual(report["inference_protocol"], metrics["inference_protocol"])
            self.assertEqual(report["postprocessing_status"], "matched_finalized_protocol")
            self.assertEqual(report["n_samples"], 7)
            self.assertEqual(paths["test_metrics"].read_bytes(), internal)


if __name__ == "__main__":
    unittest.main()
