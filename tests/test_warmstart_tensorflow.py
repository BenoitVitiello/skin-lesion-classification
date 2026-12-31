import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("RUN_TENSORFLOW_TESTS") == "1", "TensorFlow opt-in tests")
class WarmStartTests(unittest.TestCase):
    def _source(self, root):
        import pandas as pd

        from src import config
        from src.provenance import sha256_file

        source = root / "source_run"
        (source / "models").mkdir(parents=True)
        rows = []
        for index in range(6):
            label = index % 2
            rows.append({
                "image_id": f"image{index}", "lesion_id": f"lesion{index}",
                "dx": config.INDEX_TO_CLASS[label], "label": label,
                "image_path": f"/previous-machine/image{index}.jpg",
                "age": 30.0 + index, "sex": "female", "localization": "back",
                "split": ("train", "train", "val", "val", "test", "test")[index],
            })
        manifest = pd.DataFrame(rows)
        manifest.to_csv(source / "splits.csv", index=False)
        checkpoint = source / "models" / "custom_cnn_best.keras"
        checkpoint.write_bytes(b"mock source checkpoint; loading is patched in tests")
        encoder = {
            "age_mean": 99.0, "age_std": 10.0,
            "sex_vocab": ["female", "unknown"],
            "localization_vocab": ["back", "unknown"],
        }
        (source / "tabular_preprocessor.json").write_text(json.dumps(encoder), encoding="utf-8")
        settings = {
            "model_type": "custom_cnn", "class_to_index": config.CLASS_TO_INDEX,
            "image_size": 8, "model_size": "compact", "resize_mode": "pad",
            "use_tabular": True, "tabular_dim": 5, "seed": 42,
            "split_group_column": "lesion_id", "epochs": 30,
            "provenance": {
                "best_model_sha256": sha256_file(checkpoint),
                "split_manifest_sha256": sha256_file(source / "splits.csv"),
            },
        }
        (source / "run_config.json").write_text(json.dumps(settings), encoding="utf-8")
        current = manifest.drop(columns="split").iloc[::-1].reset_index(drop=True)
        current["image_path"] = current["image_id"].map(lambda image_id: f"/colab/data/{image_id}.jpg")
        return source, manifest, current, settings, encoder

    def _mock_checkpoint_model(self):
        import numpy as np

        return SimpleNamespace(
            inputs=[SimpleNamespace(shape=(None, 8, 8, 3)), SimpleNamespace(shape=(None, 5))],
            outputs=[SimpleNamespace(shape=(None, 7))],
            get_weights=lambda: [np.array([1.0, 2.0])],
        )

    def test_warm_start_inherits_geometry_encoder_and_exact_splits_but_not_budget(self):
        from src.provenance import sha256_file
        from src.initialization import prepare_source_run
        from src.train import parse_args

        with tempfile.TemporaryDirectory() as tmp:
            source, manifest, current, _, encoder = self._source(Path(tmp))
            args = parse_args([
                "--initial-run-dir", str(source), "--epochs", "11", "--seed", "1337",
                "--split-seed", "123", "--image-size", "96", "--model-size", "large",
                "--no-tabular", "--resize-mode", "stretch", "--learning-rate", "0.00001",
            ])
            with patch("src.initialization.tf.keras.models.load_model", return_value=self._mock_checkpoint_model()) as load:
                state = prepare_source_run(args, current)
            load.assert_called_once_with((source / "models" / "custom_cnn_best.keras").resolve(), compile=False)
            self.assertEqual((args.image_size, args.model_size, args.resize_mode), (8, "compact", "pad"))
            self.assertTrue(args.tabular)
            self.assertEqual(args.split_seed, 42)
            self.assertEqual((args.epochs, args.seed, args.learning_rate), (11, 1337, 0.00001))
            self.assertEqual(state["tabular_preprocessor"], encoder)
            for name, frame in zip(("train", "val", "test"), state["frames"]):
                self.assertEqual(frame["image_id"].tolist(), manifest.loc[manifest["split"] == name, "image_id"].tolist())
                self.assertTrue(frame["image_path"].str.startswith("/colab/data/").all())
            self.assertEqual(state["provenance"]["source_split_manifest_sha256"], sha256_file(source / "splits.csv"))
            self.assertFalse(state["provenance"]["optimizer_restored"])

    def test_transfer_fixed_manifest_preserves_requested_image_size_and_never_loads_cnn(self):
        from src.initialization import prepare_source_run
        from src.train import parse_args

        with tempfile.TemporaryDirectory() as tmp:
            source, _, current, _, _ = self._source(Path(tmp))
            args = parse_args([
                "--model-family", "transfer", "--split-manifest", str(source / "splits.csv"),
                "--image-size", "224", "--seed", "19",
            ])
            with patch("src.initialization.tf.keras.models.load_model") as load:
                state = prepare_source_run(args, current)
            load.assert_not_called()
            self.assertIsNone(state["weights"])
            self.assertEqual(state["provenance"]["strategy"], "fixed_split_manifest")
            self.assertEqual((args.image_size, args.seed, args.split_seed), (224, 19, 42))

    def test_manifest_rejects_missing_duplicates_leakage_and_changed_labels(self):
        from src.initialization import load_fixed_splits

        with tempfile.TemporaryDirectory() as tmp:
            source, manifest, current, _, _ = self._source(Path(tmp))
            with self.assertRaisesRegex(ValueError, "missing 1 source images"):
                load_fixed_splits(source / "splits.csv", current.iloc[1:], "lesion_id")
            changed = current.copy()
            changed.loc[0, "label"] = 6
            with self.assertRaisesRegex(ValueError, "disagree on label"):
                load_fixed_splits(source / "splits.csv", changed, "lesion_id")
            duplicate = manifest.copy()
            duplicate.loc[1, "image_id"] = duplicate.loc[0, "image_id"]
            duplicate.to_csv(source / "splits.csv", index=False)
            with self.assertRaisesRegex(ValueError, "must be unique"):
                load_fixed_splits(source / "splits.csv", current, "lesion_id")
            leaking = manifest.copy()
            leaking.loc[2, "lesion_id"] = leaking.loc[0, "lesion_id"]
            leaking.to_csv(source / "splits.csv", index=False)
            changed = current.copy()
            changed.loc[changed["image_id"] == "image2", "lesion_id"] = "lesion0"
            with self.assertRaisesRegex(ValueError, "leakage"):
                load_fixed_splits(source / "splits.csv", changed, "lesion_id")

    def test_source_mapping_hash_and_checkpoint_dimensions_are_validated(self):
        from src.initialization import prepare_source_run
        from src.train import parse_args

        with tempfile.TemporaryDirectory() as tmp:
            source, _, current, settings, _ = self._source(Path(tmp))
            args = parse_args(["--initial-run-dir", str(source)])
            settings["class_to_index"] = {"wrong": 0}
            (source / "run_config.json").write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "class_to_index"):
                prepare_source_run(args, current)
            from src import config

            settings["class_to_index"] = config.CLASS_TO_INDEX
            settings["provenance"]["best_model_sha256"] = "wrong"
            (source / "run_config.json").write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                prepare_source_run(args, current)
            settings["provenance"].pop("best_model_sha256")
            (source / "run_config.json").write_text(json.dumps(settings), encoding="utf-8")
            checkpoint = self._mock_checkpoint_model()
            checkpoint.inputs[0].shape = (None, 16, 16, 3)
            with patch("src.initialization.tf.keras.models.load_model", return_value=checkpoint):
                with self.assertRaisesRegex(ValueError, "input dimensions"):
                    prepare_source_run(args, current)

    def test_cli_rejects_transfer_warmstart_and_conflicting_sources(self):
        from src.train import parse_args

        with self.assertRaisesRegex(ValueError, "only for custom_cnn"):
            parse_args(["--model-family", "transfer", "--initial-run-dir", "source"])
        with patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                parse_args(["--initial-run-dir", "source", "--split-manifest", "splits.csv"])

    def test_train_restores_weights_with_fresh_optimizer_and_never_refits_encoder(self):
        import numpy as np
        import tensorflow as tf

        from src.train import parse_args, train

        def tiny_model(optimizer):
            image = tf.keras.Input((8, 8, 3), name="image")
            meta = tf.keras.Input((5,), name="meta")
            features = tf.keras.layers.Concatenate()([tf.keras.layers.GlobalAveragePooling2D()(image), meta])
            output = tf.keras.layers.Dense(7, activation="softmax")(features)
            model = tf.keras.Model([image, meta], output)
            model.compile(optimizer=optimizer, loss="categorical_crossentropy")
            return model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _, current, _, encoder = self._source(root)
            original = tiny_model(tf.keras.optimizers.Adam(0.1))
            original.optimizer.iterations.assign(25)
            original.layers[-1].kernel.assign(tf.ones_like(original.layers[-1].kernel) * 0.25)
            captured = {}

            def build(**kwargs):
                fresh = tiny_model(kwargs["optimizer"])
                captured["model"] = fresh
                return fresh

            def fake_fit(model, *unused, **kwargs):
                captured["fit"] = kwargs
                self.assertEqual(int(model.optimizer.iterations.numpy()), 0)
                for actual, expected in zip(model.get_weights(), original.get_weights()):
                    np.testing.assert_array_equal(actual, expected)
                return SimpleNamespace(history={"loss": [0.5], "val_macro_f1": [0.2]})

            args = parse_args([
                "--initial-run-dir", str(source), "--results-dir", str(root / "runs"),
                "--run-name", "continued", "--epochs", "11", "--batch-size", "2",
                "--monitor-metric", "macro_f1", "--no-epoch-scale-tuning", "--no-ema",
                "--no-balanced-sampling", "--no-augmentation", "--top-k-checkpoints", "1",
                "--learning-rate", "0.00001",
            ])
            with (
                patch("src.train.set_global_seed"),
                patch("src.train.load_ham10000_metadata", return_value=current),
                patch("src.train.tf.keras.models.load_model", return_value=original),
                patch("src.train.build_custom_cnn", side_effect=build),
                patch("src.train.build_tabular_preprocessor", side_effect=AssertionError("must reuse source encoder")),
                patch("src.train.make_dataset", return_value=object()),
                patch.object(tf.keras.Model, "fit", autospec=True, side_effect=fake_fit),
                patch.object(tf.keras.Model, "predict", return_value=np.eye(7, dtype=np.float32)[[0, 1]]),
                patch.object(tf.keras.Model, "summary"),
                patch("src.train.environment_provenance", return_value={}),
            ):
                train(args)
            self.assertEqual(captured["fit"]["epochs"], 11)
            self.assertNotIn("initial_epoch", captured["fit"])
            self.assertIsNot(captured["model"].optimizer, original.optimizer)
            run = root / "runs" / "continued"
            self.assertEqual(json.loads((run / "tabular_preprocessor.json").read_text()), encoder)
            result = json.loads((run / "run_config.json").read_text())
            self.assertEqual(result["epochs"], 11)
            self.assertEqual(result["image_size"], 8)
            self.assertEqual(result["initialization"]["strategy"], "warm_start_custom_cnn")
            self.assertFalse(result["provenance"]["initialization"]["optimizer_restored"])
            with patch("src.train.set_global_seed"):
                with self.assertRaisesRegex(FileExistsError, "never overwritten"):
                    train(args)


if __name__ == "__main__":
    unittest.main()
