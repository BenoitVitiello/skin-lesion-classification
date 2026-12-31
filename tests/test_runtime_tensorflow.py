import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("RUN_TENSORFLOW_TESTS") == "1", "TensorFlow opt-in tests")
class RuntimeTests(unittest.TestCase):
    def test_model_seed_does_not_change_split_seed(self):
        from src.train import parse_args

        first = parse_args(["--seed", "42"])
        second = parse_args(["--seed", "1337"])
        self.assertEqual(first.split_seed, second.split_seed)
        self.assertNotEqual(first.seed, second.seed)
        self.assertEqual(parse_args(["--split-seed", "19"]).split_seed, 19)

    def test_debug_mode_is_explicit_and_validated(self):
        from src.utils import configure_tf_data_runtime

        with patch("src.utils.tf.data.experimental.enable_debug_mode") as enable:
            with patch.dict(os.environ, {"SKIN_CANCER_TF_DATA_DEBUG": "0"}):
                self.assertFalse(configure_tf_data_runtime())
                enable.assert_not_called()
            with patch.dict(os.environ, {"SKIN_CANCER_TF_DATA_DEBUG": "1"}):
                self.assertTrue(configure_tf_data_runtime())
                enable.assert_called_once()
            with patch.dict(os.environ, {"SKIN_CANCER_TF_DATA_DEBUG": "invalid"}):
                with self.assertRaises(ValueError):
                    configure_tf_data_runtime()

    def test_training_never_overwrites_existing_evidence(self):
        from src.train import parse_args, train

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "existing"
            run.mkdir()
            artifact = run / "keep.txt"
            artifact.write_text("evidence", encoding="utf-8")
            args = parse_args(["--results-dir", tmp, "--run-name", "existing"])
            with self.assertRaises(FileExistsError):
                train(args)
            self.assertEqual(artifact.read_text(encoding="utf-8"), "evidence")

    def test_balanced_uncached_input_keeps_image_metadata_alignment(self):
        import numpy as np
        import pandas as pd
        import tensorflow as tf

        from src.preprocessing import make_balanced_train_dataset
        from src.utils import set_global_seed

        set_global_seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for label in range(2):
                path = Path(tmp) / f"{label}.jpg"
                tf.io.write_file(str(path), tf.io.encode_jpeg(tf.fill((12, 12, 3), tf.cast(50 + label * 100, tf.uint8))))
                rows.append({"image_path": str(path), "label": label})
            ds = make_balanced_train_dataset(
                pd.DataFrame(rows), 8, 4, 42, 2, np.array([0.5, 0.5]),
                tabular_features=np.array([[0.0], [1.0]]), cache=False,
            )
            inputs, labels = next(iter(ds))
            expected = np.argmax(labels.numpy(), axis=1)
            np.testing.assert_array_equal(inputs["meta"].numpy()[:, 0], expected)
            np.testing.assert_allclose(np.mean(inputs["image"].numpy(), axis=(1, 2, 3)),
                                       (50 + 100 * expected) / 255, atol=0.01)
