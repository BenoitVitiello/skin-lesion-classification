import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.inference import CURRENT_TTA_SCHEME, predict_ensemble, predict_with_tta, tta_transform


@unittest.skipUnless(
    os.environ.get("RUN_TENSORFLOW_TESTS") == "1",
    "Set RUN_TENSORFLOW_TESTS=1 to run TensorFlow integration tests.",
)
class TensorFlowInferenceTests(unittest.TestCase):
    def setUp(self):
        from src.utils import set_global_seed

        set_global_seed(42)

    def test_dihedral_transformations_are_eight_distinct_views(self):
        import tensorflow as tf

        image = tf.reshape(tf.range(9, dtype=tf.float32), (1, 3, 3, 1))
        views = [image.numpy()]
        views.extend(
            tta_transform(image, index, tta_scheme=CURRENT_TTA_SCHEME).numpy()
            for index in range(7)
        )
        self.assertEqual(len({view.tobytes() for view in views}), 8)
        for view in views:
            np.testing.assert_array_equal(np.sort(view.reshape(-1)), np.arange(9))
        # Explicit legacy reproduction retains the formerly duplicated view.
        np.testing.assert_array_equal(tta_transform(image, 2), tta_transform(image, 4))

    def test_all_dihedral_views_are_averaged_once_and_metadata_is_preserved(self):
        import tensorflow as tf

        image = tf.reshape(tf.range(9, dtype=tf.float32), (1, 3, 3, 1))
        meta = tf.constant([[12.0, 34.0]])
        labels = tf.constant([[1.0, 0.0]])
        dataset = tf.data.Dataset.from_tensor_slices(({'image': image, 'meta': meta}, labels)).batch(1)

        class RecordingModel:
            def __init__(self):
                self.views = []
                self.metadata = []

            def predict(self, current_dataset, verbose=0):
                predictions = []
                for inputs, _ in current_dataset:
                    self.views.append(inputs["image"].numpy().tobytes())
                    self.metadata.append(inputs["meta"].numpy())
                    score = inputs["image"][:, 0, 0, 0].numpy() / 8.0
                    predictions.append(np.stack([score, 1.0 - score], axis=1))
                return np.concatenate(predictions)

        model = RecordingModel()
        prediction = predict_with_tta(model, dataset, 7, tta_scheme=CURRENT_TTA_SCHEME)
        self.assertEqual(len(model.views), 8)
        self.assertEqual(len(set(model.views)), 8)
        for observed in model.metadata:
            np.testing.assert_array_equal(observed, meta.numpy())
        np.testing.assert_allclose(prediction, [[0.5, 0.5]])

    def test_unique_models_are_averaged_once(self):
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index, bias in enumerate(([2.0, 0.0], [0.0, 2.0])):
                inputs = tf.keras.Input(shape=(2,))
                outputs = tf.keras.layers.Dense(
                    2,
                    activation="softmax",
                    kernel_initializer="zeros",
                    bias_initializer=tf.keras.initializers.Constant(bias),
                )(inputs)
                model = tf.keras.Model(inputs, outputs)
                path = Path(tmp) / f"model-{index}.keras"
                model.save(path)
                paths.append(path)

            features = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
            labels = np.zeros((2, 2), dtype=np.float32)
            dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)
            probabilities = predict_ensemble(paths, dataset, tta_rounds=0)
            np.testing.assert_allclose(probabilities, 0.5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
