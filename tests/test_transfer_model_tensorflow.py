import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    os.environ.get("RUN_TENSORFLOW_TESTS") == "1",
    "Set RUN_TENSORFLOW_TESTS=1 to run TensorFlow integration tests.",
)
class TransferModelTests(unittest.TestCase):
    def setUp(self):
        import tensorflow as tf

        tf.keras.backend.clear_session()

    def _tiny_backbone(self, name="efficientnetb0_backbone", size=8):
        import tensorflow as tf

        inputs = tf.keras.Input((size, size, 3))
        x = tf.keras.layers.Conv2D(3, 1, use_bias=False, name="early_conv")(inputs)
        x = tf.keras.layers.BatchNormalization(name="backbone_bn")(x)
        x = tf.keras.layers.Conv2D(2, 1, name="late_conv")(x)
        outputs = tf.keras.layers.Activation("relu", name="last_activation")(x)
        return tf.keras.Model(inputs, outputs, name=name)

    def test_partial_unfreeze_only_opens_requested_weighted_layers(self):
        import tensorflow as tf

        from src.model import set_transfer_backbone_trainable

        backbone = self._tiny_backbone()
        inputs = tf.keras.Input((8, 8, 3))
        model = tf.keras.Model(inputs, backbone(inputs))
        set_transfer_backbone_trainable(model, unfreeze_last_n=0)
        self.assertFalse(backbone.trainable)
        self.assertEqual(backbone.trainable_weights, [])

        set_transfer_backbone_trainable(model, unfreeze_last_n=1)
        self.assertTrue(backbone.trainable)
        self.assertFalse(backbone.get_layer("early_conv").trainable)
        self.assertFalse(backbone.get_layer("backbone_bn").trainable)
        self.assertTrue(backbone.get_layer("late_conv").trainable)
        self.assertFalse(backbone.get_layer("last_activation").trainable)
        self.assertEqual(len(backbone.trainable_weights), 2)

        set_transfer_backbone_trainable(model, unfreeze_last_n=2, freeze_batch_norm=False)
        self.assertFalse(backbone.get_layer("early_conv").trainable)
        self.assertTrue(backbone.get_layer("backbone_bn").trainable)
        self.assertTrue(backbone.get_layer("late_conv").trainable)

    def test_mobile_preprocessing_maps_unit_interval_to_signed_interval(self):
        import numpy as np
        import tensorflow as tf

        from src.model import BackbonePreprocess

        pixels = tf.constant([[[[0.0, 0.5, 1.0]]]])
        np.testing.assert_allclose(
            BackbonePreprocess("mobilenetv3small")(pixels).numpy(),
            [[[[-1.0, 0.0, 1.0]]]],
        )

    def test_batch_norm_flag_controls_moving_statistics_during_finetuning(self):
        import numpy as np
        import tensorflow as tf

        from src.model import build_transfer_model, set_transfer_backbone_trainable

        for freeze_bn in (True, False):
            with self.subTest(freeze_batch_norm=freeze_bn):
                backbone = self._tiny_backbone()
                backbone.get_layer("early_conv").kernel.assign(
                    tf.ones_like(backbone.get_layer("early_conv").kernel)
                )
                with patch("src.model._build_backbone", return_value=backbone):
                    model = build_transfer_model(
                        image_size=8,
                        num_classes=2,
                        backbone_weights=None,
                        freeze_backbone=True,
                        freeze_batch_norm=freeze_bn,
                    )
                bn = backbone.get_layer("backbone_bn")
                pixels = tf.ones((2, 8, 8, 3))
                before = bn.moving_mean.numpy().copy()
                model(pixels, training=True)
                np.testing.assert_array_equal(bn.moving_mean.numpy(), before)
                set_transfer_backbone_trainable(
                    model, unfreeze_last_n=10, freeze_batch_norm=freeze_bn
                )
                model(pixels, training=True)
                if freeze_bn:
                    np.testing.assert_array_equal(bn.moving_mean.numpy(), before)
                else:
                    self.assertGreater(float(np.max(np.abs(bn.moving_mean.numpy() - before))), 0.0)

    def test_efficientnet_uses_canonical_name_for_imagenet_cache(self):
        from src.model import _build_backbone

        base = self._tiny_backbone(name="efficientnetb0")
        with patch("src.model._reject_dataless_imagenet_cache"):
            with patch("src.model.tf.keras.applications.EfficientNetB0", return_value=base) as factory:
                wrapped = _build_backbone("efficientnetb0", 8, "imagenet")
        self.assertEqual(factory.call_args.kwargs["name"], "efficientnetb0")
        self.assertEqual(factory.call_args.kwargs["weights"], "imagenet")
        self.assertEqual(wrapped.name, "efficientnetb0_backbone")

    def test_local_keras_backbone_preserves_preprocessing_and_weights(self):
        import numpy as np
        import tensorflow as tf

        from src.model import _build_backbone

        inputs = tf.keras.Input((8, 8, 3))
        x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
        x = tf.keras.layers.Normalization(mean=[0.4] * 3, variance=[0.2] * 3)(x)
        outputs = tf.keras.layers.Rescaling(1.0 / np.sqrt(0.2))(x)
        source = tf.keras.Model(inputs, outputs, name="efficientnetb0")
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "MixedCaseBackbone.keras"
            source.save(archive)
            with patch("src.model.tf.keras.applications.EfficientNetB0") as factory:
                restored = _build_backbone("efficientnetb0", 8, archive)
            factory.assert_not_called()
            pixels = tf.ones((2, 8, 8, 3)) * 128.0
            np.testing.assert_allclose(restored(pixels).numpy(), source(pixels).numpy())
            self.assertEqual(restored.name, "efficientnetb0_backbone")

    def test_local_h5_weights_load_without_requesting_imagenet(self):
        import numpy as np
        import tensorflow as tf

        from src.model import _build_backbone

        source = self._tiny_backbone(name="resnet50_backbone")
        source.get_layer("late_conv").kernel.assign(
            tf.ones_like(source.get_layer("late_conv").kernel) * 0.125
        )
        target = self._tiny_backbone(name="resnet50_backbone")
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "Local.weights.h5"
            source.save_weights(weights)
            with patch("src.model.tf.keras.applications.ResNet50", return_value=target) as factory:
                restored = _build_backbone("resnet50", 8, weights)
            self.assertIsNone(factory.call_args.kwargs["weights"])
            for expected, actual in zip(source.get_weights(), restored.get_weights()):
                np.testing.assert_array_equal(actual, expected)
            with self.assertRaisesRegex(ValueError, "preprocessing graph"):
                _build_backbone("efficientnetb0", 8, weights)

    def test_local_weights_reject_missing_and_dataless_files_before_loading(self):
        from src.model import _normalise_weights

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "not found"):
                _normalise_weights(Path(tmp) / "missing.keras")
        placeholder_stat = SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600,
            st_size=1024,
            st_flags=getattr(stat, "SF_DATALESS", 0x40000000),
        )
        with patch("src.model.Path.stat", return_value=placeholder_stat):
            with self.assertRaisesRegex(OSError, "not available offline"):
                _normalise_weights("placeholder.keras")

    def test_imagenet_dataless_cache_fails_before_backbone_construction(self):
        from src.model import _build_backbone

        placeholder_stat = SimpleNamespace(
            st_flags=getattr(stat, "SF_DATALESS", 0x40000000),
        )
        with patch.dict(os.environ, {"KERAS_HOME": "/offline-test-cache"}):
            with patch("src.model.Path.stat", return_value=placeholder_stat):
                with patch("src.model.tf.keras.applications.EfficientNetB0") as factory:
                    with self.assertRaisesRegex(
                        OSError, "/offline-test-cache/models/efficientnetb0_notop.h5"
                    ):
                        _build_backbone("efficientnetb0", 32, "imagenet")
                factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
