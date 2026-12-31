import os
import stat
from pathlib import Path

import tensorflow as tf

from src.config import BACKBONE, BACKBONE_WEIGHTS, IMAGE_SIZE, LEARNING_RATE, MODEL_SIZE, NUM_CLASSES


MODEL_SPECS = {
    "compact": {
        "stem": 24,
        "channels": (32, 64, 128, 192),
        "repeats": (1, 1, 1, 1),
        "dropouts": (0.05, 0.10, 0.14, 0.18),
        "image_dense": 160,
        "fusion_dense": 128,
        "head_dropout": 0.25,
    },
    "base": {
        "stem": 32,
        "channels": (48, 96, 160, 224),
        "repeats": (1, 1, 2, 2),
        "dropouts": (0.05, 0.10, 0.16, 0.20),
        "image_dense": 224,
        "fusion_dense": 160,
        "head_dropout": 0.28,
    },
    "large": {
        "stem": 40,
        "channels": (56, 112, 192, 288),
        "repeats": (1, 2, 2, 2),
        "dropouts": (0.06, 0.12, 0.18, 0.24),
        "image_dense": 256,
        "fusion_dense": 192,
        "head_dropout": 0.30,
    },
}


@tf.keras.utils.register_keras_serializable(package="ham10000")
class BackbonePreprocess(tf.keras.layers.Layer):
    def __init__(self, backbone: str, **kwargs):
        super().__init__(**kwargs)
        self.backbone = str(backbone).lower()

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        if self.backbone == "efficientnetb0":
            # EfficientNet in Keras includes its preprocessing and expects RGB values in [0, 255].
            return inputs * 255.0
        if self.backbone == "resnet50":
            return tf.keras.applications.resnet50.preprocess_input(inputs * 255.0)
        if self.backbone == "mobilenetv3small":
            # include_preprocessing=False requires [-1, 1]; preprocess_input is a no-op.
            return inputs * 2.0 - 1.0
        raise ValueError(f"Unsupported backbone for preprocessing: {self.backbone}")

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"backbone": self.backbone})
        return config


def _activation(x: tf.Tensor, name: str) -> tf.Tensor:
    return tf.keras.layers.Activation("swish", name=f"{name}_swish")(x)


def _conv_bn_relu(
    x: tf.Tensor,
    channels: int,
    kernel_size: int,
    name: str,
    strides: int = 1,
) -> tf.Tensor:
    x = tf.keras.layers.Conv2D(
        channels,
        kernel_size=kernel_size,
        strides=strides,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv",
    )(x)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    return _activation(x, name=name)


def _se_block(x: tf.Tensor, channels: int, squeeze_channels: int, name: str) -> tf.Tensor:
    se = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name=f"{name}_gap")(x)
    se = tf.keras.layers.Conv2D(
        squeeze_channels,
        kernel_size=1,
        activation="relu",
        padding="valid",
        kernel_initializer="he_normal",
        name=f"{name}_squeeze",
    )(se)
    se = tf.keras.layers.Conv2D(
        channels,
        kernel_size=1,
        activation="sigmoid",
        padding="valid",
        kernel_initializer="he_normal",
        name=f"{name}_excite",
    )(se)
    return tf.keras.layers.Multiply(name=f"{name}_scale")([x, se])


def _residual_unit(x: tf.Tensor, channels: int, squeeze_channels: int, unit: str) -> tf.Tensor:
    shortcut = x
    in_channels = int(x.shape[-1])

    x = _conv_bn_relu(x, channels=channels, kernel_size=3, name=f"{unit}_conv1")
    x = tf.keras.layers.Conv2D(
        channels,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{unit}_conv2_conv",
    )(x)
    x = tf.keras.layers.BatchNormalization(name=f"{unit}_conv2_bn")(x)

    if in_channels != channels:
        shortcut = tf.keras.layers.Conv2D(
            channels,
            kernel_size=1,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            name=f"{unit}_proj_conv",
        )(shortcut)
        shortcut = tf.keras.layers.BatchNormalization(name=f"{unit}_proj_bn")(shortcut)

    x = tf.keras.layers.Add(name=f"{unit}_add")([x, shortcut])
    x = _activation(x, name=f"{unit}_out")
    return _se_block(x, channels=channels, squeeze_channels=squeeze_channels, name=f"{unit}_se")


def _conv_stage(
    x: tf.Tensor,
    channels: int,
    squeeze_channels: int,
    dropout: float,
    repeats: int,
    stage: str,
) -> tf.Tensor:
    for unit_idx in range(int(repeats)):
        x = _residual_unit(
            x,
            channels=channels,
            squeeze_channels=squeeze_channels,
            unit=f"{stage}_unit{unit_idx + 1}",
        )
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"{stage}_pool")(x)
    x = tf.keras.layers.SpatialDropout2D(dropout, name=f"{stage}_drop")(x)
    return x


def build_custom_cnn(
    image_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE,
    augmentation: tf.keras.layers.Layer | None = None,
    optimizer: tf.keras.optimizers.Optimizer | None = None,
    loss: tf.keras.losses.Loss | str = "categorical_crossentropy",
    tabular_dim: int = 0,
    model_size: str = MODEL_SIZE,
) -> tf.keras.Model:
    if model_size not in MODEL_SPECS:
        raise ValueError(f"Unsupported model_size '{model_size}'. Expected one of {sorted(MODEL_SPECS)}.")
    spec = MODEL_SPECS[model_size]

    image_input = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    x = image_input
    if augmentation is not None:
        x = augmentation(x)

    stem_channels = int(spec["stem"])
    x = _conv_bn_relu(x, channels=stem_channels, kernel_size=3, name="stem", strides=2)
    x = _conv_bn_relu(x, channels=stem_channels, kernel_size=3, name="stem_refine")
    for stage_idx, (channels, repeats, dropout) in enumerate(
        zip(spec["channels"], spec["repeats"], spec["dropouts"]),
        start=1,
    ):
        squeeze_channels = max(8, int(channels) // 8)
        x = _conv_stage(
            x,
            channels=int(channels),
            squeeze_channels=squeeze_channels,
            dropout=float(dropout),
            repeats=int(repeats),
            stage=f"stage{stage_idx}",
        )

    image_feat = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    image_feat = tf.keras.layers.Dense(
        int(spec["image_dense"]),
        activation="swish",
        kernel_initializer="he_normal",
        name="image_dense",
    )(image_feat)
    image_feat = tf.keras.layers.BatchNormalization(name="image_bn")(image_feat)
    image_feat = tf.keras.layers.Dropout(float(spec["head_dropout"]), name="image_drop")(image_feat)

    inputs = [image_input]
    fused = image_feat

    if tabular_dim > 0:
        meta_input = tf.keras.Input(shape=(tabular_dim,), name="meta")
        meta_feat = tf.keras.layers.Dense(48, activation="swish", kernel_initializer="he_normal", name="meta_dense1")(meta_input)
        meta_feat = tf.keras.layers.BatchNormalization(name="meta_bn1")(meta_feat)
        meta_feat = tf.keras.layers.Dropout(0.20, name="meta_drop1")(meta_feat)
        meta_feat = tf.keras.layers.Dense(24, activation="swish", kernel_initializer="he_normal", name="meta_dense2")(meta_feat)

        fused = tf.keras.layers.Concatenate(name="fusion")([image_feat, meta_feat])
        inputs.append(meta_input)

    fused = tf.keras.layers.Dense(
        int(spec["fusion_dense"]),
        activation="swish",
        kernel_initializer="he_normal",
        name="fusion_dense",
    )(fused)
    fused = tf.keras.layers.BatchNormalization(name="fusion_bn")(fused)
    fused = tf.keras.layers.Dropout(float(spec["head_dropout"]), name="fusion_drop")(fused)

    output = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(fused)
    model = tf.keras.Model(inputs=inputs, outputs=output, name=f"ham10000_custom_cnn_{model_size}")

    if optimizer is None:
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    return model


def _normalise_weights(backbone_weights: str | Path | None) -> str | None:
    if backbone_weights is None:
        return None
    value = str(backbone_weights).lower()
    if value in {"none", "null", "random"}:
        return None
    if value == "imagenet":
        return "imagenet"
    path = Path(backbone_weights).expanduser()
    try:
        file_stat = path.stat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Local backbone weights not found: {path}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError(f"Local backbone weights must be a file: {path}")
    # macOS placeholders have a logical size but reading them starts hydration.
    if getattr(file_stat, "st_flags", 0) & getattr(stat, "SF_DATALESS", 0x40000000):
        raise OSError(f"Backbone weights are not available offline (dataless): {path}")
    if file_stat.st_size == 0:
        raise ValueError(f"Local backbone weights are empty: {path}")
    if path.suffix.lower() not in {".h5", ".hdf5", ".keras"}:
        raise ValueError("Local backbone weights must be a .h5, .hdf5 or .keras file.")
    return str(path.resolve())


def _reject_dataless_imagenet_cache(backbone: str) -> None:
    filenames = {
        "efficientnetb0": "efficientnetb0_notop.h5",
        "resnet50": "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5",
        "mobilenetv3small": "weights_mobilenet_v3_small_224_1.0_float_no_top_v2.h5",
    }
    keras_dir = Path(os.environ.get("KERAS_HOME", str(Path.home() / ".keras"))).expanduser()
    # Keras falls back to /tmp/.keras when its configured cache is not writable.
    for cache_dir in (keras_dir, Path("/tmp/.keras")):
        candidate = cache_dir / "models" / filenames[backbone]
        try:
            file_stat = candidate.stat()
        except FileNotFoundError:
            continue
        if getattr(file_stat, "st_flags", 0) & getattr(stat, "SF_DATALESS", 0x40000000):
            raise OSError(f"ImageNet cache is not available offline (dataless): {candidate}")


def _build_backbone(backbone: str, image_size: int, backbone_weights: str | Path | None):
    backbone = str(backbone).lower()
    if backbone not in {"efficientnetb0", "resnet50", "mobilenetv3small"}:
        raise ValueError("Unsupported backbone. Expected efficientnetb0, resnet50 or mobilenetv3small.")
    weights = _normalise_weights(backbone_weights)
    if weights == "imagenet":
        _reject_dataless_imagenet_cache(backbone)
    input_shape = (image_size, image_size, 3)
    local_weights = weights if weights not in {None, "imagenet"} else None

    if local_weights and Path(local_weights).suffix.lower() == ".keras":
        # A full backbone archive preserves weight-free preprocessing layers too.
        # EfficientNet's ImageNet graph includes an extra Rescaling layer which
        # cannot be recovered faithfully from an arbitrary H5 weights file alone.
        base = tf.keras.models.load_model(local_weights, compile=False)
        normalised_name = base.name.lower().replace("_", "")
        if backbone not in normalised_name:
            raise ValueError(f"Archive backbone name '{base.name}' does not match '{backbone}'.")
        if len(base.inputs) != 1 or len(base.outputs) != 1:
            raise ValueError("Local .keras archive must contain a single-input, single-output backbone.")
        shape = tuple(base.inputs[0].shape)
        if len(shape) != 4 or shape[-1] != 3 or any(
            actual is not None and int(actual) != expected
            for actual, expected in zip(shape[1:3], input_shape[:2])
        ):
            raise ValueError(f"Local backbone input shape {shape} is incompatible with {input_shape}.")
        if len(base.outputs[0].shape) != 4:
            raise ValueError("Local .keras archive must be a feature backbone without a classifier head.")
        if backbone == "mobilenetv3small" and any(
            isinstance(layer, tf.keras.layers.Rescaling) for layer in base.layers
        ):
            raise ValueError("MobileNetV3 archive must have include_preprocessing=False (inputs in [-1, 1]).")
        return tf.keras.Model(base.inputs[0], base.outputs[0], name=f"{backbone}_backbone")

    if local_weights and backbone == "efficientnetb0":
        raise ValueError(
            "EfficientNet H5 weights do not specify the preprocessing graph. "
            "Use a complete EfficientNet backbone .keras archive, or 'imagenet' with its local Keras cache."
        )
    constructor_weights = None if local_weights else weights

    if backbone == "efficientnetb0":
        base = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=constructor_weights,
            input_shape=input_shape,
            # Keras derives the ImageNet weight filename from this name.
            name=backbone,
        )

    elif backbone == "resnet50":
        base = tf.keras.applications.ResNet50(
            include_top=False,
            weights=constructor_weights,
            input_shape=input_shape,
            name=f"{backbone}_backbone",
        )

    elif backbone == "mobilenetv3small":
        base = tf.keras.applications.MobileNetV3Small(
            include_top=False,
            weights=constructor_weights,
            input_shape=input_shape,
            include_preprocessing=False,
            name=f"{backbone}_backbone",
        )

    if local_weights:
        base.load_weights(local_weights)
    if base.name != f"{backbone}_backbone":
        base = tf.keras.Model(base.inputs[0], base.outputs[0], name=f"{backbone}_backbone")
    return base


def set_transfer_backbone_trainable(
    model: tf.keras.Model,
    unfreeze_last_n: int = 0,
    freeze_batch_norm: bool = True,
) -> None:
    """Freeze the backbone except its last N weighted layers, optionally excluding BN."""
    backbones = [layer for layer in model.layers if layer.name.endswith("_backbone")]
    if not backbones:
        backbones = [
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model)
            and any(name in layer.name.lower() for name in ("efficientnet", "resnet", "mobilenet"))
        ]
    if not backbones:
        return

    backbone = backbones[0]
    if int(unfreeze_last_n) <= 0:
        backbone.trainable = False
        return

    # Setting the parent's flag recursively updates its children in Keras.
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = False
    candidates = [
        layer
        for layer in backbone.layers
        if layer.weights
        and not isinstance(layer, tf.keras.layers.Normalization)
        and not (freeze_batch_norm and isinstance(layer, tf.keras.layers.BatchNormalization))
    ]
    for layer in candidates[-int(unfreeze_last_n):]:
        layer.trainable = True


def build_transfer_model(
    image_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = LEARNING_RATE,
    augmentation: tf.keras.layers.Layer | None = None,
    optimizer: tf.keras.optimizers.Optimizer | None = None,
    loss: tf.keras.losses.Loss | str = "categorical_crossentropy",
    tabular_dim: int = 0,
    backbone: str = BACKBONE,
    backbone_weights: str | Path | None = BACKBONE_WEIGHTS,
    freeze_backbone: bool = True,
    unfreeze_last_n: int = 0,
    freeze_batch_norm: bool = True,
    head_dropout: float = 0.35,
) -> tf.keras.Model:
    image_input = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    x = image_input
    if augmentation is not None:
        x = augmentation(x)

    base = _build_backbone(
        backbone=backbone,
        image_size=image_size,
        backbone_weights=backbone_weights,
    )
    x = BackbonePreprocess(backbone=backbone, name=f"{backbone}_preprocess")(x)
    # The default keeps pretrained statistics and stochastic layers in inference
    # mode. Opting into BN fine-tuning must propagate the outer training flag.
    x = base(x, training=False) if freeze_batch_norm else base(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    image_feat = tf.keras.layers.Dense(
        256,
        activation="swish",
        kernel_initializer="he_normal",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="image_dense",
    )(x)
    image_feat = tf.keras.layers.BatchNormalization(name="image_bn")(image_feat)
    image_feat = tf.keras.layers.Dropout(float(head_dropout), name="image_drop")(image_feat)

    inputs = [image_input]
    fused = image_feat
    if tabular_dim > 0:
        meta_input = tf.keras.Input(shape=(tabular_dim,), name="meta")
        meta_feat = tf.keras.layers.Dense(48, activation="swish", kernel_initializer="he_normal", name="meta_dense1")(meta_input)
        meta_feat = tf.keras.layers.BatchNormalization(name="meta_bn1")(meta_feat)
        meta_feat = tf.keras.layers.Dropout(0.20, name="meta_drop1")(meta_feat)
        meta_feat = tf.keras.layers.Dense(24, activation="swish", kernel_initializer="he_normal", name="meta_dense2")(meta_feat)
        fused = tf.keras.layers.Concatenate(name="fusion")([image_feat, meta_feat])
        inputs.append(meta_input)

    fused = tf.keras.layers.Dense(
        160,
        activation="swish",
        kernel_initializer="he_normal",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="fusion_dense",
    )(fused)
    fused = tf.keras.layers.BatchNormalization(name="fusion_bn")(fused)
    fused = tf.keras.layers.Dropout(float(head_dropout), name="fusion_drop")(fused)

    output = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(fused)
    model = tf.keras.Model(inputs=inputs, outputs=output, name=f"ham10000_transfer_{backbone}")

    if freeze_backbone:
        set_transfer_backbone_trainable(
            model,
            unfreeze_last_n=0,
            freeze_batch_norm=freeze_batch_norm,
        )
    elif int(unfreeze_last_n) > 0:
        set_transfer_backbone_trainable(
            model,
            unfreeze_last_n=int(unfreeze_last_n),
            freeze_batch_norm=freeze_batch_norm,
        )
    else:
        base.trainable = True
        if freeze_batch_norm:
            for layer in base.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False

    if optimizer is None:
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    return model
