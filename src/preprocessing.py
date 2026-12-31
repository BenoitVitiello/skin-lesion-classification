import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from src.config import NUM_CLASSES
from src.tabular import (
    build_tabular_preprocessor as build_tabular_preprocessor,
    encode_tabular_features as encode_tabular_features,
)


def build_augmentation_layer(strength: str = "medium") -> tf.keras.Sequential:
    strength = str(strength).lower()
    configs = {
        "light": {
            "rotation": 0.04,
            "translation": 0.035,
            "zoom": 0.06,
            "contrast": 0.08,
            "brightness": 0.04,
            "sharpness": None,
            "blur": None,
        },
        "medium": {
            "rotation": 0.06,
            "translation": 0.05,
            "zoom": 0.08,
            "contrast": 0.12,
            "brightness": 0.06,
            "sharpness": None,
            "blur": None,
        },
        "strong": {
            "rotation": 0.08,
            "translation": 0.07,
            "zoom": 0.12,
            "contrast": 0.16,
            "brightness": 0.08,
            "sharpness": 0.10,
            "blur": 0.12,
        },
    }
    if strength not in configs:
        raise ValueError(f"Unsupported augmentation strength '{strength}'. Expected one of {sorted(configs)}.")
    cfg = configs[strength]

    layers: list[tf.keras.layers.Layer] = [
        tf.keras.layers.RandomFlip(mode="horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(factor=cfg["rotation"], fill_mode="reflect"),
        tf.keras.layers.RandomTranslation(height_factor=cfg["translation"], width_factor=cfg["translation"], fill_mode="reflect"),
        tf.keras.layers.RandomZoom(height_factor=cfg["zoom"], width_factor=cfg["zoom"], fill_mode="reflect"),
        tf.keras.layers.RandomContrast(factor=cfg["contrast"]),
        tf.keras.layers.RandomBrightness(factor=cfg["brightness"], value_range=(0.0, 1.0)),
    ]
    if cfg["sharpness"] is not None and hasattr(tf.keras.layers, "RandomSharpness"):
        layers.append(tf.keras.layers.RandomSharpness(factor=cfg["sharpness"], value_range=(0.0, 1.0)))
    if cfg["blur"] is not None and hasattr(tf.keras.layers, "RandomGaussianBlur"):
        layers.append(
            tf.keras.layers.RandomGaussianBlur(
                factor=cfg["blur"],
                kernel_size=3,
                sigma=0.65,
                value_range=(0.0, 1.0),
            )
        )

    return tf.keras.Sequential(
        layers,
        name="augmentation",
    )


def _resize_image(image: tf.Tensor, image_size: int, resize_mode: str) -> tf.Tensor:
    if resize_mode == "stretch":
        return tf.image.resize(image, (image_size, image_size), antialias=True)
    if resize_mode != "pad":
        raise ValueError(f"Unsupported resize_mode '{resize_mode}'. Expected 'pad' or 'stretch'.")
    return tf.image.resize_with_pad(image, image_size, image_size, antialias=True)


def _decode_image(path: tf.Tensor, image_size: int, resize_mode: str = "pad") -> tf.Tensor:
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image_bytes, channels=3)
    image = _resize_image(image, image_size=image_size, resize_mode=resize_mode)
    image = tf.cast(image, tf.float32) / 255.0
    return image


def make_dataset(
    frame: pd.DataFrame,
    image_size: int,
    batch_size: int,
    seed: int,
    shuffle: bool,
    tabular_features: np.ndarray | None = None,
    resize_mode: str = "pad",
    cache: bool = False,
) -> tf.data.Dataset:
    paths = frame["image_path"].astype(str).to_numpy()
    labels = frame["label"].to_numpy(dtype=np.int32)

    if tabular_features is None:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    else:
        if len(tabular_features) != len(frame):
            raise ValueError("tabular_features length must match dataframe length")
        ds = tf.data.Dataset.from_tensor_slices((paths, tabular_features.astype(np.float32), labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(frame), seed=seed, reshuffle_each_iteration=True)

    def _map_image(path: tf.Tensor, label: tf.Tensor):
        image = _decode_image(path, image_size=image_size, resize_mode=resize_mode)
        one_hot = tf.one_hot(label, depth=NUM_CLASSES, dtype=tf.float32)
        return image, one_hot

    def _map_multi(path: tf.Tensor, meta: tf.Tensor, label: tf.Tensor):
        image = _decode_image(path, image_size=image_size, resize_mode=resize_mode)
        one_hot = tf.one_hot(label, depth=NUM_CLASSES, dtype=tf.float32)
        return {"image": image, "meta": meta}, one_hot

    if tabular_features is None:
        ds = ds.map(_map_image, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(_map_multi, num_parallel_calls=tf.data.AUTOTUNE)

    if cache:
        ds = ds.cache()

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def apply_mixup(dataset: tf.data.Dataset, alpha: float, seed: int) -> tf.data.Dataset:
    if alpha <= 0.0:
        return dataset

    alpha_value = float(alpha)

    def _sample_coeff(batch_size: tf.Tensor) -> tf.Tensor:
        shape = tf.reshape(batch_size, (1,))
        gamma_a = tf.random.gamma(shape=shape, alpha=alpha_value, seed=seed)
        gamma_b = tf.random.gamma(shape=shape, alpha=alpha_value, seed=seed + 1)
        return gamma_a / (gamma_a + gamma_b + 1e-7)

    def _mix_batch(inputs, labels):
        batch_size = tf.shape(labels)[0]
        indices = tf.random.shuffle(tf.range(batch_size), seed=seed + 7)
        lam = _sample_coeff(batch_size)

        shuffled_labels = tf.gather(labels, indices)
        lam_y = tf.reshape(lam, (batch_size, 1))
        mixed_labels = lam_y * labels + (1.0 - lam_y) * shuffled_labels

        if isinstance(inputs, dict):
            images = inputs["image"]
            metas = inputs["meta"]
            images_s = tf.gather(images, indices)
            metas_s = tf.gather(metas, indices)

            lam_x = tf.reshape(lam, (batch_size, 1, 1, 1))
            lam_m = tf.reshape(lam, (batch_size, 1))
            mixed_images = lam_x * images + (1.0 - lam_x) * images_s
            mixed_meta = lam_m * metas + (1.0 - lam_m) * metas_s
            return {"image": mixed_images, "meta": mixed_meta}, mixed_labels

        images_s = tf.gather(inputs, indices)
        lam_x = tf.reshape(lam, (batch_size, 1, 1, 1))
        mixed_images = lam_x * inputs + (1.0 - lam_x) * images_s
        return mixed_images, mixed_labels

    return dataset.map(_mix_batch, num_parallel_calls=tf.data.AUTOTUNE)


def compute_class_sampling_probs(train_labels: np.ndarray, num_classes: int, power: float = 0.45) -> np.ndarray:
    """Interpolate class sampling between natural prior and uniform.

    power=0.0 preserves the empirical class distribution.
    power=1.0 samples classes uniformly.
    Values above 1.0 are allowed but intentionally over-sample rare classes.
    """
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    natural = counts / counts.sum()
    exponent = max(0.0, 1.0 - float(power))
    probs = natural**exponent
    probs = probs / probs.sum()
    return probs.astype(np.float32)


def make_balanced_train_dataset(
    frame: pd.DataFrame,
    image_size: int,
    batch_size: int,
    seed: int,
    num_classes: int,
    sampling_probs: np.ndarray,
    tabular_features: np.ndarray | None = None,
    resize_mode: str = "pad",
    cache: bool = False,
) -> tf.data.Dataset:
    paths_all = frame["image_path"].astype(str).to_numpy()
    labels_all = frame["label"].to_numpy(dtype=np.int32)
    tabular_all = None if tabular_features is None else tabular_features.astype(np.float32)

    class_datasets = []
    available_classes = []

    for class_idx in range(num_classes):
        class_indices = np.where(labels_all == class_idx)[0]
        if len(class_indices) == 0:
            continue

        class_paths = paths_all[class_indices]
        class_labels = labels_all[class_indices]
        class_meta = None if tabular_all is None else tabular_all[class_indices]

        if class_meta is None:
            class_ds = tf.data.Dataset.from_tensor_slices((class_paths, class_labels))

            def _load_image(path: tf.Tensor, label: tf.Tensor):
                image = _decode_image(path, image_size=image_size, resize_mode=resize_mode)
                one_hot = tf.one_hot(label, depth=num_classes, dtype=tf.float32)
                return image, one_hot

            load_fn = _load_image
        else:
            class_ds = tf.data.Dataset.from_tensor_slices((class_paths, class_meta, class_labels))

            def _load_multi(path: tf.Tensor, meta: tf.Tensor, label: tf.Tensor):
                image = _decode_image(path, image_size=image_size, resize_mode=resize_mode)
                one_hot = tf.one_hot(label, depth=num_classes, dtype=tf.float32)
                return {"image": image, "meta": meta}, one_hot

            load_fn = _load_multi

        if cache:
            class_ds = class_ds.map(load_fn, num_parallel_calls=tf.data.AUTOTUNE).cache()

        class_ds = class_ds.shuffle(
            buffer_size=max(32, len(class_indices)),
            seed=seed + int(class_idx),
            reshuffle_each_iteration=True,
        )
        if not cache:
            # Shuffle small paths/metadata, not every decoded image in the class.
            class_ds = class_ds.map(load_fn, num_parallel_calls=tf.data.AUTOTUNE)
        class_ds = class_ds.repeat()

        class_datasets.append(class_ds)
        available_classes.append(class_idx)

    weights = np.asarray([float(sampling_probs[idx]) for idx in available_classes], dtype=np.float32)
    weights = weights / weights.sum()

    sampled_ds = tf.data.Dataset.sample_from_datasets(
        class_datasets,
        weights=weights.tolist(),
        seed=seed,
        stop_on_empty_dataset=False,
    )
    sampled_ds = sampled_ds.batch(batch_size)
    sampled_ds = sampled_ds.prefetch(tf.data.AUTOTUNE)
    return sampled_ds


def compute_class_weights(train_labels: np.ndarray, max_weight: float = 5.0) -> dict[int, float]:
    classes = np.unique(train_labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_labels)
    out = {}
    for c, w in zip(classes, weights):
        out[int(c)] = float(min(max_weight, float(w)))
    return out


def compute_focal_alpha(train_labels: np.ndarray, num_classes: int, power: float = 0.35) -> np.ndarray:
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    inv = (counts.sum() / counts) ** float(power)
    alpha = inv / inv.sum()
    return alpha.astype(np.float32)
