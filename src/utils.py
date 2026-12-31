"""Filesystem and TensorFlow runtime helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf


def set_global_seed(seed: int) -> None:
    """Set seeds across Python, NumPy, and TensorFlow."""
    configure_tf_data_runtime()
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def configure_tf_data_runtime() -> bool:
    """Opt into synchronous/eager dataset execution before creating datasets.

    This is a process-wide fallback for local TensorFlow input-pipeline hangs,
    not a model-quality setting. Restart the process to disable it once enabled.
    """
    value = os.environ.get("SKIN_CANCER_TF_DATA_DEBUG", "0").strip().lower()
    if value not in {"0", "1", "false", "true"}:
        raise ValueError("SKIN_CANCER_TF_DATA_DEBUG must be 0, 1, false, or true.")
    enabled = value in {"1", "true"}
    if enabled:
        tf.data.experimental.enable_debug_mode()
        # On the local macOS/TF 2.21 runtime, first use of the antialias resize
        # kernel from a dataset worker can stall. Initialize it eagerly on the
        # caller thread; real images still follow the unchanged resize pipeline.
        tf.image.resize(tf.zeros((12, 12, 3), dtype=tf.float32), (8, 8), antialias=True).numpy()
    return enabled


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def print_class_distribution(name: str, labels: np.ndarray, index_to_class: dict[int, str]) -> None:
    unique, counts = np.unique(labels, return_counts=True)
    summary = {index_to_class[int(i)]: int(c) for i, c in zip(unique, counts)}
    print(f"{name} size={len(labels)} class_distribution={summary}")


def save_json(data: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
