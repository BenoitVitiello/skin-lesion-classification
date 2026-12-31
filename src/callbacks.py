"""Validation metrics and checkpoint selection shared by both training phases."""

from pathlib import Path
from shutil import copyfile

import numpy as np
import tensorflow as tf

from src import config
from src.metrics import compute_classification_scores, compute_macro_auc_ovr, tune_inference_scales
from src.utils import save_json


class ValidationMetrics(tf.keras.callbacks.Callback):
    def __init__(self, dataset, labels, args):
        super().__init__()
        self.dataset = dataset
        self.labels = labels
        self.objective = args.scale_objective
        self.tune = args.epoch_scale_tuning
        self.rounds = args.scale_rounds

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return

        probabilities = self.model.predict(self.dataset, verbose=0)
        scores = compute_classification_scores(
            self.labels, probabilities.argmax(axis=1), config.MALIGNANT_INDICES, num_classes=config.NUM_CLASSES
        )
        logs.update({f"val_{key}": score for key, score in scores.items()})
        logs["val_macro_auc_ovr"] = compute_macro_auc_ovr(self.labels, probabilities, config.NUM_CLASSES)

        if self.tune:
            tuned = tune_inference_scales(
                y_true=self.labels,
                y_prob=probabilities,
                num_classes=config.NUM_CLASSES,
                malignant_indices=config.MALIGNANT_INDICES,
                objective=self.objective,
                rounds=self.rounds,
            )
            logs.update({f"val_tuned_{key}": score for key, score in tuned["tuned_metrics"].items()})


class TopKCheckpoint(tf.keras.callbacks.Callback):
    """Keep the highest validation scores across warm-up and fine-tuning. Earlier ties win."""

    def __init__(self, paths, monitor, top_k):
        super().__init__()
        self.paths = paths
        self.monitor = monitor
        self.top_k = max(1, top_k)
        self.saved = []

    def on_epoch_end(self, epoch, logs=None):
        value = (logs or {}).get(self.monitor)
        if value is None or not np.isfinite(value):
            return
        score = float(value)
        if len(self.saved) == self.top_k and score <= self.saved[-1]["metric_value"]:
            return

        name = f"epoch_{epoch + 1:03d}_{self.monitor}_{score:.5f}.keras"
        path = self.paths["checkpoints_dir"] / name
        self.model.save(str(path))
        if not self.saved or score > self.saved[0]["metric_value"]:
            copyfile(path, self.paths["best_model_path"])

        self.saved.append({
            "epoch": epoch + 1, "metric_name": self.monitor, "metric_value": score, "path": str(path),
        })
        self.saved.sort(key=lambda item: item["metric_value"], reverse=True)
        if len(self.saved) > self.top_k:
            Path(self.saved.pop()["path"]).unlink(missing_ok=True)
        save_json(
            {"monitor": self.monitor, "mode": "max", "top_k": self.top_k, "checkpoints": self.saved},
            self.paths["top_k_manifest"],
        )
