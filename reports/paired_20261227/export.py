"""Export only aggregate measurements from two complete local experiments."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.paired_comparison import METRICS, compare_runs
from src.config import CLASS_TO_INDEX
from src.inference import select_unique_model_paths
from src.provenance import sha256_file

MONITOR = "val_tuned_sensitivity_weighted_score"
CURVES = ("loss", "val_loss", "accuracy", "val_accuracy", "val_macro_f1", "val_balanced_accuracy", MONITOR)
SHARED = (
    "seed", "split_seed", "split_group_column", "image_size", "resize_mode", "batch_size",
    "epochs", "optimizer", "learning_rate", "lr_schedule", "weight_decay", "loss",
    "use_ema", "augmentation", "augmentation_strength", "use_tabular", "balanced_sampling",
    "sampling_power", "monitor_metric", "scale_objective", "top_k_checkpoints",
)


def inspect_run(root):
    def read(name):
        return json.loads((root / f"{name}.json").read_text(encoding="utf-8"))

    config = read("run_config")
    summary = read("training_summary")
    test = read("test_metrics")
    audit = read("data_integrity_audit")
    history = read("history")
    checkpoints = read("top_k_checkpoints")["checkpoints"]
    if not (
        summary["epochs_trained"] == config["epochs"] == 30
        and not config["fast_dev_run"]
        and all(config[f"{part}_size"] == config[f"full_{part}_size"] for part in ("train", "val", "test"))
        and audit["manifest_consistency"]["passed"]
        and not audit["integrity"]["leakage_detected"]
        and not audit["binary_hash_duplicates"]["cross_split_duplicate_groups"]
        and not audit["binary_hash_duplicates"]["missing_files"]
    ):
        raise ValueError(f"{root}: incomplete training or failed integrity audit")

    curves = np.array([history[key] for key in CURVES], dtype=float).T
    if curves.shape != (30, len(CURVES)) or not np.isfinite(curves).all():
        raise ValueError(f"{root}: incomplete epoch history")
    epochs = (np.argsort(-curves[:, -1], kind="stable")[:3] + 1).tolist()
    if epochs != [c["epoch"] for c in checkpoints] or epochs[0] != summary["best_epoch"]:
        raise ValueError(f"{root}: unexpected checkpoint selection")
    protocol = test["inference_protocol"]
    best = root / "models" / Path(summary["best_model_path"]).name
    _, selected = select_unique_model_paths(
        best_model_path=best, manifest_path=root / "top_k_checkpoints.json", top_k=3, strict=True,
    )
    if selected != protocol["models"] or sha256_file(best) != config["provenance"]["best_model_sha256"]:
        raise ValueError(f"{root}: evaluated weights do not match the selected checkpoints")
    return config, test, curves


def export(cnn, efficientnet, output):
    runs = {"custom_cnn": inspect_run(cnn), "efficientnetb0": inspect_run(efficientnet)}
    for field in SHARED:
        if runs["custom_cnn"][0][field] != runs["efficientnetb0"][0][field]:
            raise ValueError(f"Different training setting: {field}")
    summary = compare_runs(cnn, efficientnet)
    for model, (_, test, _) in runs.items():
        for metric in METRICS:
            np.testing.assert_allclose(summary["comparison"][model][metric]["estimate"], test[metric], atol=1e-10)
    output.mkdir(parents=True, exist_ok=False)
    (output / "paired_comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "learning_curves.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["model", "epoch", *CURVES])
        for model, (_, test, curves) in runs.items():
            writer.writerows([model, i, *row] for i, row in enumerate(curves, start=1))
            with (output / f"{model}_matrix.csv").open("x", encoding="utf-8", newline="") as matrix:
                counts = csv.writer(matrix, lineterminator="\n")
                counts.writerow(["actual", *CLASS_TO_INDEX])
                for name, row in zip(CLASS_TO_INDEX, test["confusion_matrix"], strict=True):
                    counts.writerow([name, *map(int, row)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn-dir", type=Path, required=True)
    parser.add_argument("--efficientnet-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export(args.cnn_dir, args.efficientnet_dir, args.output_dir)
