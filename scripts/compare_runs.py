#!/usr/bin/env python3
"""Collect an experiment table from saved runs."""

import argparse
import csv
import json
from pathlib import Path

METRICS = (
    "accuracy", "macro_f1", "balanced_accuracy", "malignant_class_recall",
    "sensitivity_weighted_score", "macro_auc_ovr",
)


def run_scores(metrics: dict) -> dict:
    # The first experiments used different names for these two metrics.
    aliases = {"malignant_class_recall": "malignant_recall", "sensitivity_weighted_score": "clinical_score"}
    return {key: metrics[key if key in metrics else aliases.get(key, key)] for key in METRICS}


def row(run_dir: Path) -> dict:
    def read(stem):
        return json.loads((run_dir / f"{stem}.json").read_text(encoding="utf-8"))

    config = read("run_config")
    metrics = read("test_metrics")
    calibration = metrics.get("calibration", {}).get("after_temperature", {})
    return {
        "run_name": run_dir.name,
        **{key: config.get(key) for key in ("model_type", "model_size", "backbone", "backbone_weights")},
        "split_group": config.get("split_group_column"),
        "image_size": config["image_size"],
        "best_epoch": read("training_summary")["best_epoch"],
        **run_scores(metrics),
        "nll": calibration.get("nll"),
        "ece": calibration.get("ece"),
        "tta_rounds": metrics.get("tta_rounds"),
        "ensemble_models": metrics.get("ensemble_models"),
    }


def write_table(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--runs", required=True, help="Comma-separated run names.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    names = [name.strip() for name in args.runs.split(",") if name.strip()]
    if not names:
        parser.error("Provide at least one run.")
    rows = [row(args.results_dir / name) for name in names]
    output = args.output or args.results_dir / "run_comparison.csv"
    write_table(output, rows)
    for result in sorted(rows, key=lambda r: r["sensitivity_weighted_score"], reverse=True):
        print(f"{result['run_name']}: macro-F1 {result['macro_f1']:.4f}, balanced accuracy {result['balanced_accuracy']:.2%}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
