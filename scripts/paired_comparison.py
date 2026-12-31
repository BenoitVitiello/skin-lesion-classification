"""Compare two finalized HAM10000 runs with a paired lesion bootstrap.

Run from the repository root with python -m scripts.paired_comparison.
Intervals condition on the two fitted models and their shared test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from scripts.audit_prediction_rigor import (
    interval_summary,
    lesion_blocks,
    sample_lesion_indices,
    score_predictions,
    validate_inputs,
)
from src import config
from src.inference import load_bound_postprocessing
from src.provenance import fingerprint_payload, sha256_file

METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "malignant_class_recall")
DELTA = "paired_efficientnetb0_minus_custom_cnn"


def _read_run(run_dir: Path, family: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    run = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    test = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    if run["model_type"] != family or (family == "transfer" and run["backbone"] != "efficientnetb0"):
        raise ValueError(f"Unexpected model for {family}.")
    protocol = test.get("inference_protocol", {})
    fingerprint = run.get("final_inference", {}).get("protocol_fingerprint")
    if (
        not run.get("finalized")
        or test.get("postprocessing_status") != "matched_finalized_protocol"
        or protocol.get("fingerprint") != fingerprint
        or fingerprint_payload({k: v for k, v in protocol.items() if k != "fingerprint"}) != fingerprint
    ):
        raise ValueError("Test outputs must match the finalized inference protocol.")
    manifest_path = run_dir / "splits.csv"
    scales, temperature, _ = load_bound_postprocessing(
        {"postprocessing": run_dir / "postprocessing.json"}, protocol, run,
        num_classes=config.NUM_CLASSES, strict=True, allow_legacy=False,
        split_manifest_sha256=sha256_file(manifest_path),
    )
    for field, value in (("inference_scaling", scales), ("temperature_calibration", temperature)):
        if test[field] != ("enabled" if value is not None else "disabled"):
            raise ValueError(f"Test evaluation overrode validation-fitted {field}.")

    frame = pd.read_csv(run_dir / "predictions_test.csv")
    splits = pd.read_csv(manifest_path)
    validate_inputs(frame, splits, run)
    if set(splits["split"]) != {"train", "val", "test"}:
        raise ValueError("Expected complete train, val and test partitions.")
    if any(splits[key].astype(str).str.strip().eq("").any() for key in ("image_id", "lesion_id")):
        raise ValueError("Missing image or lesion IDs.")
    if not splits["dx"].map(config.CLASS_TO_INDEX).eq(splits["label"]).all():
        raise ValueError("Manifest class names and labels disagree.")
    matrix = confusion_matrix(frame["true_label"], frame["pred_label"], labels=range(config.NUM_CLASSES))
    if not np.array_equal(matrix, test["confusion_matrix"]):
        raise ValueError("Predictions disagree with the evaluated confusion matrix.")

    # Local paths and model weights differ by construction.
    manifest = splits.set_index("image_id").drop(columns="image_path", errors="ignore").sort_index(axis=1)
    settings = {k: v for k, v in protocol.items() if k not in {"models", "fingerprint"}}
    settings["ensemble_size"] = len(protocol["models"])
    return frame.set_index("image_id"), manifest, settings


def compare_runs(cnn_dir: Path, efficientnet_dir: Path, *, replicates: int = 2000, seed: int = 20260907) -> dict:
    if replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates.")
    cnn, manifest, settings = _read_run(cnn_dir, "custom_cnn")
    eff, other_manifest, other_settings = _read_run(efficientnet_dir, "transfer")
    if not manifest.sort_index().equals(other_manifest.sort_index()):
        raise ValueError("Split assignments, labels or metadata differ between runs.")
    if settings != other_settings:
        raise ValueError("Inference settings differ between runs.")

    # Align both prediction vectors by ID before making a single draw for both models.
    test = manifest.loc[manifest["split"] == "test"]
    truth = test["label"].to_numpy(dtype=int)
    left = cnn.loc[test.index, "pred_label"].to_numpy(dtype=int)
    right = eff.loc[test.index, "pred_label"].to_numpy(dtype=int)
    blocks = lesion_blocks(test["lesion_id"].to_numpy())
    if len(blocks) < 2:
        raise ValueError("At least two independent lesion clusters are required.")

    def paired_scores(indices):
        def score(predictions):
            scores = score_predictions(truth[indices], predictions[indices])
            return {name: scores[name] for name in METRICS}

        a, b = score(left), score(right)
        return {
            "custom_cnn": a, "efficientnetb0": b,
            DELTA: {name: b[name] - a[name] for name in METRICS},
        }

    point = paired_scores(np.arange(len(test)))
    rng = np.random.default_rng(seed)
    samples = [paired_scores(sample_lesion_indices(blocks, rng)) for _ in range(replicates)]
    return {
        "schema_version": 1,
        "n_images": len(test), "n_lesions": len(blocks),
        "correct_predictions": {
            "both": int(np.sum((left == truth) & (right == truth))),
            "custom_cnn_only": int(np.sum((left == truth) & (right != truth))),
            "efficientnetb0_only": int(np.sum((left != truth) & (right == truth))),
            "neither": int(np.sum((left != truth) & (right != truth))),
        },
        "output": "validation_adjusted",
        "exact_recall_classes": list(config.MALIGNANT_CLASSES),
        "bootstrap": {
            "unit": "lesion_id", "replicates": replicates, "seed": seed, "confidence": 0.95,
            "method": "paired_unstratified_percentile", "estimand": "image_weighted",
        },
        "comparison": {
            name: interval_summary(values, [s[name] for s in samples], 0.95)
            for name, values in point.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn-dir", type=Path, required=True)
    parser.add_argument("--efficientnet-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New aggregate JSON file")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260907)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new file to preserve existing results.")
    summary = compare_runs(args.cnn_dir, args.efficientnet_dir, replicates=args.replicates, seed=args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
