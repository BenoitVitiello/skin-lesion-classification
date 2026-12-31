#!/usr/bin/env python3
"""Audit saved test predictions without loading a model or changing its outputs.

Run from the repository root with ``python3 -m scripts.audit_prediction_rigor
--run-dir results/custom_cnn_20260831_cpu``. All outputs are new audit artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config
from src.metrics import (
    compute_binary_malignant_scores,
    compute_calibration_metrics,
    compute_classification_scores,
)


def lesion_blocks(lesion_ids: np.ndarray) -> list[np.ndarray]:
    """Return every image index in each lesion, preserving first-seen order."""
    ids = np.asarray(lesion_ids)
    if ids.ndim != 1 or len(ids) == 0 or pd.isna(ids).any():
        raise ValueError("A nonempty, complete lesion_id vector is required.")
    if any(not str(value).strip() for value in ids):
        raise ValueError("Blank lesion IDs cannot define bootstrap clusters.")
    groups: dict[str, list[int]] = {}
    for index, value in enumerate(ids):
        groups.setdefault(str(value), []).append(index)
    return [np.asarray(indices, dtype=int) for indices in groups.values()]


def sample_lesion_indices(blocks: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Sample N lesions with replacement, retaining all images per sampled lesion."""
    choices = rng.integers(0, len(blocks), size=len(blocks))
    return np.concatenate([blocks[index] for index in choices])


def binary_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Use shared definitions, with undefined fractions reported as NaN, not zero."""
    scores = compute_binary_malignant_scores(y_true, y_pred, config.MALIGNANT_INDICES)
    denominators = {
        "malignant_sensitivity": scores["tp_malignant"] + scores["fn_malignant"],
        "benign_specificity": scores["tn_benign"] + scores["fp_malignant"],
        "malignant_precision": scores["tp_malignant"] + scores["fp_malignant"],
        "benign_npv": scores["tn_benign"] + scores["fn_malignant"],
    }
    return {name: scores[name] if denominator else np.nan for name, denominator in denominators.items()}


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray, probabilities=None) -> dict:
    scores = {"accuracy": float(np.mean(y_true == y_pred))}
    scores.update(compute_classification_scores(
        y_true, y_pred, config.MALIGNANT_INDICES, num_classes=config.NUM_CLASSES,
    ))
    scores.update(binary_scores(y_true, y_pred))
    # Fixed-label macro-F1 remains defined by the project's zero_division=0 rule.
    # Recall averages require all relevant true classes to be represented.
    present = set(y_true.tolist())
    if not set(range(config.NUM_CLASSES)).issubset(present):
        scores["balanced_accuracy"] = np.nan
    if not set(config.MALIGNANT_INDICES).issubset(present):
        scores["malignant_class_recall"] = np.nan
    if not np.isfinite(scores["balanced_accuracy"] + scores["malignant_class_recall"]):
        scores["sensitivity_weighted_score"] = np.nan
    for class_id, name in config.INDEX_TO_CLASS.items():
        mask = y_true == class_id
        scores[f"recall_{name}"] = float(np.mean(y_pred[mask] == class_id)) if mask.any() else np.nan
    if probabilities is not None:
        per_class_auc = []
        for class_id in range(config.NUM_CLASSES):
            binary = y_true == class_id
            per_class_auc.append(
                float(roc_auc_score(binary, probabilities[:, class_id]))
                if binary.any() and (~binary).any() else np.nan
            )
        scores["macro_auc_ovr"] = float(np.mean(per_class_auc))
        malignant = np.isin(y_true, config.MALIGNANT_INDICES)
        scores["binary_malignant_auc"] = (
            float(roc_auc_score(malignant, probabilities[:, config.MALIGNANT_INDICES].sum(axis=1)))
            if malignant.any() and (~malignant).any() else np.nan
        )
        calibration = compute_calibration_metrics(y_true, probabilities, config.NUM_CLASSES)
        scores.update({key: calibration[key] for key in ("ece", "brier", "nll")})
    return scores


def interval_summary(point: dict, replicates: list[dict], confidence: float) -> dict:
    """Percentile intervals, exposing how many replicates define each metric."""
    tail = (1.0 - confidence) / 2.0
    output = {}
    for name, estimate in point.items():
        values = np.asarray([sample[name] for sample in replicates], dtype=float)
        values = values[np.isfinite(values)]
        bounds = np.quantile(values, [tail, 1.0 - tail]) if len(values) else [np.nan, np.nan]
        output[name] = {
            "estimate": float(estimate) if np.isfinite(estimate) else None,
            "lower": float(bounds[0]) if np.isfinite(bounds[0]) else None,
            "upper": float(bounds[1]) if np.isfinite(bounds[1]) else None,
            "valid_replicates": int(len(values)),
            "total_replicates": len(replicates),
        }
    return output


def bootstrap_comparison(frame: pd.DataFrame, baseline_class: int, replicates: int, seed: int, confidence: float) -> dict:
    y_true = frame["true_label"].to_numpy(dtype=int)
    y_pred = frame["pred_label"].to_numpy(dtype=int)
    probabilities = frame[[f"prob_{config.INDEX_TO_CLASS[i]}" for i in range(config.NUM_CLASSES)]].to_numpy()
    baseline = np.full(len(y_true), baseline_class, dtype=int)
    point = score_predictions(y_true, y_pred, probabilities)
    baseline_point = score_predictions(y_true, baseline)
    delta_point = {name: point[name] - value for name, value in baseline_point.items()}
    blocks = lesion_blocks(frame["lesion_id"].to_numpy())
    rng = np.random.default_rng(seed)
    samples, baseline_samples, delta_samples = [], [], []
    for _ in range(replicates):
        indices = sample_lesion_indices(blocks, rng)
        sample = score_predictions(y_true[indices], y_pred[indices], probabilities[indices])
        naive = score_predictions(y_true[indices], baseline[indices])
        samples.append(sample)
        baseline_samples.append(naive)
        delta_samples.append({name: sample[name] - value for name, value in naive.items()})
    return {
        "model": interval_summary(point, samples, confidence),
        "train_majority_baseline": interval_summary(baseline_point, baseline_samples, confidence),
        "paired_model_minus_baseline": interval_summary(delta_point, delta_samples, confidence),
    }


def age_group(value) -> str:
    if pd.isna(value):
        return "missing"
    for boundary, label in ((30, "<30"), (45, "30-44"), (60, "45-59"), (75, "60-74")):
        if float(value) < boundary:
            return label
    return "75+"


def subgroup_audit(frame: pd.DataFrame, replicates: int, seed: int, confidence: float) -> list[dict]:
    """Descriptive, unadjusted slices; no subgroup threshold selection or claims."""
    enriched = frame.assign(age_group=frame["age"].map(age_group))
    rng = np.random.default_rng(seed)
    output = []
    for field in ("age_group", "sex", "localization", "dx_type"):
        for value, group in enriched.groupby(enriched[field].fillna("missing"), sort=True):
            y_true = group["true_label"].to_numpy(dtype=int)
            y_pred = group["pred_label"].to_numpy(dtype=int)
            blocks = lesion_blocks(group["lesion_id"].to_numpy())
            malignant = np.isin(y_true, config.MALIGNANT_INDICES)
            n_positive = int(group.loc[malignant, "lesion_id"].nunique())
            n_negative = int(group.loc[~malignant, "lesion_id"].nunique())
            def scores(indices):
                return {"accuracy": float(np.mean(y_true[indices] == y_pred[indices])),
                        **binary_scores(y_true[indices], y_pred[indices])}
            point = scores(np.arange(len(group)))
            samples = [scores(sample_lesion_indices(blocks, rng)) for _ in range(replicates)]
            caution = []
            if len(blocks) < 30:
                caution.append("fewer_than_30_lesions")
            if n_positive < 20:
                caution.append("fewer_than_20_positive_lesions")
            if n_negative < 20:
                caution.append("fewer_than_20_negative_lesions")
            if len(blocks) < 2:
                caution.append("insufficient_clusters_for_interval")
            intervals = interval_summary(point, samples, confidence)
            if len(blocks) < 2:
                for interval in intervals.values():
                    interval["lower"] = interval["upper"] = None
            output.append({
                "field": field, "group": str(value), "n_images": len(group), "n_lesions": len(blocks),
                "n_positive_images": int(malignant.sum()), "n_negative_images": int((~malignant).sum()),
                "n_positive_lesions": n_positive, "n_negative_lesions": n_negative,
                "class_counts": {config.INDEX_TO_CLASS[i]: int(np.sum(y_true == i)) for i in range(config.NUM_CLASSES)},
                "cautions": caution, "metrics": intervals,
            })
    return output


def validate_inputs(frame: pd.DataFrame, splits: pd.DataFrame, run_config: dict) -> int:
    required = {"image_id", "lesion_id", "true_label", "pred_label", "age", "sex", "localization", "dx_type"}
    required.update(f"prob_{name}" for name in config.CLASS_TO_INDEX)
    if required - set(frame.columns):
        raise ValueError(f"Missing prediction columns: {sorted(required - set(frame.columns))}")
    if run_config.get("class_to_index") != config.CLASS_TO_INDEX:
        raise ValueError("Saved and current class mappings differ; refuse to reinterpret predictions.")
    lesion_blocks(frame["lesion_id"].to_numpy())
    if frame["image_id"].isna().any() or frame["image_id"].duplicated().any():
        raise ValueError("Prediction image IDs must be unique and complete.")
    if splits["image_id"].isna().any() or splits["image_id"].duplicated().any():
        raise ValueError("Split manifest image IDs must be unique and complete.")
    if splits["lesion_id"].isna().any() or (splits.groupby("lesion_id")["split"].nunique() > 1).any():
        raise ValueError("Split manifest has missing lesion IDs or lesion leakage.")
    test = splits.loc[splits["split"] == "test"].set_index("image_id")
    if set(frame["image_id"]) != set(test.index):
        raise ValueError("Saved predictions do not exactly cover the manifest test partition.")
    aligned = test.loc[frame["image_id"]]
    if not np.array_equal(aligned["lesion_id"].to_numpy(), frame["lesion_id"].to_numpy()):
        raise ValueError("Prediction lesion IDs disagree with the split manifest.")
    if not np.array_equal(aligned["label"].to_numpy(), frame["true_label"].to_numpy()):
        raise ValueError("Prediction labels disagree with the split manifest.")
    for field in ("age", "sex", "localization", "dx_type"):
        if field not in aligned:
            raise ValueError(f"Split manifest lacks subgroup field {field}.")
        expected = aligned[field].fillna("__MISSING__").astype(str).to_numpy()
        observed = frame[field].fillna("__MISSING__").astype(str).to_numpy()
        if not np.array_equal(expected, observed):
            raise ValueError(f"Prediction subgroup field {field} disagrees with the split manifest.")
    if (frame.groupby("lesion_id")["true_label"].nunique() > 1).any():
        raise ValueError("A lesion has inconsistent ground-truth labels.")
    for field in ("true_label", "pred_label"):
        if not frame[field].isin(range(config.NUM_CLASSES)).all():
            raise ValueError(f"Invalid class IDs in {field}.")
    probabilities = frame[[f"prob_{config.INDEX_TO_CLASS[i]}" for i in range(config.NUM_CLASSES)]].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Saved probabilities must be finite, nonnegative, and normalized.")
    if not np.array_equal(probabilities.argmax(axis=1), frame["pred_label"].to_numpy()):
        raise ValueError("Saved argmax predictions and probability columns disagree.")
    train = splits.loc[splits["split"] == "train", "label"]
    if train.empty or not train.isin(range(config.NUM_CLASSES)).all():
        raise ValueError("A nonempty valid training partition is required for the majority baseline.")
    # Deterministic tie break by class ID, using only the natural training prior.
    return int(np.argmax(np.bincount(train.to_numpy(dtype=int), minlength=config.NUM_CLASSES)))


def format_interval(interval: dict) -> str:
    if interval["estimate"] is None:
        return "undefined"
    value = f"{100 * interval['estimate']:.2f}%"
    if interval["lower"] is None:
        return value + " (interval unavailable)"
    return value + f" [{100 * interval['lower']:.2f}, {100 * interval['upper']:.2f}]"


def write_report(output_dir: Path, payload: dict, command: str) -> None:
    lines = ["# Retrospective test prediction audit", "", f"Run: `{payload['run_name']}`.", "",
             f"{payload['n_images']} images from {payload['n_lesions']} lesions. "
             f"{payload['bootstrap']['replicates']} lesion-cluster bootstrap replicates; "
             f"{100 * payload['bootstrap']['confidence']:.0f}% percentile intervals.", "",
             "| Metric | Model [interval] | Train-majority baseline [interval] | Paired difference, percentage points |",
             "|---|---:|---:|---:|"]
    for metric in ("accuracy", "macro_f1", "balanced_accuracy", "malignant_class_recall", "malignant_sensitivity", "benign_specificity", "malignant_precision", "benign_npv", "macro_auc_ovr", "binary_malignant_auc", "ece"):
        model = format_interval(payload["comparison"]["model"][metric])
        baseline = payload["comparison"]["train_majority_baseline"].get(metric)
        delta = payload["comparison"]["paired_model_minus_baseline"].get(metric)
        lines.append(f"| {metric} | {model} | {format_interval(baseline) if baseline else '—'} | {format_interval(delta) if delta else '—'} |")
    lines += ["", "The paired-difference entries use percentage-point units (displayed with % for consistency).",
              "", f"Baseline class: `{payload['baseline_class']}`, chosen from training labels only.", "",
              "`malignant_class_recall` averages the exact-class recalls of mel, bcc and akiec. "
              "`malignant_sensitivity` collapses those three classes into a single positive group; "
              "confusing mel with bcc is incorrect multiclass classification but a binary true positive. "
              "The positive group follows the project's definition and includes akiec (a mixed "
              "actinic-keratosis/intraepithelial-carcinoma category); it is not a separately validated clinical endpoint.", "",
              f"Binary confusion counts: `{payload['binary_confusion_counts']}`.", "",
              "## Subgroups", "", "Descriptive slices of the same test set. These are not adjusted fairness comparisons. "
              "Differences can reflect class mix, acquisition or diagnostic verification method. "
              "Small-group flags (<30 total lesions or <20 positive/negative lesions) are descriptive caution rules, "
              "not clinical adequacy criteria. Missing values remain a separate group.", "",
              "| Field | Group | Images / lesions | Positive / negative lesions | Accuracy | Binary sensitivity | Specificity | Cautions |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for row in payload["subgroups"]:
        metrics = row["metrics"]
        lines.append(f"| {row['field']} | {row['group']} | {row['n_images']} / {row['n_lesions']} | "
                     f"{row['n_positive_lesions']} / {row['n_negative_lesions']} | "
                     f"{format_interval(metrics['accuracy'])} | {format_interval(metrics['malignant_sensitivity'])} | "
                     f"{format_interval(metrics['benign_specificity'])} | {', '.join(row['cautions']) or '—'} |")
    lines += ["", "## Scope and limitations", ""] + [f"- {note}" for note in payload["limitations"]]
    lines += ["", "## Reproduce", "", "Run from the repository root:", "", "```sh", command, "```", "",
              "Use a new output directory for each audit; existing nonempty directories are refused. "
              "`audit.json` includes input SHA-256 hashes, bootstrap settings, all intervals, valid replicate counts, "
              "and class counts within each subgroup. `subgroups.csv` provides the same subgroup estimates in a flat table.", ""]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()
    if args.replicates < 100 or not 0 < args.confidence < 1:
        parser.error("Use at least 100 replicates and a confidence level strictly between 0 and 1.")
    output_dir = args.output_dir or args.run_dir / "rigor_audit_20260907"
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error("Output directory must be new or empty; previous artifacts will not be overwritten.")
    paths = [args.run_dir / name for name in ("predictions_test.csv", "splits.csv", "run_config.json")]
    frame, splits = pd.read_csv(paths[0]), pd.read_csv(paths[1])
    run_config = json.loads(paths[2].read_text(encoding="utf-8"))
    baseline_class = validate_inputs(frame, splits, run_config)
    print(f"Validated {len(frame)} test images / {frame['lesion_id'].nunique()} lesions. Computing cluster intervals...", flush=True)
    comparison = bootstrap_comparison(frame, baseline_class, args.replicates, args.seed, args.confidence)
    print("Computing descriptive subgroup intervals...", flush=True)
    subgroups = subgroup_audit(frame, args.replicates, args.seed + 1, args.confidence)
    binary = compute_binary_malignant_scores(frame["true_label"].to_numpy(), frame["pred_label"].to_numpy(), config.MALIGNANT_INDICES)
    payload = {
        "schema_version": 1, "run_name": args.run_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "n_images": len(frame), "n_lesions": int(frame["lesion_id"].nunique()),
        "class_to_index": config.CLASS_TO_INDEX, "positive_classes": list(config.MALIGNANT_CLASSES),
        "baseline_class": config.INDEX_TO_CLASS[baseline_class],
        "bootstrap": {"unit": "lesion_id", "replicates": args.replicates, "seed": args.seed,
                      "subgroup_seed": args.seed + 1, "confidence": args.confidence, "method": "unstratified_percentile",
                      "estimand": "image-weighted performance with lesion-cluster resampling"},
        "test_status": "previously_inspected_retrospective",
        "comparison": comparison, "binary_confusion_counts": {key: value for key, value in binary.items() if key.startswith(("tp_", "fn_", "fp_", "tn_"))},
        "subgroups": subgroups,
        "limitations": [
            "These test predictions and results were already inspected before this audit. No thresholds or model settings are selected here. Further model development needs a new independent locked evaluation set to support a confirmatory claim.",
            "Bootstrap intervals condition on one fitted run and one split; they do not quantify training-seed variability, model selection, institution shift, or prospective clinical performance.",
            "Each draw samples lesions uniformly with replacement and retains every image of each selected lesion. Estimates remain image-weighted, not lesion-level diagnostic decisions.",
            "Lesion IDs do not establish patient independence; patient-level clustering cannot be verified from these saved artifacts.",
            "Undefined denominators produce null estimates; undefined bootstrap replicates are excluded per metric and their valid counts are recorded. Sparse subgroup intervals and boundary estimates can be unstable.",
            "The fixed seven-class macro-F1 follows the existing zero_division=0 convention. Balanced accuracy and malignant-class recall are undefined if a required true class is absent in a bootstrap replicate.",
            "Subgroup intervals are descriptive and not corrected for multiple comparisons. dx_type denotes diagnostic verification method, not a demographic group. Skin-tone, site and device robustness are not established.",
            "No new images or models are evaluated; no data or predictions are changed. This is retrospective research evidence, not clinical validation.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for subgroup in subgroups:
        row = {key: value for key, value in subgroup.items() if key not in ("metrics", "class_counts")}
        row["cautions"] = ";".join(row["cautions"])
        row.update({f"count_{key}": value for key, value in subgroup["class_counts"].items()})
        for name, interval in subgroup["metrics"].items():
            row.update({f"{name}_{key}": value for key, value in interval.items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "subgroups.csv", index=False)
    command = " ".join(shlex.quote(value) for value in [
        "python3", "-m", "scripts.audit_prediction_rigor", "--run-dir", str(args.run_dir),
        "--output-dir", str(output_dir), "--replicates", str(args.replicates),
        "--seed", str(args.seed), "--confidence", str(args.confidence),
    ])
    write_report(output_dir, payload, command)
    print(f"Saved audit to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
