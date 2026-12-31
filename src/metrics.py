"""Pure NumPy/scikit-learn metrics and probability post-processing."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score


CANONICAL_SCORE_NAME = "sensitivity_weighted_score"
LEGACY_SCORE_NAME = "clinical_score"


def normalize_score_name(name: str) -> str:
    """Return the canonical public name for a model-selection score."""
    value = str(name)
    prefix = "tuned_" if value.startswith("tuned_") else ""
    base = value.removeprefix("tuned_")
    if base == LEGACY_SCORE_NAME:
        base = CANONICAL_SCORE_NAME
    return f"{prefix}{base}"


def metric_value(payload: dict, name: str, default=None):
    """Read a canonical metric while accepting historical result dictionaries."""
    canonical = normalize_score_name(name)
    if canonical in payload:
        return payload[canonical]
    if canonical == CANONICAL_SCORE_NAME and LEGACY_SCORE_NAME in payload:
        return payload[LEGACY_SCORE_NAME]
    return default


def compute_macro_auc_ovr(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> float:
    one_hot = np.eye(num_classes, dtype=np.float32)[y_true]
    try:
        return float(roc_auc_score(one_hot, y_prob, average="macro", multi_class="ovr"))
    except ValueError:
        return float("nan")


def compute_classification_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    malignant_indices: tuple[int, ...],
    *,
    num_classes: int,
    labels: Iterable[int] | None = None,
) -> dict:
    """Compute full-label multiclass scores used for model selection.

    ``malignant_class_recall`` is the unweighted mean recall of the specified
    malignant classes. It is deliberately distinct from binary malignant
    sensitivity, which collapses all malignant classes into one positive class.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    metric_labels = [int(value) for value in (labels if labels is not None else range(int(num_classes)))]

    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=metric_labels,
            zero_division=0,
        )
    )
    recalls = recall_score(
        y_true,
        y_pred,
        average=None,
        labels=metric_labels,
        zero_division=0,
    )
    recall_map = {class_id: float(recalls[idx]) for idx, class_id in enumerate(metric_labels)}
    present_recalls = [
        recall_map[class_id]
        for class_id in metric_labels
        if int(np.sum(y_true == class_id)) > 0
    ]
    balanced_accuracy = float(np.mean(present_recalls)) if present_recalls else 0.0

    malignant_recalls = [recall_map.get(int(idx), 0.0) for idx in malignant_indices]
    malignant_class_recall = float(np.mean(malignant_recalls)) if malignant_recalls else 0.0
    sensitivity_weighted_score = float(
        0.50 * malignant_class_recall
        + 0.30 * macro_f1
        + 0.20 * balanced_accuracy
    )
    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "malignant_class_recall": malignant_class_recall,
        CANONICAL_SCORE_NAME: sensitivity_weighted_score,
    }


def compute_binary_malignant_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    malignant_indices: tuple[int, ...],
) -> dict:
    """Collapse multiclass predictions to malignant vs benign metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    true_malignant = np.isin(y_true, list(malignant_indices))
    pred_malignant = np.isin(y_pred, list(malignant_indices))

    tp = int(np.sum(true_malignant & pred_malignant))
    fn = int(np.sum(true_malignant & ~pred_malignant))
    fp = int(np.sum(~true_malignant & pred_malignant))
    tn = int(np.sum(~true_malignant & ~pred_malignant))
    return {
        "tp_malignant": tp,
        "fn_malignant": fn,
        "fp_malignant": fp,
        "tn_benign": tn,
        "malignant_sensitivity": float(tp / max(1, tp + fn)),
        "benign_specificity": float(tn / max(1, tn + fp)),
        "malignant_precision": float(tp / max(1, tp + fp)),
        "benign_npv": float(tn / max(1, tn + fn)),
    }


def tune_inference_scales(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    malignant_indices: tuple[int, ...],
    objective: str = CANONICAL_SCORE_NAME,
    rounds: int = 4,
    candidate_values: tuple[float, ...] | None = None,
    min_improvement: float = 0.001,
) -> dict:
    """Greedily tune per-class probability scales on validation predictions."""
    if candidate_values is None:
        candidate_values = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.35, 1.50, 1.75, 2.00)
    objective = normalize_score_name(objective)
    valid_objectives = {
        "macro_f1",
        "balanced_accuracy",
        "malignant_class_recall",
        "malignant_recall",
        CANONICAL_SCORE_NAME,
    }
    if objective not in valid_objectives:
        raise ValueError(f"Unsupported objective '{objective}'. Expected one of {sorted(valid_objectives)}.")

    score_key = "malignant_class_recall" if objective == "malignant_recall" else objective
    scales = np.ones(int(num_classes), dtype=np.float32)

    def _metrics(current_scales: np.ndarray) -> dict:
        scaled = apply_inference_scales(y_prob, current_scales)
        pred = np.argmax(scaled, axis=1)
        return compute_classification_scores(
            y_true=y_true,
            y_pred=pred,
            malignant_indices=malignant_indices,
            num_classes=num_classes,
        )

    base_metrics = _metrics(scales)
    base_score = float(base_metrics[score_key])
    best_score = base_score
    best_metrics = base_metrics
    for _ in range(int(rounds)):
        improved = False
        for class_idx in range(int(num_classes)):
            class_best = best_score
            class_best_value = float(scales[class_idx])
            class_best_metrics = best_metrics
            for value in candidate_values:
                trial = scales.copy()
                trial[class_idx] = float(value)
                trial_metrics = _metrics(trial)
                score = float(trial_metrics[score_key])
                if score > class_best:
                    class_best = score
                    class_best_value = float(value)
                    class_best_metrics = trial_metrics
            if class_best > best_score:
                scales[class_idx] = class_best_value
                best_score = class_best
                best_metrics = class_best_metrics
                improved = True
        if not improved:
            break

    enabled = bool(best_score >= base_score + float(min_improvement))
    final_scales = scales if enabled else np.ones(int(num_classes), dtype=np.float32)
    return {
        "objective": objective,
        "base_metrics": base_metrics,
        "tuned_metrics": best_metrics if enabled else base_metrics,
        "objective_val_base": base_score,
        "objective_val_tuned": best_score,
        "enabled": enabled,
        "scales": [float(value) for value in final_scales.tolist()],
    }


def apply_inference_scales(y_prob: np.ndarray, scales: np.ndarray | None) -> np.ndarray:
    probabilities = np.asarray(y_prob, dtype=np.float64)
    if scales is None:
        return probabilities.astype(np.float32)
    scale_values = np.asarray(scales, dtype=np.float64)
    if probabilities.ndim != 2 or scale_values.shape != (probabilities.shape[1],):
        raise ValueError("scales must contain exactly one value per probability column")
    if np.any(scale_values <= 0):
        raise ValueError("all inference scales must be positive")
    scaled = probabilities * scale_values[None, :]
    scaled /= np.clip(scaled.sum(axis=1, keepdims=True), 1e-12, None)
    return scaled.astype(np.float32)


def apply_temperature(y_prob: np.ndarray, temperature: float) -> np.ndarray:
    temperature = max(float(temperature), 1e-6)
    clipped = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-9, 1.0)
    scaled = clipped ** (1.0 / temperature)
    scaled /= np.clip(scaled.sum(axis=1, keepdims=True), 1e-12, None)
    return scaled.astype(np.float32)


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    n_bins: int = 15,
) -> dict:
    probabilities = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-9, 1.0)
    probabilities /= np.clip(probabilities.sum(axis=1, keepdims=True), 1e-12, None)
    labels = np.asarray(y_true, dtype=int)
    one_hot = np.eye(int(num_classes), dtype=np.float64)[labels]

    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    correctness = (predictions == labels).astype(np.float64)
    nll = float(-np.mean(np.log(probabilities[np.arange(len(labels)), labels])))
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))

    ece = 0.0
    mce = 0.0
    bin_payload = []
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    for idx in range(int(n_bins)):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        mask = (
            (confidences >= lo) & (confidences <= hi)
            if idx == int(n_bins) - 1
            else (confidences >= lo) & (confidences < hi)
        )
        count = int(mask.sum())
        if count == 0:
            continue
        bin_acc = float(correctness[mask].mean())
        bin_conf = float(confidences[mask].mean())
        gap = abs(bin_acc - bin_conf)
        ece += (count / max(1, len(labels))) * gap
        mce = max(mce, gap)
        bin_payload.append(
            {
                "bin_start": lo,
                "bin_end": hi,
                "count": count,
                "accuracy": bin_acc,
                "confidence": bin_conf,
                "gap": float(gap),
            }
        )

    return {
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "mce": float(mce),
        "mean_confidence": float(confidences.mean()),
        "bins": bin_payload,
    }


def tune_temperature(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    candidate_values: tuple[float, ...],
    n_bins: int = 15,
) -> dict:
    base_metrics = compute_calibration_metrics(y_true, y_prob, num_classes, n_bins)
    best_temperature = 1.0
    best_metrics = base_metrics
    best_nll = float(base_metrics["nll"])
    for value in candidate_values:
        calibrated = apply_temperature(y_prob, float(value))
        metrics = compute_calibration_metrics(y_true, calibrated, num_classes, n_bins)
        if float(metrics["nll"]) < best_nll:
            best_nll = float(metrics["nll"])
            best_temperature = float(value)
            best_metrics = metrics
    return {
        "temperature": best_temperature,
        "enabled": bool(abs(best_temperature - 1.0) > 1e-6),
        "objective": "nll",
        "base_metrics": base_metrics,
        "calibrated_metrics": best_metrics,
        "candidate_values": [float(value) for value in candidate_values],
    }
