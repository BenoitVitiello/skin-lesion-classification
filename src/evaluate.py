import argparse
import json
import os
import tempfile
import warnings
from pathlib import Path

# Force writable caches before importing pyplot/seaborn.
_CACHE_ROOT = Path(tempfile.gettempdir()) / "ham10000_eval_cache"
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from src import config
from src import inference as inference_utils
from src import model as _model_registry  # noqa: F401 - registers custom Keras layers for load_model().
from src.loader import load_ham10000_metadata, load_split_manifest
from src.metrics import (
    apply_inference_scales,
    apply_temperature,
    compute_binary_malignant_scores,
    compute_calibration_metrics,
    compute_classification_scores,
    compute_macro_auc_ovr,
)
from src.preprocessing import encode_tabular_features, make_dataset
from src.provenance import protocol_matches, sha256_file
from src.utils import ensure_dir, save_json, set_global_seed


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--tta-rounds", type=int, default=config.TTA_ROUNDS)
    parser.add_argument("--tta-scheme", choices=inference_utils.TTA_SCHEMES, help="Defaults to the saved scheme.")
    parser.add_argument("--ensemble-top-k", type=int, default=config.TOP_K_CHECKPOINTS)
    parser.add_argument("--disable-inference-scaling", action="store_true")
    parser.add_argument("--disable-temperature-calibration", action="store_true")
    parser.add_argument("--allow-legacy-postprocessing", action="store_true", help="Only for runs with schema <= 6.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained classifier on its saved test split.")
    parser.add_argument("--run-name", help="Defaults to the most recent run.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--resize-mode", choices=["pad", "stretch"])
    parser.add_argument("--cache-dataset", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tabular", action=argparse.BooleanOptionalAction, default=config.USE_TABULAR_FEATURES)
    parser.add_argument("--strict-run-config", action=argparse.BooleanOptionalAction, default=True)
    add_inference_args(parser)
    return parser.parse_args(argv)


def load_run(results_dir, run_name, strict=True):
    paths = config.resolve_results_paths(results_dir, run_name)
    run = json.loads(paths["run_config"].read_text(encoding="utf-8"))
    paths = config.resolve_results_paths(results_dir, run_name, run["model_type"])
    if strict:
        schema = int(run.get("schema_version", 0))
        if schema < 4 or run.get("run_name", "") != (run_name or ""):
            raise RuntimeError("Expected a matching run name and schema version >= 4.")
        if schema >= 7 and run.get("class_to_index") != config.CLASS_TO_INDEX:
            raise RuntimeError("Saved class mapping differs from the current class mapping.")
        if schema >= 7 and not run.get("finalized"):
            raise RuntimeError("Run scripts/finalize_run.py before evaluation.")
    ensure_dir(paths["plots_dir"])
    return paths, run


def _age_bin(age_value) -> str:
    if pd.isna(age_value):
        return "unknown"
    age = float(age_value)
    if age < 30:
        return "<30"
    if age < 45:
        return "30-44"
    if age < 60:
        return "45-59"
    if age < 75:
        return "60-74"
    return "75+"


def _metric_subset(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) == 0:
        return {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scores = compute_classification_scores(
            y_true=y_true,
            y_pred=y_pred,
            malignant_indices=config.MALIGNANT_INDICES,
            num_classes=config.NUM_CLASSES,
        )
    return {"n": len(y_true), "accuracy": float(accuracy_score(y_true, y_pred)), **scores}


def build_predictions_frame(frame: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    out_cols = [
        col
        for col in ["image_id", "lesion_id", "patient_id", "dx", "age", "sex", "localization", "dx_type", "image_path"]
        if col in frame.columns
    ]
    out = frame[out_cols].copy()
    out["true_label"] = y_true.astype(int)
    out["true_class"] = [config.INDEX_TO_CLASS[int(v)] for v in y_true]
    out["pred_label"] = y_pred.astype(int)
    out["pred_class"] = [config.INDEX_TO_CLASS[int(v)] for v in y_pred]
    out["confidence"] = np.max(y_prob, axis=1)
    out["correct"] = y_true == y_pred
    true_prob = y_prob[np.arange(len(y_true)), y_true]
    out["true_class_probability"] = true_prob
    for class_idx in range(config.NUM_CLASSES):
        out[f"prob_{config.INDEX_TO_CLASS[class_idx]}"] = y_prob[:, class_idx]
    return out


def build_error_analysis(predictions: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    true_malignant = np.isin(y_true, list(config.MALIGNANT_INDICES))
    pred_malignant = np.isin(y_pred, list(config.MALIGNANT_INDICES))
    binary = compute_binary_malignant_scores(y_true, y_pred, config.MALIGNANT_INDICES)

    subgroup_metrics = {}
    enriched = predictions.copy()
    if "age" in enriched.columns:
        enriched["age_bin"] = enriched["age"].map(_age_bin)

    for col in ["sex", "localization", "dx_type", "age_bin"]:
        if col not in enriched.columns:
            continue
        subgroup_metrics[col] = {}
        for value, group in enriched.groupby(col, dropna=False):
            idx = group.index.to_numpy()
            subgroup_metrics[col][str(value)] = _metric_subset(y_true[idx], y_pred[idx])

    wrong = predictions[~predictions["correct"]].copy()
    high_conf_wrong = wrong.sort_values("confidence", ascending=False).head(25)
    malignant_fn = predictions[true_malignant & ~pred_malignant].copy()
    malignant_fp = predictions[~true_malignant & pred_malignant].copy()
    per_pair = (
        wrong.groupby(["true_class", "pred_class"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
    )

    return {
        "binary_malignant_analysis": binary,
        "n_errors": int(len(wrong)),
        "n_high_confidence_errors_conf_ge_0_80": int((wrong["confidence"] >= 0.80).sum()),
        "n_malignant_false_negatives": int(len(malignant_fn)),
        "n_malignant_false_positives": int(len(malignant_fp)),
        "most_common_error_pairs": per_pair.to_dict(orient="records"),
        "high_confidence_errors_top25": high_conf_wrong.to_dict(orient="records"),
        "malignant_false_negatives_top25": malignant_fn.sort_values("confidence", ascending=False).head(25).to_dict(orient="records"),
        "subgroup_metrics": subgroup_metrics,
    }


def evaluate_frame(args, frame, paths, run, *, external=False):
    """Use the same checkpoints, calibration and metrics for both test sources."""
    strict = external or args.strict_run_config
    split_hash = sha256_file(paths["split_manifest"])
    if strict and int(run["schema_version"]) >= 7:
        if split_hash != run["provenance"].get("split_manifest_sha256"):
            raise RuntimeError("Split manifest fingerprint mismatch.")

    model_path = paths["best_model_path"]
    model = tf.keras.models.load_model(model_path, compile=False)
    image_size = int(model.inputs[0].shape[1])
    resize_mode = run.get("resize_mode", config.RESIZE_MODE)
    if not external and args.resize_mode:
        if strict and args.resize_mode != resize_mode:
            raise RuntimeError("Resize mode differs from the training configuration.")
        resize_mode = args.resize_mode

    use_tabular = len(model.inputs) > 1
    tabular = None
    if use_tabular:
        if not external and not args.tabular:
            raise RuntimeError("This model requires metadata.")
        encoder = json.loads(paths["tabular_preprocessor"].read_text(encoding="utf-8"))
        tabular = encode_tabular_features(frame, encoder)

    cache = not external and args.cache_dataset
    dataset = make_dataset(
        frame=frame, image_size=image_size, batch_size=args.batch_size, seed=args.seed,
        shuffle=False, tabular_features=tabular, resize_mode=resize_mode, cache=cache,
    )
    ensemble_models, model_records = inference_utils.select_unique_model_paths(
        best_model_path=model_path, manifest_path=paths["top_k_manifest"],
        top_k=args.ensemble_top_k, strict=strict,
    )
    protocol_path = paths["inference_protocol"]
    saved_protocol = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else None
    tta_scheme = inference_utils.resolve_tta_scheme(saved_protocol, args.tta_scheme)
    protocol = inference_utils.make_inference_protocol(
        model_records=model_records,
        tta_rounds=int(args.tta_rounds),
        image_size=image_size,
        resize_mode=resize_mode,
        use_tabular=use_tabular,
        class_to_index=config.CLASS_TO_INDEX,
        tabular_preprocessor_sha256=(
            sha256_file(paths["tabular_preprocessor"]) if use_tabular else None
        ),
        tta_scheme=tta_scheme,
    )
    if saved_protocol is not None:
        if not protocol_matches(saved_protocol, protocol):
            message = (
                "Requested inference protocol does not match the finalized run: "
                f"saved={saved_protocol.get('fingerprint', 'missing')} "
                f"requested={protocol.get('fingerprint', 'missing')}"
            )
            if strict:
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning)

    scales, temperature, postprocessing_status = inference_utils.load_bound_postprocessing(
        paths,
        protocol,
        run,
        num_classes=config.NUM_CLASSES,
        strict=strict,
        allow_legacy=bool(args.allow_legacy_postprocessing),
        split_manifest_sha256=split_hash,
    )
    y_prob_raw = inference_utils.predict_ensemble(
        ensemble_models,
        dataset,
        tta_rounds=int(args.tta_rounds),
        preloaded_model=model,
        tta_scheme=tta_scheme,
    )
    scales, temperature = inference_utils.select_calibration_steps(
        scales, temperature,
        disable_scaling=args.disable_inference_scaling,
        disable_temperature=args.disable_temperature_calibration,
    )
    y_prob = apply_inference_scales(y_prob_raw, scales)
    y_prob_calibrated = apply_temperature(y_prob, temperature) if temperature is not None else y_prob
    y_true = frame["label"].to_numpy(dtype=np.int32)
    y_pred_raw = np.argmax(y_prob_raw, axis=1)
    y_pred = np.argmax(y_prob, axis=1)

    def scores(labels, probabilities):
        loss = tf.keras.losses.CategoricalCrossentropy()(tf.one_hot(y_true, depth=config.NUM_CLASSES), probabilities)
        return {
            "test_loss": float(loss),
            "accuracy": float(accuracy_score(y_true, labels)),
            **compute_classification_scores(y_true, labels, config.MALIGNANT_INDICES, num_classes=config.NUM_CLASSES),
            "macro_auc_ovr": compute_macro_auc_ovr(y_true, probabilities, config.NUM_CLASSES),
        }

    def calibration(probabilities):
        return compute_calibration_metrics(y_true, probabilities, config.NUM_CLASSES, config.CALIBRATION_BINS)

    indices = list(range(config.NUM_CLASSES))
    names = [config.INDEX_TO_CLASS[i] for i in indices]
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=indices, zero_division=0)
    report = classification_report(y_true, y_pred, labels=indices, target_names=names, digits=4, zero_division=0)
    conf = confusion_matrix(y_true, y_pred, labels=indices)
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (External)" if external else "Confusion Matrix (Test)")
    plt.tight_layout()
    plt.savefig(paths["confusion_matrix"], dpi=150)
    plt.close()

    predictions = build_predictions_frame(frame, y_true, y_prob_calibrated, y_pred)
    predictions.to_csv(paths["predictions"], index=False)
    save_json(build_error_analysis(predictions, y_true, y_pred), paths["error_analysis"])
    print(report)
    metrics = {
        "run_name": args.run_name or "",
        "resize_mode": resize_mode,
        **scores(y_pred, y_prob_calibrated),
        "tta_rounds": args.tta_rounds,
        "ensemble_models": len(ensemble_models),
        "inference_protocol": protocol,
        "tabular_branch": "enabled" if use_tabular else "disabled",
        "inference_scaling": "enabled" if scales is not None else "disabled",
        "temperature": temperature,
        "postprocessing_status": postprocessing_status,
        "per_class_precision": dict(zip(names, precision.tolist())),
        "per_class_recall": dict(zip(names, recall.tolist())),
        "per_class_f1": dict(zip(names, f1.tolist())),
        "per_class_support": dict(zip(names, support.tolist())),
        "classification_report": report,
        "confusion_matrix": conf.tolist(),
    }
    if external:
        metrics["calibration"] = calibration(y_prob_calibrated)
        return metrics

    return {
        **metrics,
        "run_dir": str(paths["run_dir"]),
        "cache_dataset": cache,
        "temperature_calibration": "enabled" if temperature is not None else "disabled",
        "calibration": {
            "raw_without_inference_scaling": calibration(y_prob_raw),
            "after_inference_scaling": calibration(y_prob),
            "after_temperature": calibration(y_prob_calibrated),
        },
        "raw_without_inference_scaling": scores(y_pred_raw, y_prob_raw),
        "recall_per_class": metrics["per_class_recall"],
    }


def evaluate(args: argparse.Namespace) -> dict:
    set_global_seed(args.seed)
    if not args.run_name:
        latest = args.results_dir / "latest_run.txt"
        if latest.exists():
            args.run_name = Path(latest.read_text(encoding="utf-8").strip()).name

    paths, run = load_run(args.results_dir, args.run_name, args.strict_run_config)
    if args.model_path:
        paths["best_model_path"] = args.model_path
    if args.split_manifest:
        paths["split_manifest"] = args.split_manifest
    _, _, test = load_split_manifest(paths["split_manifest"])
    if args.strict_run_config and len(test) != int(run.get("test_size", -1)):
        raise RuntimeError("Test split size differs from the training configuration.")
    if run.get("use_tabular") and not {"age", "sex", "localization"}.issubset(test.columns):
        metadata = load_ham10000_metadata(args.data_dir)
        missing = [key for key in ("age", "sex", "localization") if key not in test]
        test = test.merge(metadata[["image_id", *missing]], on="image_id", how="left", validate="one_to_one")
    metrics = evaluate_frame(args, test, paths, run)
    save_json(metrics, paths["test_metrics"])
    print(f"Test metrics saved to {paths['test_metrics']}")
    return metrics


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
