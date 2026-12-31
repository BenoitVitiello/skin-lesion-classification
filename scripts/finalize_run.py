#!/usr/bin/env python3
"""Fit post-processing on validation predictions from the final inference path."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src import model as _model_registry  # noqa: F401 - registers custom Keras layers for load_model().
from src.inference import (
    CURRENT_TTA_SCHEME,
    TTA_SCHEMES,
    make_inference_protocol,
    predict_ensemble,
    resolve_tta_scheme,
    select_unique_model_paths,
    tta_view_names,
)
from src.loader import load_split_manifest
from src.metrics import (
    CANONICAL_SCORE_NAME,
    apply_inference_scales,
    apply_temperature,
    compute_calibration_metrics,
    compute_classification_scores,
    compute_macro_auc_ovr,
    tune_inference_scales,
    tune_temperature,
)
from src.preprocessing import encode_tabular_features, make_dataset
from src.provenance import sha256_file
from src.utils import ensure_dir, save_json, set_global_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finalize a trained run using validation-only post-processing."
    )
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--tta-rounds", type=int, default=config.TTA_ROUNDS)
    parser.add_argument(
        "--tta-scheme", choices=TTA_SCHEMES, default=None,
        help="Reuse a saved TTA scheme, otherwise use dihedral_v2. An explicit change refits validation calibration.",
    )
    parser.add_argument("--ensemble-top-k", type=int, default=config.TOP_K_CHECKPOINTS)
    parser.add_argument(
        "--scale-objective",
        choices=[
            "sensitivity_weighted_score",
            "macro_f1",
            "balanced_accuracy",
            "malignant_class_recall",
        ],
        default=config.SCALE_OBJECTIVE,
    )
    return parser.parse_args(argv)


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required run artifact not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON artifact '{path}': {exc}") from exc


def _ensure_tabular_columns(frame, data_dir: Path):
    required = {"age", "sex", "localization"}
    if required.issubset(frame.columns):
        return frame
    from src.loader import load_ham10000_metadata

    metadata = load_ham10000_metadata(data_dir)
    columns = metadata[["image_id", "age", "sex", "localization"]].drop_duplicates("image_id")
    return frame.merge(columns, on="image_id", how="left")


def finalize(args: argparse.Namespace) -> dict:
    set_global_seed(args.seed)
    base_paths = config.resolve_results_paths(args.results_dir, run_name=args.run_name)
    run_config = _load_json(base_paths["run_config"])
    existing_class_mapping = run_config.get("class_to_index")
    if existing_class_mapping is not None and existing_class_mapping != config.CLASS_TO_INDEX:
        raise RuntimeError(
            "Run class_to_index does not match the current class mapping; refusing to finalize."
        )
    model_type = config.normalize_model_family(str(run_config.get("model_type", "")))
    paths = config.resolve_results_paths(args.results_dir, args.run_name, model_type)
    saved_protocol = (
        _load_json(paths["inference_protocol"])
        if paths["inference_protocol"].exists() else None
    )
    tta_scheme = resolve_tta_scheme(
        saved_protocol, getattr(args, "tta_scheme", None), default=CURRENT_TTA_SCHEME
    )
    tta_view_names(args.tta_rounds, tta_scheme=tta_scheme)

    if not paths["split_manifest"].exists():
        raise FileNotFoundError(f"Split manifest not found: {paths['split_manifest']}")
    # Check training evidence before reading any validation examples or replacing
    # artifacts. Older runs can lack provenance until their first finalization.
    provenance = run_config.setdefault("provenance", {})
    split_manifest_sha256 = sha256_file(paths["split_manifest"])
    if "split_manifest_sha256" in provenance or int(run_config.get("schema_version", 0)) >= 7:
        if provenance.get("split_manifest_sha256") != split_manifest_sha256:
            raise RuntimeError("Training split manifest SHA-256 mismatch or missing hash. Refusing to finalize.")
    model_paths, model_records = select_unique_model_paths(
        best_model_path=paths["best_model_path"],
        manifest_path=paths["top_k_manifest"],
        top_k=int(args.ensemble_top_k),
        strict=True,
    )
    if "best_model_sha256" in provenance and provenance["best_model_sha256"] != model_records[0]["sha256"]:
        raise RuntimeError("Training best model SHA-256 mismatch. Refusing to finalize.")

    _, val_df, _ = load_split_manifest(paths["split_manifest"])
    model = tf.keras.models.load_model(model_paths[0], compile=False)
    image_size = int(model.inputs[0].shape[1])
    resize_mode = str(run_config.get("resize_mode", config.RESIZE_MODE))
    use_tabular = len(model.inputs) > 1
    val_tabular = None
    tabular_preprocessor_sha256 = None
    if use_tabular:
        preprocessor = _load_json(paths["tabular_preprocessor"])
        tabular_preprocessor_sha256 = sha256_file(paths["tabular_preprocessor"])
        val_df = _ensure_tabular_columns(val_df, args.data_dir)
        val_tabular = encode_tabular_features(val_df, preprocessor)

    dataset = make_dataset(
        frame=val_df,
        image_size=image_size,
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        shuffle=False,
        tabular_features=val_tabular,
        resize_mode=resize_mode,
        cache=False,
    )
    y_true = val_df["label"].to_numpy(dtype=np.int32)
    y_prob_raw = predict_ensemble(
        model_paths,
        dataset,
        tta_rounds=int(args.tta_rounds),
        preloaded_model=model,
        tta_scheme=tta_scheme,
    )

    protocol = make_inference_protocol(
        model_records=model_records,
        tta_rounds=int(args.tta_rounds),
        image_size=image_size,
        resize_mode=resize_mode,
        use_tabular=use_tabular,
        class_to_index=config.CLASS_TO_INDEX,
        tabular_preprocessor_sha256=tabular_preprocessor_sha256,
        tta_scheme=tta_scheme,
    )
    scale_info = tune_inference_scales(
        y_true=y_true,
        y_prob=y_prob_raw,
        num_classes=config.NUM_CLASSES,
        malignant_indices=config.MALIGNANT_INDICES,
        objective=args.scale_objective,
        rounds=int(config.INFERENCE_SCALE_ROUNDS),
    )
    scales = np.asarray(scale_info["scales"], dtype=np.float32) if scale_info["enabled"] else None
    y_prob_scaled = apply_inference_scales(y_prob_raw, scales)
    temperature_info = tune_temperature(
        y_true=y_true,
        y_prob=y_prob_scaled,
        num_classes=config.NUM_CLASSES,
        candidate_values=config.TEMPERATURE_SCALE_VALUES,
        n_bins=config.CALIBRATION_BINS,
    )
    temperature = float(temperature_info["temperature"]) if temperature_info["enabled"] else 1.0
    y_prob_final = apply_temperature(y_prob_scaled, temperature)
    y_pred = np.argmax(y_prob_final, axis=1)
    scores = compute_classification_scores(
        y_true,
        y_pred,
        config.MALIGNANT_INDICES,
        num_classes=config.NUM_CLASSES,
    )

    postprocessing = {
        "schema_version": 1,
        "calibrated_on": "validation",
        "protocol_fingerprint": protocol["fingerprint"],
        "validation_split_manifest_sha256": split_manifest_sha256,
        "inference_scales": scale_info,
        "temperature_calibration": temperature_info,
    }
    ensure_dir(paths["run_dir"])
    save_json(protocol, paths["inference_protocol"])
    save_json(postprocessing, paths["postprocessing"])

    # Compatibility artifacts retain protocol binding so new readers can
    # distinguish them from unmatched historical calibration files.
    scale_compat = {**scale_info, "protocol_fingerprint": protocol["fingerprint"]}
    temperature_compat = {
        **temperature_info,
        "protocol_fingerprint": protocol["fingerprint"],
        "calibrated_on": "validation",
    }
    save_json(scale_compat, paths["inference_scales"])
    save_json(temperature_compat, paths["temperature_calibration"])

    validation_metrics = {
        "prediction_protocol": protocol,
        "macro_f1": float(scores["macro_f1"]),
        "balanced_accuracy": float(scores["balanced_accuracy"]),
        "malignant_class_recall": float(scores["malignant_class_recall"]),
        CANONICAL_SCORE_NAME: float(scores[CANONICAL_SCORE_NAME]),
        "macro_auc_ovr": compute_macro_auc_ovr(y_true, y_prob_final, config.NUM_CLASSES),
        "calibration": compute_calibration_metrics(
            y_true, y_prob_final, config.NUM_CLASSES, config.CALIBRATION_BINS
        ),
        "postprocessing": postprocessing,
    }
    save_json(validation_metrics, paths["val_metrics"])

    run_config["schema_version"] = max(7, int(run_config.get("schema_version", 0)))
    run_config["class_to_index"] = config.CLASS_TO_INDEX
    run_config["finalized"] = True
    run_config["inference_scaling_enabled"] = bool(scale_info["enabled"])
    run_config["temperature_calibration_enabled"] = bool(temperature_info["enabled"])
    run_config["temperature"] = temperature
    run_config["final_inference"] = {
        "ensemble_models": len(model_paths),
        "tta_rounds": int(args.tta_rounds),
        "tta_scheme": tta_scheme,
        "protocol_fingerprint": protocol["fingerprint"],
    }
    provenance.setdefault("split_manifest_sha256", split_manifest_sha256)
    provenance["final_model_files"] = model_records
    provenance["inference_protocol_sha256"] = sha256_file(paths["inference_protocol"])
    provenance["postprocessing_sha256"] = sha256_file(paths["postprocessing"])
    save_json(run_config, paths["run_config"])

    print(
        "Run finalized on validation | "
        f"unique_models={len(model_paths)} tta_rounds={int(args.tta_rounds)} tta_scheme={tta_scheme} "
        f"protocol={protocol['fingerprint'][:12]} "
        f"{CANONICAL_SCORE_NAME}={scores[CANONICAL_SCORE_NAME]:.4f}"
    )
    return {
        "run_name": args.run_name,
        "inference_protocol": protocol,
        "postprocessing": postprocessing,
        "validation_metrics": validation_metrics,
    }


def main() -> None:
    finalize(parse_args())


if __name__ == "__main__":
    main()
