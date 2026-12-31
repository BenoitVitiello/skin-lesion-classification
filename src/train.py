"""Train a compact CNN or fine-tune an ImageNet backbone on HAM10000."""

import argparse
import math
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src import config
from src.callbacks import TopKCheckpoint, ValidationMetrics
from src.initialization import prepare_source_run
from src.loader import (
    compute_split_integrity_report,
    load_ham10000_metadata,
    resolve_split_group,
    save_split_manifest,
    split_by_group,
)
from src.metrics import compute_classification_scores, compute_macro_auc_ovr, normalize_score_name
from src.model import build_custom_cnn, build_transfer_model, set_transfer_backbone_trainable
from src.preprocessing import (
    apply_mixup,
    build_augmentation_layer,
    build_tabular_preprocessor,
    compute_class_sampling_probs,
    compute_class_weights,
    compute_focal_alpha,
    encode_tabular_features,
    make_balanced_train_dataset,
    make_dataset,
)
from src.provenance import environment_provenance, sha256_file
from src.utils import ensure_dir, print_class_distribution, save_json, set_global_seed


def metric_name(value: str) -> str:
    return normalize_score_name(value).replace("malignant_recall", "malignant_class_recall")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", help="New directory under results/ (default: timestamp).")
    parser.add_argument("--model-family", choices=["custom_cnn", "transfer"], default=config.MODEL_FAMILY)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--fast-dev-run", action="store_true", help="Check the pipeline on a small training subset.")

    data = parser.add_argument_group("Data")
    data.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    data.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    data.add_argument("--split-group", choices=["auto", "lesion", "patient"], default="auto")
    data.add_argument("--split-seed", type=int, default=config.RANDOM_SEED)
    data.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    data.add_argument("--resize-mode", choices=["pad", "stretch"], default=config.RESIZE_MODE)
    data.add_argument("--limit-train-samples", type=int)
    data.add_argument("--limit-val-samples", type=int)
    data.add_argument("--cache-datasets", action=argparse.BooleanOptionalAction, default=config.CACHE_DATASETS)
    data.add_argument("--augmentation", action=argparse.BooleanOptionalAction, default=True)
    data.add_argument("--tabular", action=argparse.BooleanOptionalAction, default=config.USE_TABULAR_FEATURES)
    data.add_argument("--balanced-sampling", action=argparse.BooleanOptionalAction, default=config.USE_BALANCED_SAMPLING)

    model = parser.add_argument_group("Initialization and fine-tuning")
    source = model.add_mutually_exclusive_group()
    source.add_argument("--initial-run-dir", type=Path, help="Reuse a CNN's weights, metadata encoder and split.")
    source.add_argument("--split-manifest", type=Path, help="Use the same train, validation and test images.")
    model.add_argument("--model-size", choices=["compact", "base", "large"], default=config.MODEL_SIZE)
    model.add_argument("--backbone", choices=["efficientnetb0", "resnet50", "mobilenetv3small"], default=config.BACKBONE)
    model.add_argument("--backbone-weights", default=config.BACKBONE_WEIGHTS)
    model.add_argument("--freeze-epochs", type=int, default=config.FREEZE_EPOCHS)
    model.add_argument("--finetune-learning-rate", type=float, default=config.FINETUNE_LEARNING_RATE)
    model.add_argument("--unfreeze-last-n", type=int, default=config.UNFREEZE_LAST_N)

    selection = parser.add_argument_group("Validation and checkpoints")
    objectives = ["sensitivity_weighted_score", "macro_f1", "balanced_accuracy", "malignant_class_recall"]
    monitors = objectives + ["macro_auc_ovr"] + [f"tuned_{name}" for name in objectives]
    selection.add_argument("--monitor-metric", type=metric_name, choices=monitors, default=config.MONITOR_METRIC)
    selection.add_argument("--scale-objective", type=metric_name, choices=objectives, default=config.SCALE_OBJECTIVE)
    selection.add_argument("--epoch-scale-tuning", action=argparse.BooleanOptionalAction, default=config.EPOCH_SCALE_TUNING)
    selection.add_argument("--ema", action=argparse.BooleanOptionalAction, default=config.USE_EMA)
    selection.add_argument("--early-stopping-patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    selection.add_argument("--top-k-checkpoints", type=int, default=config.TOP_K_CHECKPOINTS)

    # Record the fixed recipe alongside the CLI arguments in each run.
    parser.set_defaults(
        optimizer=config.OPTIMIZER, lr_schedule=config.LR_SCHEDULE, lr_warmup_fraction=config.LR_WARMUP_FRACTION,
        weight_decay=config.WEIGHT_DECAY, gradient_clipnorm=config.GRADIENT_CLIPNORM, loss=config.LOSS,
        augmentation_strength=config.AUGMENTATION_STRENGTH, sampling_power=config.CLASS_SAMPLING_POWER,
        mixup_alpha=config.MIXUP_ALPHA, use_class_weights=config.USE_CLASS_WEIGHTS,
        max_dropped_fraction=config.MAX_DROPPED_FRACTION, scale_rounds=config.INFERENCE_SCALE_ROUNDS,
        freeze_batch_norm=config.FREEZE_BATCH_NORM,
    )
    args = parser.parse_args(argv)
    if args.model_family == "custom_cnn":
        args.freeze_epochs = args.unfreeze_last_n = 0
        args.finetune_learning_rate = args.learning_rate
    elif args.initial_run_dir:
        raise ValueError("--initial-run-dir is supported only for custom_cnn. Use --split-manifest for transfer.")
    if args.monitor_metric.startswith("tuned_"):
        args.scale_objective = args.monitor_metric.removeprefix("tuned_")
        args.epoch_scale_tuning = True
    if args.fast_dev_run:
        args.image_size = min(args.image_size, 96)
        args.batch_size = max(args.batch_size, 64)
        args.epochs = min(args.epochs, 2)
        args.freeze_epochs = min(args.freeze_epochs, 1)
        args.model_size = "compact"
        args.mixup_alpha = 0.0
        args.top_k_checkpoints = 1
        args.ema = args.cache_datasets = False
        args.scale_rounds = min(args.scale_rounds, 1)
        if args.limit_train_samples is None:
            args.limit_train_samples = 768
        if args.limit_val_samples is None:
            args.limit_val_samples = 256
    return args


def build_optimizer(args, base_lr, total_steps, warmup_fraction):
    learning_rate = base_lr
    if args.lr_schedule == "cosine":
        warmup = min(round(max(0.0, warmup_fraction) * total_steps), total_steps - 1)
        alpha = config.MIN_LR / base_lr if base_lr > 0 else 0.0
        learning_rate = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=base_lr * config.WARMUP_START_FACTOR if warmup else base_lr,
            decay_steps=total_steps - warmup,
            alpha=max(0.0, min(alpha, 1.0)),
            warmup_target=base_lr if warmup else None,
            warmup_steps=warmup,
        )
    options = dict(learning_rate=learning_rate, clipnorm=args.gradient_clipnorm, use_ema=args.ema)
    if args.optimizer == "adamw":
        return tf.keras.optimizers.AdamW(weight_decay=args.weight_decay, **options)
    return tf.keras.optimizers.Adam(**options)


def split_report(train, val, test):
    counts = {}
    for name, frame in (("train", train), ("val", val), ("test", test)):
        counts[name] = {
            "n_samples": len(frame),
            "n_lesions": int(frame["lesion_id"].nunique()),
            "class_counts": frame["dx"].value_counts().sort_index().to_dict(),
        }
        if "patient_id" in frame:
            counts[name]["n_patients"] = int(frame["patient_id"].dropna().astype(str).nunique())
        if "dx_type" in frame:
            counts[name]["dx_type_counts"] = frame["dx_type"].value_counts().sort_index().to_dict()
    return {
        "ratios": {"train": config.TRAIN_RATIO, "val": config.VAL_RATIO, "test": config.TEST_RATIO},
        "splits": counts,
        **compute_split_integrity_report(train, val, test),
    }


def _limit_frame_stratified(frame, max_samples: int | None, seed: int, name: str):
    if max_samples is None or int(max_samples) <= 0 or len(frame) <= int(max_samples):
        return frame.reset_index(drop=True)

    target = int(max_samples)
    parts = []
    for label, group in frame.groupby("label", sort=True):
        n_label = max(1, int(round(target * len(group) / len(frame))))
        n_label = min(n_label, len(group))
        parts.append(group.sample(n=n_label, random_state=seed + int(label)))

    limited = pd.concat(parts, ignore_index=True)
    if len(limited) > target:
        limited = limited.sample(n=target, random_state=seed)
    limited = limited.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"Limited {name} split for fast iteration: {len(frame)} -> {len(limited)} samples")
    return limited


def prepare_data(args, paths):
    metadata = load_ham10000_metadata(args.data_dir, max_dropped_fraction=args.max_dropped_fraction)
    source = prepare_source_run(args, metadata)
    if source:
        group = source["group_column"]
        train, val, test = source["frames"]
    else:
        group = resolve_split_group(metadata, args.split_group)
        train, val, test = split_by_group(metadata, seed=args.split_seed, group_col=group)

    save_split_manifest(train, val, test, paths["split_manifest"])
    report = split_report(train, val, test)
    report.update(
        split_group_requested=args.split_group, split_group_column=group, split_seed=args.split_seed,
        split_strategy="fixed_source_manifest" if source else "seeded_group_split",
    )
    if source:
        report["source_split_manifest_sha256"] = source["provenance"]["source_split_manifest_sha256"]
    save_json(report, paths["split_report"])
    if report["leakage_detected"]:
        raise RuntimeError("Split report detected overlapping images, lesions or patients.")

    train = _limit_frame_stratified(train, args.limit_train_samples, args.seed, "train")
    val = _limit_frame_stratified(val, args.limit_val_samples, args.seed + 1000, "val")
    for name, frame in (("train", train), ("val", val), ("test", test)):
        print_class_distribution(name, frame["label"].to_numpy(), config.INDEX_TO_CLASS)
    return train, val, source, report


def build_datasets(args, paths, train, val, source):
    train_meta = val_meta = None
    if args.tabular:
        encoder = source["tabular_preprocessor"] if source else None
        if encoder is None:
            encoder = build_tabular_preprocessor(train)
        train_meta = encode_tabular_features(train, encoder)
        val_meta = encode_tabular_features(val, encoder)
        save_json(encoder, paths["tabular_preprocessor"])

    options = dict(
        image_size=args.image_size, batch_size=args.batch_size, seed=args.seed,
        resize_mode=args.resize_mode, cache=args.cache_datasets,
    )
    val_ds = make_dataset(frame=val, shuffle=False, tabular_features=val_meta, **options)
    labels = train["label"].to_numpy()
    alpha = compute_focal_alpha(labels, config.NUM_CLASSES, config.FOCAL_ALPHA_POWER)
    probabilities = compute_class_sampling_probs(labels, config.NUM_CLASSES, args.sampling_power)
    if args.balanced_sampling:
        train_ds = make_balanced_train_dataset(
            frame=train, num_classes=config.NUM_CLASSES, sampling_probs=probabilities,
            tabular_features=train_meta, **options,
        )
    else:
        train_ds = make_dataset(frame=train, shuffle=True, tabular_features=train_meta, **options)
    if args.mixup_alpha > 0:
        train_ds = apply_mixup(train_ds, alpha=args.mixup_alpha, seed=args.seed)
    weights = None
    if args.use_class_weights and not args.balanced_sampling:
        weights = compute_class_weights(labels, max_weight=config.CLASS_WEIGHT_MAX)

    settings = {
        "tabular_dim": train_meta.shape[1] if train_meta is not None else 0,
        "sampling_probs": probabilities.tolist(),
        "focal_alpha": alpha.tolist(),
        "focal_gamma": config.FOCAL_GAMMA,
        "class_weights": weights,
    }
    return train_ds, val_ds, settings


def build_model(args, settings, steps, source):
    if args.loss == "focal":
        loss = tf.keras.losses.CategoricalFocalCrossentropy(
            alpha=settings["focal_alpha"], gamma=config.FOCAL_GAMMA, name="categorical_focal_crossentropy",
        )
    else:
        loss = tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=config.LABEL_SMOOTHING, name="categorical_crossentropy",
        )
    options = dict(
        image_size=args.image_size,
        num_classes=config.NUM_CLASSES,
        learning_rate=args.learning_rate,
        augmentation=build_augmentation_layer(strength=args.augmentation_strength) if args.augmentation else None,
        loss=loss,
        optimizer=build_optimizer(args, args.learning_rate, max(1, steps * args.epochs), args.lr_warmup_fraction),
        tabular_dim=settings["tabular_dim"],
    )
    if args.model_family == "transfer":
        frozen = args.freeze_epochs > 0
        return build_transfer_model(
            backbone=args.backbone, backbone_weights=args.backbone_weights,
            freeze_backbone=frozen, unfreeze_last_n=0 if frozen else args.unfreeze_last_n,
            freeze_batch_norm=args.freeze_batch_norm, **options,
        )

    model = build_custom_cnn(model_size=args.model_size, **options)
    if source and source["weights"] is not None:
        # Keep the new optimizer and its learning-rate schedule.
        model.set_weights(source["weights"])
        source["weights"] = None
    return model


def fit_model(model, args, paths, train_ds, val_ds, val_labels, steps, class_weights):
    monitor = f"val_{args.monitor_metric}"
    callbacks = [
        ValidationMetrics(val_ds, val_labels, args),
        TopKCheckpoint(paths, monitor, args.top_k_checkpoints),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor, mode="max", patience=args.early_stopping_patience, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(paths["run_dir"] / "epochs.csv"), append=True),
    ]
    if args.lr_schedule == "fixed":
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, mode="max", factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE, min_lr=config.MIN_LR, verbose=1,
        ))

    def fit(epochs, **kwargs):
        # EMA follows the optimizer. The checkpoint ranking spans both phases.
        phase_callbacks = callbacks
        if args.ema and hasattr(tf.keras.callbacks, "SwapEMAWeights"):
            phase_callbacks = [tf.keras.callbacks.SwapEMAWeights(swap_on_epoch=True), *callbacks]
        history = model.fit(
            train_ds, validation_data=val_ds, steps_per_epoch=steps, epochs=epochs,
            class_weight=class_weights, callbacks=phase_callbacks, verbose=1, **kwargs,
        )
        return {key: list(map(float, values)) for key, values in history.history.items()}

    if args.freeze_epochs <= 0 or args.freeze_epochs >= args.epochs:
        return fit(args.epochs)

    history = fit(args.freeze_epochs)
    set_transfer_backbone_trainable(
        model, unfreeze_last_n=args.unfreeze_last_n, freeze_batch_norm=args.freeze_batch_norm,
    )
    remaining_steps = steps * (args.epochs - args.freeze_epochs)
    model.compile(
        optimizer=build_optimizer(args, args.finetune_learning_rate, max(1, remaining_steps), 0.0),
        loss=model.loss, metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    for key, values in fit(args.epochs, initial_epoch=args.freeze_epochs).items():
        history.setdefault(key, []).extend(values)
    return history


def train(args: argparse.Namespace) -> dict:
    set_global_seed(args.seed)
    tf.keras.backend.clear_session()
    if not args.run_name:
        args.run_name = datetime.utcnow().strftime("run_%Y%m%d_%H%M%S")
    paths = config.resolve_results_paths(args.results_dir, args.run_name, args.model_family)
    run_dir = paths["run_dir"]
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory {run_dir} is not empty. Existing runs are never overwritten.")
    ensure_dir(paths["checkpoints_dir"])
    ensure_dir(paths["plots_dir"])

    train_df, val_df, source, report = prepare_data(args, paths)
    parameters = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    save_json(parameters, run_dir / "training_arguments.json")
    train_ds, val_ds, settings = build_datasets(args, paths, train_df, val_df, source)
    steps = math.ceil(len(train_df) / args.batch_size)
    model = build_model(args, settings, steps, source)
    val_labels = val_df["label"].to_numpy(dtype=np.int32)
    history = fit_model(model, args, paths, train_ds, val_ds, val_labels, steps, settings["class_weights"])
    save_json(history, paths["history"])

    best_path = paths["best_model_path"]
    if best_path.exists():
        model = tf.keras.models.load_model(best_path, compile=False)
    else:
        model.save(best_path)
    probabilities = model.predict(val_ds, verbose=0)
    validation = compute_classification_scores(
        val_labels, probabilities.argmax(axis=1), config.MALIGNANT_INDICES, num_classes=config.NUM_CLASSES,
    )
    validation.update(
        macro_auc_ovr=compute_macro_auc_ovr(val_labels, probabilities, config.NUM_CLASSES),
        prediction_protocol="single_best_model_without_tta", postprocessing="not_finalized",
    )
    save_json(validation, paths["val_metrics"])

    initialization = source["provenance"] if source else {"strategy": "fresh"}
    splits = report["splits"]
    # Preserve the run schema used by evaluation and the archived experiments.
    excluded = {"results_dir", "initial_run_dir", "split_manifest", "model_family", "ema", "tabular", "split_group"}
    run_config = {
        **{key: value for key, value in parameters.items() if key not in excluded},
        **settings,
        "schema_version": 7,
        "class_to_index": config.CLASS_TO_INDEX,
        "model_type": args.model_family,
        "initialization": initialization,
        "run_dir": str(run_dir),
        "created_at_utc": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "split_group_requested": args.split_group,
        "split_group_column": report["split_group_column"],
        "split_strategy": report["split_strategy"],
        "backbone": args.backbone if args.model_family == "transfer" else None,
        "backbone_weights": args.backbone_weights if args.model_family == "transfer" else None,
        "tf_data_debug": os.environ.get("SKIN_CANCER_TF_DATA_DEBUG", "0").strip().lower() in {"1", "true"},
        "use_ema": args.ema,
        "use_tabular": args.tabular,
        "finalized": False,
        "inference_scaling_enabled": None,
        "temperature_calibration_enabled": None,
        "temperature": None,
        "full_train_size": splits["train"]["n_samples"],
        "full_val_size": splits["val"]["n_samples"],
        "full_test_size": splits["test"]["n_samples"],
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": splits["test"]["n_samples"],
        "provenance": {
            "initialization": initialization,
            "environment": environment_provenance(config.PROJECT_ROOT),
            "split_manifest_sha256": sha256_file(paths["split_manifest"]),
            "best_model_sha256": sha256_file(best_path),
            "determinism": {"seed": args.seed, "tensorflow_op_determinism_requested": True},
        },
    }
    save_json(run_config, paths["run_config"])

    monitor = f"val_{args.monitor_metric}"
    values = history.get(monitor, [])
    best = int(np.argmax(values)) if values else None
    summary = {
        "run_name": args.run_name,
        "run_dir": str(run_dir),
        "best_model_path": str(best_path),
        "monitor_metric": monitor,
        "best_epoch": best + 1 if best is not None else None,
        "best_metric_value": values[best] if best is not None else None,
        "epochs_trained": len(history.get("loss", [])),
    }
    save_json(summary, paths["training_summary"])
    paths["latest_run_pointer"].write_text(str(run_dir), encoding="utf-8")
    print(f"Best epoch {summary['best_epoch']}, saved to {best_path}")
    return {
        "run_name": args.run_name, "run_dir": str(run_dir), "best_model_path": str(best_path),
        "training_summary": summary, "run_config": run_config,
    }


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
