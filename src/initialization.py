"""Reuse a run's split and optionally its CNN weights and metadata encoder."""

import argparse
import json
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src import config
from src.loader import compute_split_integrity_report, resolve_split_group
from src.provenance import sha256_file
from src.tabular import encode_tabular_features


def _require_local_source_file(path: Path) -> Path:
    path = Path(path)
    file_stat = path.stat()
    if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size == 0:
        raise ValueError(f"Source artifact must be a nonempty file: {path}")
    if getattr(file_stat, "st_flags", 0) & getattr(stat, "SF_DATALESS", 0x40000000):
        raise OSError(f"Source artifact is not available offline (dataless): {path}")
    return path


def _read_source_config(path: Path) -> dict:
    payload = json.loads(_require_local_source_file(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Source configuration must be a JSON object: {path}")
    if payload.get("class_to_index") != config.CLASS_TO_INDEX:
        raise ValueError(f"Source class_to_index does not match the current class mapping: {path}")
    return payload


def _verify_source_hash(path: Path, expected: str | None) -> str:
    actual = sha256_file(_require_local_source_file(path))
    if expected and actual != expected:
        raise ValueError(f"Source artifact SHA-256 mismatch: {path}")
    return actual


def load_fixed_splits(manifest_path: Path, metadata: pd.DataFrame, group_col: str) -> tuple:
    """Keep source rows and split assignments; resolve only paths against current data."""
    source = pd.read_csv(_require_local_source_file(manifest_path))
    required = {"image_id", "lesion_id", "dx", "label", "split", group_col}
    if not required.issubset(source.columns):
        raise ValueError(f"Source split manifest is missing columns: {sorted(required - set(source.columns))}")
    if source[list(required)].isna().any().any():
        raise ValueError("Source split manifest contains missing image, label or group identities.")
    if set(source["split"].unique()) != {"train", "val", "test"}:
        raise ValueError("Source split manifest must contain exactly nonempty train, val and test partitions.")
    if source["image_id"].duplicated().any() or metadata["image_id"].duplicated().any():
        raise ValueError("Image IDs must be unique in both source manifest and current metadata.")
    if group_col not in metadata.columns:
        raise ValueError(f"Current metadata is missing the source grouping column: {group_col}")
    missing = set(source["image_id"]) - set(metadata["image_id"])
    if missing:
        raise ValueError(f"Current data is missing {len(missing)} source images, e.g. {sorted(missing)[:3]}")
    current = metadata.set_index("image_id").loc[source["image_id"]].reset_index()
    source_labels = pd.to_numeric(source["label"], errors="raise")
    if not np.array_equal(source_labels.to_numpy(), source["dx"].map(config.CLASS_TO_INDEX).to_numpy()):
        raise ValueError("Source labels do not match the current class mapping.")
    for column in {"lesion_id", "dx", "label", group_col}:
        if not source[column].astype("string").reset_index(drop=True).equals(
            current[column].astype("string").reset_index(drop=True)
        ):
            raise ValueError(f"Source/current metadata disagree on {column}; refusing to change source identities.")
    # Preserve source features as well as the encoder. A changed CSV must not
    # silently alter features used by the checkpoint being fine-tuned.
    for column in ("age", "sex", "localization", "patient_id"):
        if column not in current:
            continue
        if column not in source:
            source[column] = current[column].to_numpy()
            continue
        if column == "age":
            equal = np.allclose(
                pd.to_numeric(source[column], errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(current[column], errors="coerce").to_numpy(dtype=float),
                equal_nan=True,
            )
        else:
            equal = source[column].astype("string").fillna("unknown").reset_index(drop=True).equals(
                current[column].astype("string").fillna("unknown").reset_index(drop=True)
            )
        if not equal:
            raise ValueError(f"Source/current metadata disagree on {column}; source features must be preserved.")
    source["image_path"] = current["image_path"].astype(str).to_numpy()
    frames = tuple(
        source[source["split"] == split].drop(columns="split").reset_index(drop=True)
        for split in ("train", "val", "test")
    )
    integrity = compute_split_integrity_report(*frames)
    if integrity["leakage_detected"]:
        raise ValueError(f"Source split manifest contains image, lesion or patient leakage: {integrity}")
    return frames


def prepare_source_run(args: argparse.Namespace, metadata: pd.DataFrame) -> dict | None:
    """Validate a fixed partition and optional weight initialization before training."""
    initial_dir = args.initial_run_dir
    manifest_arg = args.split_manifest
    if initial_dir is None and manifest_arg is None:
        return None
    if initial_dir is not None and manifest_arg is not None:
        raise ValueError("--initial-run-dir and --split-manifest are mutually exclusive.")
    initial_dir = Path(initial_dir).resolve() if initial_dir is not None else None
    manifest = initial_dir / "splits.csv" if initial_dir is not None else Path(manifest_arg).resolve()
    config_path = manifest.parent / "run_config.json"
    source_config = _read_source_config(config_path) if initial_dir is not None or config_path.exists() else {}
    if initial_dir is not None and source_config.get("model_type") != "custom_cnn":
        raise ValueError("Warm-start source run must have model_type='custom_cnn'.")
    group_col = source_config.get("split_group_column") or resolve_split_group(metadata, args.split_group)
    if group_col not in {"lesion_id", "patient_id"}:
        raise ValueError(f"Unsupported source split grouping: {group_col}")
    args.split_group = "patient" if group_col == "patient_id" else "lesion"
    if "split_seed" in source_config or "seed" in source_config:
        args.split_seed = int(source_config.get("split_seed", source_config.get("seed")))
    source_provenance = source_config.get("provenance", {})
    manifest_hash = _verify_source_hash(manifest, source_provenance.get("split_manifest_sha256"))
    frames = load_fixed_splits(manifest, metadata, group_col)
    state = {
        "frames": frames,
        "group_column": group_col,
        "tabular_preprocessor": None,
        "weights": None,
        "provenance": {
            "strategy": "warm_start_custom_cnn" if initial_dir is not None else "fixed_split_manifest",
            "source_split_manifest": str(manifest),
            "source_split_manifest_sha256": manifest_hash,
            "split_assignments_reused": True,
            "image_paths_remapped": True,
        },
    }
    if source_config:
        state["provenance"]["source_run_config_sha256"] = sha256_file(config_path)
    if initial_dir is None:
        return state
    if args.model_family != "custom_cnn":
        raise ValueError("--initial-run-dir is supported only for custom_cnn.")
    args.image_size = int(source_config["image_size"])
    args.model_size = str(source_config["model_size"])
    args.resize_mode = str(source_config["resize_mode"])
    args.tabular = bool(source_config["use_tabular"])
    if args.image_size <= 0 or args.model_size not in {"compact", "base", "large"}:
        raise ValueError("Source CNN image size or model size is invalid.")
    if args.resize_mode not in {"pad", "stretch"}:
        raise ValueError("Source CNN resize mode is invalid.")
    expected_tabular_dim = int(source_config.get("tabular_dim", 0))
    if args.tabular != (expected_tabular_dim > 0):
        raise ValueError("Source tabular configuration and dimension disagree.")
    if args.tabular:
        preprocessor_path = initial_dir / "tabular_preprocessor.json"
        preprocessor_hash = _verify_source_hash(preprocessor_path, None)
        preprocessor = json.loads(preprocessor_path.read_text(encoding="utf-8"))
        encoded = encode_tabular_features(frames[0], preprocessor)
        if encoded.shape[1] != expected_tabular_dim:
            raise ValueError("Source tabular preprocessor dimension disagrees with its CNN configuration.")
        state["tabular_preprocessor"] = preprocessor
        state["provenance"]["source_tabular_preprocessor_sha256"] = preprocessor_hash
    checkpoint = initial_dir / "models" / "custom_cnn_best.keras"
    checkpoint_hash = _verify_source_hash(checkpoint, source_provenance.get("best_model_sha256"))
    source_model = tf.keras.models.load_model(checkpoint, compile=False)
    expected_shapes = [(None, args.image_size, args.image_size, 3)]
    if args.tabular:
        expected_shapes.append((None, expected_tabular_dim))
    if [tuple(tensor.shape) for tensor in source_model.inputs] != expected_shapes:
        raise ValueError("Source checkpoint input dimensions disagree with its run configuration.")
    if len(source_model.outputs) != 1 or tuple(source_model.outputs[0].shape) != (None, config.NUM_CLASSES):
        raise ValueError("Source checkpoint output dimensions disagree with the current class mapping.")
    state["weights"] = source_model.get_weights()
    state["provenance"].update({
        "source_run_dir": str(initial_dir),
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": checkpoint_hash,
        "optimizer_restored": False,
        "epochs_are_additional": True,
    })
    return state
