#!/usr/bin/env python3
"""Evaluate a trained run on an external labeled manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.evaluate import add_inference_args, evaluate_frame, load_run
from src.provenance import sha256_file
from src.utils import save_json, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="External validation for a trained HAM10000 run.")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with image_path and dx or label columns.")
    parser.add_argument("--image-root", type=Path, default=None, help="Optional root for relative image_path values.")
    parser.add_argument("--run-name", required=True)
    add_inference_args(parser)
    parser.add_argument("--output-prefix", type=str, default=None)
    return parser.parse_args()


def load_external_manifest(path: Path, image_root: Path | None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "image_path" not in frame.columns and "path" in frame.columns:
        frame = frame.rename(columns={"path": "image_path"})
    if "image_path" not in frame.columns:
        raise ValueError("External manifest must contain image_path or path.")

    if frame.empty or frame["image_path"].isna().any():
        raise ValueError("External manifest must contain images with complete paths.")
    if "dx" not in frame and "label" not in frame:
        raise ValueError("External manifest must contain either label or dx.")
    if "dx" in frame and not frame["dx"].isin(config.CLASS_TO_INDEX).all():
        raise ValueError("Unknown or missing dx in external manifest. Map every class before evaluation.")
    if "label" in frame:
        if not frame["label"].isin(config.INDEX_TO_CLASS).all():
            raise ValueError("Invalid external label. Use integer class IDs from CLASS_TO_INDEX.")
        frame["label"] = frame["label"].astype(int)
        if "dx" in frame and not (frame["label"] == frame["dx"].map(config.CLASS_TO_INDEX)).all():
            raise ValueError("External label and dx disagree.")
        frame["dx"] = frame["label"].map(config.INDEX_TO_CLASS)
    else:
        frame["label"] = frame["dx"].map(config.CLASS_TO_INDEX).astype(int)

    root = image_root if image_root is not None else path.parent
    resolved_paths = []
    for value in frame["image_path"].astype(str):
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved_paths.append(str(candidate.resolve()))
    frame["image_path"] = resolved_paths

    missing = [p for p in resolved_paths if not Path(p).is_file()]
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(f"{len(missing)} external images are missing. First paths: {preview}")

    if "image_id" not in frame.columns:
        frame["image_id"] = [Path(p).stem for p in frame["image_path"].astype(str)]
    if frame["image_id"].isna().any() or not frame["image_id"].is_unique or not frame["image_path"].is_unique:
        raise ValueError("External image IDs and paths must be complete and unique.")
    for col, default in [("age", np.nan), ("sex", "unknown"), ("localization", "unknown")]:
        if col not in frame.columns:
            frame[col] = default

    return frame.reset_index(drop=True)


def check_external_overlap(external: pd.DataFrame, split_manifest: Path) -> list[str]:
    """Reject known overlap with any internal partition, including the internal test."""
    internal = pd.read_csv(split_manifest)
    checked = []
    for column in ("image_path", "image_id", "lesion_id", "patient_id"):
        if column not in external or column not in internal:
            continue
        left, right = external[column].dropna().astype(str), internal[column].dropna().astype(str)
        if left.empty or right.empty:
            continue
        if column == "image_path":
            left = left.map(lambda value: str(Path(value).resolve()))
            right = right.map(lambda value: str(Path(value).resolve()))
        if set(left).intersection(right):
            raise ValueError(f"External {column} overlaps the internal split manifest.")
        checked.append(column)
    return checked


def main() -> int:
    args = parse_args()
    set_global_seed(args.seed)
    paths, run = load_run(args.results_dir, args.run_name)
    frame = load_external_manifest(args.manifest, args.image_root)
    checked = check_external_overlap(frame, paths["split_manifest"])
    prefix = args.output_prefix or f"external_{args.manifest.stem}"
    if Path(prefix).name != prefix:
        raise ValueError("The output prefix must be a file name.")
    paths["predictions"] = paths["run_dir"] / f"{prefix}_predictions.csv"
    paths["error_analysis"] = paths["run_dir"] / f"{prefix}_error_analysis.json"
    paths["confusion_matrix"] = paths["plots_dir"] / f"{prefix}_confusion_matrix.png"
    output = paths["run_dir"] / f"{prefix}_metrics.json"
    if output in {paths["test_metrics"], paths["val_metrics"]}:
        raise ValueError("Choose a prefix other than test or val to preserve the original metrics.")
    metrics = evaluate_frame(args, frame, paths, run, external=True)
    metrics.update(
        external_manifest=str(args.manifest),
        external_manifest_sha256=sha256_file(args.manifest),
        overlap_checks=checked,
        n_samples=len(frame),
    )
    save_json(metrics, output)
    print(f"External metrics saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
