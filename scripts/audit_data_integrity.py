#!/usr/bin/env python3
"""Audit split integrity and leakage risk for HAM10000 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.loader import compute_split_integrity_report, load_ham10000_metadata, load_split_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit data/split integrity for a HAM10000 run.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--hash-check", action="store_true", help="Enable expensive duplicate binary hash checks.")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _hash_duplicate_report(split_df: pd.DataFrame) -> dict:
    # Keep one entry per row. The same file can appear under two IDs and splits.
    hash_to_splits: dict[str, list[str]] = {}
    missing_files = []
    for raw_path, split in zip(split_df["image_path"].astype(str), split_df["split"]):
        path = Path(raw_path)
        if not path.is_file():
            missing_files.append(raw_path)
            continue
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        hash_to_splits.setdefault(digest, []).append(split)

    duplicate_groups = [splits for splits in hash_to_splits.values() if len(splits) > 1]

    return {
        "duplicate_hash_groups": len(duplicate_groups),
        "duplicate_extra_files": sum(len(splits) - 1 for splits in duplicate_groups),
        "cross_split_duplicate_groups": sum(len(set(splits)) > 1 for splits in duplicate_groups),
        "missing_files": int(len(missing_files)),
        "missing_files_preview": missing_files[:10],
    }


def _class_distribution(frame: pd.DataFrame) -> dict:
    counts = frame["dx"].value_counts().sort_index()
    total = float(len(frame))
    payload = {
        "count": int(len(frame)),
        "class_counts": {str(k): int(v) for k, v in counts.to_dict().items()},
        "class_pct": {str(k): float((v / total) * 100.0) for k, v in counts.to_dict().items()},
    }
    if "dx_type" in frame.columns:
        dx_type_counts = frame["dx_type"].value_counts().sort_index()
        payload["dx_type_counts"] = {str(k): int(v) for k, v in dx_type_counts.to_dict().items()}
        payload["dx_type_pct"] = {str(k): float((v / total) * 100.0) for k, v in dx_type_counts.to_dict().items()}
    return payload


def _resolve_run_dir(results_dir: Path, run_name: str | None) -> Path:
    if run_name:
        return results_dir / run_name
    latest_pointer = results_dir / "latest_run.txt"
    if latest_pointer.exists():
        candidate = Path(latest_pointer.read_text(encoding="utf-8").strip())
        if candidate.exists():
            return candidate
    return results_dir


def _manifest_consistency_report(metadata: pd.DataFrame, split_df: pd.DataFrame) -> dict:
    metadata_image_ids = set(metadata["image_id"].astype(str).tolist())
    split_image_ids = split_df["image_id"].astype(str)
    split_image_id_set = set(split_image_ids.tolist())

    duplicate_image_ids = (
        split_image_ids[split_image_ids.duplicated()]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    missing_from_split = sorted(metadata_image_ids - split_image_id_set)
    extra_in_split = sorted(split_image_id_set - metadata_image_ids)

    missing_image_paths = [
        raw_path
        for raw_path in split_df["image_path"].astype(str).tolist()
        if not Path(raw_path).is_file()
    ]

    checks = {
        "row_count_matches_metadata": bool(len(split_df) == len(metadata)),
        "no_duplicate_image_ids": bool(len(duplicate_image_ids) == 0),
        "no_missing_metadata_image_ids": bool(len(missing_from_split) == 0),
        "no_extra_split_image_ids": bool(len(extra_in_split) == 0),
        "all_image_paths_exist": bool(len(missing_image_paths) == 0),
        "unique_metadata_image_ids": metadata["image_id"].is_unique,
    }
    if all(checks.values()):
        # Compare by ID even if the manifest was shuffled or used relative paths.
        reference = metadata.set_index("image_id").loc[split_df["image_id"]].reset_index()
        observed = split_df.reset_index(drop=True)
        for column in ("lesion_id", "dx", "label", "patient_id", "sex", "localization", "dx_type"):
            if column in reference:
                checks[f"{column}_matches_metadata"] = column in observed and (
                    reference[column].astype("string").equals(observed[column].astype("string"))
                )
        if "age" in reference:
            checks["age_matches_metadata"] = "age" in observed and (
                reference["age"].astype("Float64").equals(observed["age"].astype("Float64"))
            )
        checks["image_path_matches_metadata"] = reference["image_path"].map(
            lambda value: Path(value).resolve()
        ).equals(observed["image_path"].map(lambda value: Path(value).resolve()))
    passed = bool(all(checks.values()))

    return {
        "passed": passed,
        "checks": checks,
        "metadata_rows": int(len(metadata)),
        "split_rows": int(len(split_df)),
        "duplicate_image_ids": int(len(duplicate_image_ids)),
        "duplicate_image_ids_preview": duplicate_image_ids[:10],
        "missing_metadata_image_ids": int(len(missing_from_split)),
        "missing_metadata_image_ids_preview": missing_from_split[:10],
        "extra_split_image_ids": int(len(extra_in_split)),
        "extra_split_image_ids_preview": extra_in_split[:10],
        "missing_image_paths": int(len(missing_image_paths)),
        "missing_image_paths_preview": missing_image_paths[:10],
    }


def main() -> int:
    args = parse_args()
    run_dir = _resolve_run_dir(args.results_dir, args.run_name)
    split_manifest = args.split_manifest or (run_dir / "splits.csv")
    if not split_manifest.exists():
        raise FileNotFoundError(f"Split manifest not found: {split_manifest}")

    metadata = load_ham10000_metadata(args.data_dir, max_dropped_fraction=0.0)
    train_df, val_df, test_df = load_split_manifest(split_manifest)
    split_df = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )

    integrity = compute_split_integrity_report(train_df, val_df, test_df)
    manifest_consistency = _manifest_consistency_report(metadata, split_df)

    report = {
        "run_dir": str(run_dir),
        "split_manifest": str(split_manifest),
        "metadata_columns": [str(col) for col in metadata.columns.tolist()],
        "patient_id_available_in_metadata": bool("patient_id" in metadata.columns),
        "metadata_rows": int(len(metadata)),
        "metadata_lesions": int(metadata["lesion_id"].nunique()),
        "splits": {
            "train": _class_distribution(train_df),
            "val": _class_distribution(val_df),
            "test": _class_distribution(test_df),
        },
        "integrity": integrity,
        "manifest_consistency": manifest_consistency,
    }

    if args.hash_check:
        report["binary_hash_duplicates"] = _hash_duplicate_report(split_df)

    output = args.output or (run_dir / "data_integrity_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved data integrity audit to: {output}")
    print(
        "Leakage flags | "
        f"lesion_overlap={integrity['lesion_overlap']} "
        f"image_overlap={integrity['image_overlap']} "
        f"patient_overlap_available={integrity['patient_overlap_available']} "
        f"patient_overlap={integrity['patient_overlap']}"
    )
    if args.hash_check:
        dup = report["binary_hash_duplicates"]
        print(
            "Binary hash duplicates | "
            f"groups={dup['duplicate_hash_groups']} "
            f"cross_split_groups={dup['cross_split_duplicate_groups']}"
        )
    print(
        "Manifest consistency | "
        f"passed={manifest_consistency['passed']} "
        f"metadata_rows={manifest_consistency['metadata_rows']} "
        f"split_rows={manifest_consistency['split_rows']} "
        f"missing_image_paths={manifest_consistency['missing_image_paths']}"
    )
    if not manifest_consistency["passed"]:
        print("Failed checks:", ", ".join(k for k, ok in manifest_consistency["checks"].items() if not ok))

    failed = bool(integrity["leakage_detected"]) or not bool(manifest_consistency["passed"])
    if args.hash_check:
        failed = failed or report["binary_hash_duplicates"]["cross_split_duplicate_groups"] > 0
        failed = failed or report["binary_hash_duplicates"]["missing_files"] > 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
