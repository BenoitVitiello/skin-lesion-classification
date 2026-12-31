"""Stable hashing and experiment provenance helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return a SHA-256 digest without loading the whole file into memory."""
    target = Path(path)
    digest = hashlib.sha256()
    try:
        with target.open("rb") as handle:
            while chunk := handle.read(int(chunk_size)):
                digest.update(chunk)
    except OSError as exc:
        raise OSError(f"Unable to hash artifact '{target}': {exc}") from exc
    return digest.hexdigest()


def stable_json_dumps(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def fingerprint_payload(payload: dict) -> str:
    return hashlib.sha256(stable_json_dumps(payload).encode("utf-8")).hexdigest()


def git_state(project_root: Path) -> dict:
    """Capture the current commit and whether tracked/untracked files differ."""
    root = Path(project_root)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "worktree_dirty": None}
    return {"commit": commit or None, "worktree_dirty": bool(status.strip())}


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_provenance(project_root: Path) -> dict:
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": {
            "tensorflow": _package_version("tensorflow"),
            "keras": _package_version("keras"),
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scikit_learn": _package_version("scikit-learn"),
        },
        "git": git_state(project_root),
    }


def build_inference_protocol(
    *,
    model_records: list[dict],
    tta_rounds: int,
    image_size: int,
    resize_mode: str,
    use_tabular: bool,
    class_to_index: dict[str, int],
    tabular_preprocessor_sha256: str | None,
    tta_scheme: str | None = None,
    tta_views: list[str] | None = None,
) -> dict:
    protocol = {
        "schema_version": 1,
        "aggregation": "arithmetic_mean_probabilities",
        "models": [
            {"name": str(item["name"]), "sha256": str(item["sha256"])}
            for item in model_records
        ],
        "tta_rounds": int(tta_rounds),
        "image_size": int(image_size),
        "resize_mode": str(resize_mode),
        "use_tabular": bool(use_tabular),
        "class_to_index": {
            str(name): int(index)
            for name, index in sorted(class_to_index.items(), key=lambda item: item[1])
        },
        "tabular_preprocessor_sha256": (
            str(tabular_preprocessor_sha256) if use_tabular else None
        ),
    }
    if tta_scheme is not None:
        if not tta_views:
            raise ValueError("A versioned TTA protocol must declare its ordered views")
        protocol["schema_version"] = 2
        protocol["tta_scheme"] = str(tta_scheme)
        protocol["tta_views"] = [str(view) for view in tta_views]
    protocol["fingerprint"] = fingerprint_payload(protocol)
    return protocol


def protocol_matches(expected: dict, actual: dict) -> bool:
    return bool(expected.get("fingerprint")) and expected.get("fingerprint") == actual.get("fingerprint")
