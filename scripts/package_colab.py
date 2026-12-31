#!/usr/bin/env python3
"""Build local, allowlisted Colab archives without uploading any files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ARCHIVE = "skin_cancer_colab_code.zip"
DATA_ARCHIVE = "HAM10000_data.zip"
MANIFEST_NAME = "package_manifest.json"
DATA_FOLDERS = ("HAM10000_images_part_1", "HAM10000_images_part_2")
SOURCE_RUN_FILES = (
    "models/custom_cnn_best.keras", "run_config.json", "splits.csv", "tabular_preprocessor.json",
)
ROOT_FILES = (
    "README.md", "LICENSE", "pyproject.toml", "requirements-colab.txt",
    "requirements.txt", "requirements-gpu.txt", "Makefile",
)
REQUIRED_ROOT_FILES = {"README.md", "LICENSE", "pyproject.toml", "requirements-colab.txt"}
EXCLUDED_NAMES = {"__pycache__", "cache", "venv", "node_modules"}
SECRET_NAME = re.compile(r"(?:secrets?|credentials?|tokens?)(?:[._-]|$)", re.IGNORECASE)
CHUNK_SIZE = 1 << 20


def _reject_symlink_path(path: Path) -> None:
    for candidate in (path, *path.parents):
        if candidate.is_symlink():
            raise ValueError(f"Symlinks are not allowed in export paths: {candidate}")


def validate_local_file(path: Path) -> os.stat_result:
    """Check residency before opening a file, so macOS cannot hydrate it implicitly."""
    _reject_symlink_path(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    if getattr(info, "st_flags", 0) & getattr(stat, "SF_DATALESS", 0x40000000):
        raise OSError(f"File is not available locally (dataless): {path}")
    return info


def _excluded(name: str) -> bool:
    return name.startswith(".") or name in EXCLUDED_NAMES or bool(SECRET_NAME.match(name))


def collect_code_files(project_root: Path, source_run: Path) -> list[tuple[Path, str]]:
    """Use an explicit allowlist; never include results, credentials, caches, or notebooks."""
    entries = []
    _reject_symlink_path(project_root)
    for folder in ("src", "scripts", "tests"):
        directory = project_root / folder
        _reject_symlink_path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"Required code directory is missing: {directory}")
        for current, directories, filenames in os.walk(directory, followlinks=False):
            directories[:] = sorted(name for name in directories if not _excluded(name))
            for name in directories:
                _reject_symlink_path(Path(current) / name)
            for name in sorted(filenames):
                if _excluded(name) or not name.endswith(".py"):
                    continue
                path = Path(current) / name
                validate_local_file(path)
                entries.append((path, path.relative_to(project_root).as_posix()))
    for name in ROOT_FILES:
        path = project_root / name
        if name in REQUIRED_ROOT_FILES or path.exists() or path.is_symlink():
            validate_local_file(path)
            entries.append((path, name))
    for name in SOURCE_RUN_FILES:
        path = source_run / name
        validate_local_file(path)
        entries.append((path, f"source_run/{name}"))
    return sorted(entries, key=lambda item: item[1])


def collect_data_files(data_dir: Path) -> list[tuple[Path, str]]:
    """Require a one-to-one metadata/image mapping; ignore flattened hmnist CSVs."""
    metadata = data_dir / "HAM10000_metadata.csv"
    validate_local_file(metadata)
    identifiers = set()
    with metadata.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if "image_id" not in (reader.fieldnames or []):
            raise ValueError("HAM10000 metadata must contain image_id")
        for row in reader:
            image_id = row["image_id"]
            if not re.fullmatch(r"ISIC_[0-9]+", image_id or ""):
                raise ValueError(f"Invalid metadata image_id: {image_id!r}")
            if image_id in identifiers:
                raise ValueError(f"Duplicate image_id in metadata: {image_id}")
            identifiers.add(image_id)
    if not identifiers:
        raise ValueError("HAM10000 metadata contains no image rows")

    images = {}
    for folder in DATA_FOLDERS:
        directory = data_dir / folder
        _reject_symlink_path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"Required image directory is missing: {directory}")
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            validate_local_file(path)
            if path.stem in images:
                raise ValueError(f"Duplicate JPEG image_id: {path.stem}")
            images[path.stem] = path
    missing = sorted(identifiers - images.keys())
    extra = sorted(images.keys() - identifiers)
    if missing or extra:
        raise ValueError(
            f"Metadata/JPEG mismatch: {len(missing)} missing {missing[:3]}, "
            f"{len(extra)} extra {extra[:3]}"
        )
    entries = [(metadata, "data/HAM10000_metadata.csv")]
    entries.extend((path, f"data/{path.parent.name}/{path.name}") for path in images.values())
    return sorted(entries, key=lambda item: item[1])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_signature(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _load_manifest(path: Path) -> dict:
    if not path.exists() and not path.is_symlink():
        return {"schema_version": 1, "archives": {}}
    validate_local_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("archives"), dict):
        raise ValueError(f"Unsupported package manifest: {path}")
    for name, record in payload["archives"].items():
        if name not in {CODE_ARCHIVE, DATA_ARCHIVE} or not isinstance(record, dict):
            raise ValueError(f"Invalid existing archive record: {name}")
        archive_path = path.parent / name
        validate_local_file(archive_path)
        if archive_path.stat().st_size != record.get("size_bytes") or _sha256(archive_path) != record.get("sha256"):
            raise ValueError(f"Existing archive does not match its manifest: {archive_path}")
    return payload


def _verify_archive(path: Path, records: list[dict]) -> None:
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != [record["path"] for record in records]:
            raise ValueError("Archive member list differs from the allowlist")
        for record in records:
            digest = hashlib.sha256()
            size = 0
            with archive.open(record["path"]) as handle:
                for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
                    digest.update(chunk)
                    size += len(chunk)
            if digest.hexdigest() != record["sha256"] or size != record["size_bytes"]:
                raise ValueError(f"Archive member verification failed: {record['path']}")


def write_archive(output_dir: Path, name: str, entries: list[tuple[Path, str]]) -> dict:
    """Publish a verified local ZIP exclusively, then append its manifest record."""
    if name not in {CODE_ARCHIVE, DATA_ARCHIVE}:
        raise ValueError(f"Unsupported export filename: {name}")
    _reject_symlink_path(output_dir)
    target = output_dir / name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to overwrite export: {target}")
    archive_names = [entry[1] for entry in entries]
    if not entries or len(set(archive_names)) != len(archive_names):
        raise ValueError("Archive must contain a nonempty, unique allowlist")
    for archive_name in archive_names:
        if archive_name.startswith("/") or ".." in Path(archive_name).parts or "\\" in archive_name:
            raise ValueError(f"Unsafe archive path: {archive_name}")
    source_stats = [validate_local_file(path) for path, _ in entries]
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_NAME
    manifest = _load_manifest(manifest_path)
    if name in manifest["archives"]:
        raise FileExistsError(f"Refusing to overwrite manifest entry: {name}")
    previous_manifest = manifest_path.read_bytes() if manifest_path.exists() else None
    required_bytes = sum(info.st_size for info in source_stats) + len(entries) * 1024 + (128 << 20)
    if shutil.disk_usage(output_dir).free < required_bytes:
        raise OSError(f"Insufficient free space: need at least {required_bytes:,} bytes for {name}")

    with tempfile.TemporaryDirectory(prefix=".colab-package-", dir=output_dir) as temporary:
        temporary_dir = Path(temporary)
        temporary_archive = temporary_dir / name
        records = []
        with zipfile.ZipFile(temporary_archive, "x", allowZip64=True) as archive:
            for index, ((source, archive_name), before) in enumerate(zip(entries, source_stats), 1):
                info = zipfile.ZipInfo(archive_name, date_time=(2026, 9, 9, 0, 0, 0))
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                info.compress_type = (
                    zipfile.ZIP_STORED if source.suffix.lower() in {".jpg", ".jpeg", ".keras"}
                    else zipfile.ZIP_DEFLATED
                )
                digest = hashlib.sha256()
                size = 0
                with source.open("rb") as incoming, archive.open(info, "w", force_zip64=True) as outgoing:
                    for chunk in iter(lambda: incoming.read(CHUNK_SIZE), b""):
                        digest.update(chunk)
                        outgoing.write(chunk)
                        size += len(chunk)
                if _source_signature(before) != _source_signature(validate_local_file(source)) or size != before.st_size:
                    raise RuntimeError(f"Source changed during packaging: {source}")
                records.append({"path": archive_name, "sha256": digest.hexdigest(), "size_bytes": size})
                if index % 1000 == 0:
                    print(f"{name}: {index}/{len(entries)} files archived", flush=True)
        print(f"{name}: verifying every archived file", flush=True)
        _verify_archive(temporary_archive, records)
        record = {
            "sha256": _sha256(temporary_archive),
            "size_bytes": temporary_archive.stat().st_size,
            "file_count": len(records),
            "files": records,
        }
        manifest["archives"][name] = record
        temporary_manifest = temporary_dir / MANIFEST_NAME
        temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if manifest_path.is_symlink() or (manifest_path.read_bytes() if manifest_path.exists() else None) != previous_manifest:
            raise RuntimeError("Package manifest changed concurrently; refusing to overwrite it")
        # link() is exclusive, unlike rename()/replace(): an existing export survives a race.
        os.link(temporary_archive, target)
        try:
            os.replace(temporary_manifest, manifest_path)
        except BaseException:
            target.unlink()  # Only remove the new archive created by this call.
            raise
    print(f"Created {target} ({record['size_bytes']:,} bytes, SHA-256 {record['sha256']})", flush=True)
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("dist/colab_20260909"))
    parser.add_argument("--source-run", type=Path, default=Path("results/custom_cnn_20260831_cpu"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--include-data", action="store_true", help="Also export JPEG images and HAM10000 metadata.")
    parser.add_argument("--data-only", action="store_true", help="Export only the dataset; implies --include-data.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    planned = []
    if not args.data_only:
        planned.append((CODE_ARCHIVE, collect_code_files(PROJECT_ROOT, args.source_run.absolute())))
    if args.include_data or args.data_only:
        planned.append((DATA_ARCHIVE, collect_data_files(args.data_dir.absolute())))
    for name, _ in planned:
        target = args.output_dir / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to overwrite export: {target}")
    for name, entries in planned:
        write_archive(args.output_dir.absolute(), name, entries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
