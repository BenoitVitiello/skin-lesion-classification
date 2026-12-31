"""Shared model selection and prediction for validation and evaluation."""

from __future__ import annotations

import hashlib
import json
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from src.provenance import build_inference_protocol, sha256_file

LEGACY_TTA_SCHEME = "legacy_v1"
CURRENT_TTA_SCHEME = "dihedral_v2"
TTA_SCHEMES = (LEGACY_TTA_SCHEME, CURRENT_TTA_SCHEME)
_UNIQUE_TTA_VIEWS = (
    "flip_left_right",
    "flip_up_down",
    "rotate_180",
    "rotate_90",
    "rotate_270",
    "flip_left_right_after_rotate_90",
    "flip_up_down_after_rotate_90",
)


def resolve_tta_scheme(
    saved_protocol: dict | None,
    requested_scheme: str | None = None,
    *,
    default: str = LEGACY_TTA_SCHEME,
) -> str:
    """Preserve historical TTA unless a caller explicitly selects a new scheme."""
    if requested_scheme is not None:
        scheme = requested_scheme
    elif saved_protocol is None:
        scheme = default
    elif int(saved_protocol.get("schema_version", 1)) == 1:
        scheme = LEGACY_TTA_SCHEME
    elif int(saved_protocol.get("schema_version", 0)) == 2:
        scheme = saved_protocol.get("tta_scheme")
    else:
        raise ValueError("Unsupported saved inference protocol schema")
    if scheme not in TTA_SCHEMES:
        raise ValueError(f"Unsupported TTA scheme: {scheme!r}")
    return str(scheme)


def tta_view_names(tta_rounds: int, *, tta_scheme: str = LEGACY_TTA_SCHEME) -> list[str]:
    """Return the exact ordered views, including the untransformed input."""
    scheme = resolve_tta_scheme(None, tta_scheme)
    rounds = int(tta_rounds)
    if scheme == CURRENT_TTA_SCHEME:
        if rounds < 0 or rounds > len(_UNIQUE_TTA_VIEWS):
            raise ValueError("dihedral_v2 requires 0 <= tta_rounds <= 7; views must not repeat")
        return ["identity", *_UNIQUE_TTA_VIEWS[:rounds]]
    legacy_views = (
        "flip_left_right", "flip_up_down", "rotate_180", "rotate_90",
        "rotate_180", "rotate_270", "flip_left_right_after_rotate_90",
    )
    return ["identity", *(legacy_views[index % 7] for index in range(max(0, rounds)))]


def _repository_root(start: Path) -> Path | None:
    for candidate in [start, *start.parents]:
        if (candidate / ".git").exists():
            return candidate
    return None


def resolve_artifact_path(raw_path: str, manifest_path: Path) -> Path:
    raw = Path(str(raw_path))
    if raw.is_absolute():
        return raw
    candidates = [raw, manifest_path.parent / raw]
    root = _repository_root(manifest_path.parent)
    if root is not None:
        candidates.append(root / raw)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def model_state_key(path: Path, file_hash: str) -> str:
    """Ignore Keras save timestamps when identifying repeated checkpoints.

    The inference protocol still records the exact SHA-256 of every selected
    archive. This second identity only controls duplicate detection.
    """
    if path.suffix != ".keras" or not zipfile.is_zipfile(path):
        return file_hash
    with zipfile.ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if name != "metadata.json")
        if "config.json" not in names or "model.weights.h5" not in names:
            return file_hash
        contents = []
        for name in names:
            digest = hashlib.sha256()
            with archive.open(name) as member:
                for block in iter(lambda: member.read(1 << 20), b""):
                    digest.update(block)
            contents.append((name, digest.hexdigest()))
    return hashlib.sha256(json.dumps(contents).encode()).hexdigest()


def select_unique_model_paths(
    *,
    best_model_path: Path,
    manifest_path: Path,
    top_k: int,
    strict: bool,
) -> tuple[list[Path], list[dict]]:
    """Select at most ``top_k`` unique model states, including the best model."""
    requested = int(top_k)
    if requested < 1:
        raise ValueError("top_k must be at least 1")
    best = Path(best_model_path)
    if not best.exists():
        raise FileNotFoundError(f"Best model not found: {best}")

    candidates = [best]
    manifest = Path(manifest_path)
    if requested > 1:
        if not manifest.exists():
            if strict:
                raise FileNotFoundError(f"Top-k checkpoint manifest not found: {manifest}")
            warnings.warn(
                f"Top-k checkpoint manifest not found: {manifest}; using the best model only.",
                RuntimeWarning,
            )
        else:
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid top-k checkpoint manifest '{manifest}': {exc}") from exc
            checkpoints = payload.get("checkpoints")
            if not isinstance(checkpoints, list):
                raise ValueError(f"Invalid top-k checkpoint manifest '{manifest}': checkpoints must be a list")
            for item in checkpoints:
                if not isinstance(item, dict) or not item.get("path"):
                    raise ValueError(f"Invalid checkpoint entry in '{manifest}': {item!r}")
                candidates.append(resolve_artifact_path(str(item["path"]), manifest))

    selected: list[Path] = []
    records: list[dict] = []
    seen_states: set[str] = set()
    missing: list[Path] = []
    for candidate in candidates:
        if not candidate.exists():
            missing.append(candidate)
            continue
        digest = sha256_file(candidate)
        state = model_state_key(candidate, digest)
        if state in seen_states:
            continue
        seen_states.add(state)
        selected.append(candidate)
        records.append({"name": candidate.name, "sha256": digest})
        if len(selected) >= requested:
            break

    if missing and strict:
        preview = ", ".join(str(path) for path in missing[:3])
        raise FileNotFoundError(f"Checkpoint manifest references missing model file(s): {preview}")
    if missing and not strict:
        preview = ", ".join(str(path) for path in missing[:3])
        warnings.warn(
            f"Checkpoint manifest references missing model file(s): {preview}; skipping them.",
            RuntimeWarning,
        )
    if strict and len(selected) < requested:
        raise RuntimeError(
            f"Requested {requested} unique model(s), but only {len(selected)} unique state(s) are available."
        )
    if not strict and len(selected) < requested:
        warnings.warn(
            f"Requested {requested} unique model(s), but only {len(selected)} are available; "
            "using the available unique states.",
            RuntimeWarning,
        )
    return selected, records


def _calibration_values(
    scale_payload: dict, temperature_payload: dict, num_classes: int
) -> tuple[np.ndarray | None, float | None]:
    for settings in (scale_payload, temperature_payload):
        if not isinstance(settings, dict) or not isinstance(settings.get("enabled"), bool):
            raise ValueError("Expected calibration settings with an enabled boolean.")
    scales = None
    if scale_payload["enabled"]:
        scales = np.asarray(scale_payload.get("scales", []), dtype=np.float32)
        if scales.shape != (num_classes,) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Invalid inference scales. Expected one finite positive value per class.")
    temperature = None
    if temperature_payload["enabled"]:
        temperature = float(temperature_payload.get("temperature", float("nan")))
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid temperature. Expected a finite positive value.")
    return scales, temperature


def load_bound_postprocessing(
    paths: dict[str, Path],
    protocol: dict,
    run_config: dict | None,
    *,
    num_classes: int,
    strict: bool,
    allow_legacy: bool,
    split_manifest_sha256: str | None = None,
) -> tuple[np.ndarray | None, float | None, str]:
    """Load post-processing only when it is bound to this inference protocol."""
    def reject(message: str, status: str, error_type: type[Exception] = RuntimeError):
        if strict:
            raise error_type(message)
        warnings.warn(f"{message} Post-processing is disabled.", RuntimeWarning, stacklevel=2)
        return None, None, status

    schema_version = int((run_config or {}).get("schema_version", 0))
    postprocessing_path = paths["postprocessing"]
    if schema_version >= 7 and not bool((run_config or {}).get("finalized", False)):
        message = (
            f"Run schema {schema_version} is not finalized. "
            "Run scripts/finalize_run.py before evaluation."
        )
        return reject(message, "disabled_unfinalized_run")

    if postprocessing_path.exists():
        try:
            raw = postprocessing_path.read_bytes()
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
        except (OSError, ValueError) as exc:
            return reject(
                f"Invalid post-processing artifact '{postprocessing_path}': {exc}",
                "disabled_invalid_artifact", ValueError,
            )
        expected = payload.get("protocol_fingerprint")
        actual = protocol.get("fingerprint")
        if not expected or expected != actual:
            message = (
                "Post-processing protocol mismatch: "
                f"artifact={expected or 'missing'} requested={actual or 'missing'}"
            )
            return reject(message, "disabled_protocol_mismatch")

        provenance = (run_config or {}).get("provenance", {})
        calibrated_split = payload.get("validation_split_manifest_sha256")
        for expected_split in (split_manifest_sha256, provenance.get("split_manifest_sha256")):
            if expected_split is not None and calibrated_split != expected_split:
                return reject(
                    "Post-processing validation split mismatch: "
                    f"artifact={calibrated_split or 'missing'} requested={expected_split}",
                    "disabled_validation_split_mismatch",
                )
        if payload.get("calibrated_on") != "validation":
            return reject(
                "Post-processing must declare calibrated_on='validation'.",
                "disabled_invalid_calibration_source",
            )
        if schema_version >= 7 or "postprocessing_sha256" in provenance:
            if provenance.get("postprocessing_sha256") != hashlib.sha256(raw).hexdigest():
                return reject(
                    "Post-processing SHA-256 mismatch or missing hash.",
                    "disabled_postprocessing_hash_mismatch",
                )
        try:
            scales, temperature = _calibration_values(
                payload.get("inference_scales", {}),
                payload.get("temperature_calibration", {}),
                num_classes,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            return reject(f"Invalid calibration in {postprocessing_path}: {exc}", "disabled_invalid_calibration", ValueError)
        return scales, temperature, "matched_finalized_protocol"

    if schema_version >= 7:
        message = f"Finalized post-processing artifact is missing: {postprocessing_path}."
        return reject(message, "disabled_missing_finalized_artifact", FileNotFoundError)
    if allow_legacy:
        warnings.warn(
            "Using unmatched legacy post-processing from a schema<=6 run. "
            "These values were not fitted on the exact final ensemble/TTA protocol.",
            RuntimeWarning,
        )
        def legacy_settings(path: Path) -> dict:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"enabled": False}

        try:
            scales, temperature = _calibration_values(
                legacy_settings(paths["inference_scales"]),
                legacy_settings(paths["temperature_calibration"]),
                num_classes,
            )
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            return reject(f"Invalid legacy calibration: {exc}", "disabled_invalid_calibration", ValueError)
        return scales, temperature, "legacy_unmatched_explicitly_allowed"
    if schema_version <= 6:
        warnings.warn(
            "Historical schema<=6 run detected; unmatched legacy post-processing is disabled. "
            "Use --allow-legacy-postprocessing only to reproduce historical output.",
            RuntimeWarning,
        )
    return None, None, "disabled_unmatched_legacy"


def select_calibration_steps(
    scales: np.ndarray | None,
    temperature: float | None,
    *,
    disable_scaling: bool,
    disable_temperature: bool,
) -> tuple[np.ndarray | None, float | None]:
    """A temperature fitted after class scaling is invalid if that scaling is removed."""
    if disable_scaling and scales is not None:
        return None, None
    return scales, None if disable_temperature else temperature


def tta_transform(images: Any, idx: int, *, tta_scheme: str = LEGACY_TTA_SCHEME):
    import tensorflow as tf

    scheme = resolve_tta_scheme(None, tta_scheme)
    if scheme == CURRENT_TTA_SCHEME:
        mode = int(idx)
        if mode < 0 or mode >= len(_UNIQUE_TTA_VIEWS):
            raise ValueError("dihedral_v2 transform index must be between 0 and 6")
        if mode == 0:
            return tf.image.flip_left_right(images)
        if mode == 1:
            return tf.image.flip_up_down(images)
        if mode == 2:
            return tf.image.rot90(images, k=2)
        if mode == 3:
            return tf.image.rot90(images, k=1)
        if mode == 4:
            return tf.image.rot90(images, k=3)
        if mode == 5:
            return tf.image.flip_left_right(tf.image.rot90(images, k=1))
        return tf.image.flip_up_down(tf.image.rot90(images, k=1))

    # Keep the historical duplicate 180-degree view for reproducible schema-1 runs.
    mode = int(idx) % 7
    if mode == 0:
        return tf.image.flip_left_right(images)
    if mode == 1:
        return tf.image.flip_up_down(images)
    if mode == 2:
        return tf.image.flip_left_right(tf.image.flip_up_down(images))
    if mode == 3:
        return tf.image.rot90(images, k=1)
    if mode == 4:
        return tf.image.rot90(images, k=2)
    if mode == 5:
        return tf.image.rot90(images, k=3)
    return tf.image.flip_left_right(tf.image.rot90(images, k=1))


def predict_with_tta(
    model: Any, dataset: Any, tta_rounds: int, *, tta_scheme: str = LEGACY_TTA_SCHEME
) -> np.ndarray:
    import tensorflow as tf

    extra_rounds = len(tta_view_names(tta_rounds, tta_scheme=tta_scheme)) - 1
    is_multimodal = isinstance(dataset.element_spec[0], dict)
    probability_sum = np.asarray(model.predict(dataset, verbose=0), dtype=np.float32)
    for round_idx in range(extra_rounds):
        if is_multimodal:
            augmented = dataset.map(
                lambda inputs, labels, idx=round_idx: (
                    {"image": tta_transform(inputs["image"], idx, tta_scheme=tta_scheme), "meta": inputs["meta"]},
                    labels,
                ),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        else:
            augmented = dataset.map(
                lambda images, labels, idx=round_idx: (tta_transform(images, idx, tta_scheme=tta_scheme), labels),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        probability_sum += np.asarray(model.predict(augmented, verbose=0), dtype=np.float32)
    return probability_sum / float(extra_rounds + 1)


def predict_ensemble(
    model_paths: list[Path],
    dataset: Any,
    *,
    tta_rounds: int,
    preloaded_model: Any | None = None,
    tta_scheme: str = LEGACY_TTA_SCHEME,
) -> np.ndarray:
    import tensorflow as tf

    if not model_paths:
        raise ValueError("model_paths must contain at least one model")
    probability_sum = None
    first_path = Path(model_paths[0]).resolve()
    for path in model_paths:
        target = Path(path).resolve()
        model = preloaded_model if preloaded_model is not None and target == first_path else tf.keras.models.load_model(target, compile=False)
        current = predict_with_tta(
            model, dataset, tta_rounds=tta_rounds, tta_scheme=tta_scheme
        ).astype(np.float32)
        probability_sum = current if probability_sum is None else probability_sum + current
        if model is not preloaded_model:
            del model
    return probability_sum / float(len(model_paths))


def make_inference_protocol(
    *,
    model_records: list[dict],
    tta_rounds: int,
    image_size: int,
    resize_mode: str,
    use_tabular: bool,
    class_to_index: dict[str, int],
    tabular_preprocessor_sha256: str | None,
    tta_scheme: str = LEGACY_TTA_SCHEME,
) -> dict:
    views = tta_view_names(tta_rounds, tta_scheme=tta_scheme)
    versioned_tta = (
        {"tta_scheme": tta_scheme, "tta_views": views}
        if tta_scheme != LEGACY_TTA_SCHEME else {}
    )
    return build_inference_protocol(
        model_records=model_records,
        tta_rounds=tta_rounds,
        image_size=image_size,
        resize_mode=resize_mode,
        use_tabular=use_tabular,
        class_to_index=class_to_index,
        tabular_preprocessor_sha256=tabular_preprocessor_sha256,
        **versioned_tta,
    )
