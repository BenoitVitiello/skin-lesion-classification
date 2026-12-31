"""TensorFlow-independent tabular preprocessing for multimodal models."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_tabular_preprocessor(train_frame: pd.DataFrame) -> dict:
    """Fit age normalization and categorical vocabularies on training rows only."""
    age_mean = float(train_frame["age"].mean())
    age_std = float(train_frame["age"].std())
    if not np.isfinite(age_mean):
        raise ValueError("Cannot fit tabular preprocessing without a finite training age.")
    if not np.isfinite(age_std) or age_std < 1e-6:
        age_std = 1.0

    sex_vocab = sorted(
        str(value) for value in train_frame["sex"].fillna("unknown").unique().tolist()
    )
    localization_vocab = sorted(
        str(value)
        for value in train_frame["localization"].fillna("unknown").unique().tolist()
    )
    if "unknown" not in sex_vocab:
        sex_vocab.append("unknown")
    if "unknown" not in localization_vocab:
        localization_vocab.append("unknown")

    return {
        "age_mean": age_mean,
        "age_std": age_std,
        "sex_vocab": sex_vocab,
        "localization_vocab": localization_vocab,
    }


def encode_tabular_features(frame: pd.DataFrame, preprocessor: dict) -> np.ndarray:
    """Apply a previously fitted training-only preprocessor to arbitrary rows."""
    sex_vocab = list(preprocessor["sex_vocab"])
    localization_vocab = list(preprocessor["localization_vocab"])
    if "unknown" not in sex_vocab or "unknown" not in localization_vocab:
        raise ValueError("Tabular vocabularies must include an 'unknown' category.")

    age_mean = float(preprocessor["age_mean"])
    age_std = float(preprocessor["age_std"])
    if not np.isfinite(age_mean) or not np.isfinite(age_std) or age_std <= 0:
        raise ValueError("Tabular age normalization statistics are invalid.")

    sex_to_idx = {value: idx for idx, value in enumerate(sex_vocab)}
    localization_to_idx = {
        value: idx for idx, value in enumerate(localization_vocab)
    }
    encoded = np.zeros(
        (len(frame), 1 + len(sex_vocab) + len(localization_vocab)),
        dtype=np.float32,
    )

    ages = frame["age"].fillna(age_mean).astype(np.float32).to_numpy()
    encoded[:, 0] = (ages - age_mean) / age_std
    sex_values = frame["sex"].fillna("unknown").astype(str).to_numpy()
    localization_values = (
        frame["localization"].fillna("unknown").astype(str).to_numpy()
    )
    sex_unknown = sex_to_idx["unknown"]
    localization_unknown = localization_to_idx["unknown"]

    for row_index in range(len(frame)):
        sex_position = sex_to_idx.get(sex_values[row_index], sex_unknown)
        localization_position = localization_to_idx.get(
            localization_values[row_index], localization_unknown
        )
        encoded[row_index, 1 + sex_position] = 1.0
        encoded[
            row_index,
            1 + len(sex_vocab) + localization_position,
        ] = 1.0
    return encoded
