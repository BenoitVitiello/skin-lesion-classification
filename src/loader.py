from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from src.config import CLASS_TO_INDEX, TEST_RATIO, TRAIN_RATIO, VAL_RATIO


IMAGE_FOLDERS = ("HAM10000_images_part_1", "HAM10000_images_part_2")


def _index_images(data_dir: Path) -> dict:
    image_index = {}
    for folder_name in IMAGE_FOLDERS:
        folder = data_dir / folder_name
        for image_path in sorted(folder.glob("*.jpg")):
            if image_path.stem in image_index:
                raise ValueError(f"Duplicate image ID in HAM10000 folders: {image_path.stem}")
            image_index[image_path.stem] = str(image_path)
    return image_index


def load_ham10000_metadata(
    data_dir: Path,
    max_dropped_fraction: float = 0.02,
) -> pd.DataFrame:
    """Load metadata and resolve every image_id to an on-disk JPG path.

    Raises when too many samples are dropped during path/lesion validation.
    """
    metadata_path = data_dir / "HAM10000_metadata.csv"
    df = pd.read_csv(metadata_path)
    raw_count = len(df)
    if df.empty or df["image_id"].isna().any() or not df["image_id"].is_unique:
        raise ValueError("HAM10000 metadata requires nonempty, unique image IDs.")

    df = df[df["dx"].isin(CLASS_TO_INDEX)].copy()
    df["label"] = df["dx"].map(CLASS_TO_INDEX).astype(int)

    image_index = _index_images(data_dir)
    df["image_path"] = df["image_id"].map(image_index)
    df = df.dropna(subset=["image_path", "lesion_id"]).copy()
    filtered_count = len(df)
    dropped = int(raw_count - filtered_count)
    dropped_fraction = (dropped / raw_count) if raw_count > 0 else 0.0
    if dropped > 0:
        print(
            "Metadata filtering: "
            f"raw={raw_count} kept={filtered_count} dropped={dropped} "
            f"({100.0 * dropped_fraction:.2f}%)"
        )
    if dropped_fraction > float(max_dropped_fraction):
        raise RuntimeError(
            "Too many metadata rows were dropped while resolving image paths/lesion ids: "
            f"{dropped}/{raw_count} ({100.0 * dropped_fraction:.2f}%). "
            f"Expected <= {100.0 * float(max_dropped_fraction):.2f}%."
        )

    # Keep raw tabular metadata. Statistics/imputation are fit on train split only.
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["sex"] = df["sex"].astype("string")
    df["localization"] = df["localization"].astype("string")

    keep_cols = [
        "image_id",
        "lesion_id",
        "dx",
        "label",
        "image_path",
        "age",
        "sex",
        "localization",
    ]
    if "dx_type" in df.columns:
        keep_cols.append("dx_type")
    # Some HAM10000 variants include a patient id field.
    if "patient_id" in df.columns:
        keep_cols.append("patient_id")
    return df[keep_cols].reset_index(drop=True)


def compute_split_integrity_report(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    frames = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }

    def _pair_overlap(sets: dict[str, set]) -> dict[str, int]:
        return {
            "train_val": int(len(sets["train"] & sets["val"])),
            "train_test": int(len(sets["train"] & sets["test"])),
            "val_test": int(len(sets["val"] & sets["test"])),
        }

    lesion_sets = {name: set(frame["lesion_id"].astype(str).tolist()) for name, frame in frames.items()}
    image_sets = {name: set(frame["image_id"].astype(str).tolist()) for name, frame in frames.items()}
    lesion_overlap = _pair_overlap(lesion_sets)
    image_overlap = _pair_overlap(image_sets)

    has_patient_id = all("patient_id" in frame.columns for frame in frames.values())
    if has_patient_id:
        patient_sets = {
            name: set(frame["patient_id"].dropna().astype(str).tolist())
            for name, frame in frames.items()
        }
        patient_overlap = _pair_overlap(patient_sets)
        patient_overlap_available = True
    else:
        patient_overlap = None
        patient_overlap_available = False

    leakage_detected = any(v > 0 for v in lesion_overlap.values()) or any(v > 0 for v in image_overlap.values())
    if patient_overlap is not None:
        leakage_detected = leakage_detected or any(v > 0 for v in patient_overlap.values())

    return {
        "lesion_overlap": lesion_overlap,
        "image_overlap": image_overlap,
        "patient_overlap_available": patient_overlap_available,
        "patient_overlap": patient_overlap,
        "leakage_detected": bool(leakage_detected),
    }


def resolve_split_group(df: pd.DataFrame, requested_group: str = "lesion") -> str:
    """Resolve the grouping column used to prevent leakage across splits."""
    requested_group = str(requested_group).lower()
    if requested_group not in {"auto", "lesion", "patient"}:
        raise ValueError("requested_group must be one of: auto, lesion, patient")

    has_patient = "patient_id" in df.columns and df["patient_id"].notna().any()
    if requested_group == "patient":
        if not has_patient:
            raise ValueError(
                "Patient-level split was requested, but metadata has no usable patient_id column. "
                "This cannot be inferred from HAM10000 lesion_id without risking a false claim."
            )
        return "patient_id"

    if requested_group == "auto" and has_patient:
        return "patient_id"

    return "lesion_id"


def split_by_group(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = 42,
    group_col: str = "lesion_id",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leak-free split on a group column with group-level stratification when possible."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}")
    if group_col not in df.columns:
        raise ValueError(f"Cannot split by missing column: {group_col}")
    if df[group_col].isna().any():
        raise ValueError(f"Cannot split by {group_col}: missing group ids are present.")

    group_df = (
        df.groupby(group_col, as_index=False)["label"]
        .agg(lambda values: int(values.mode().iloc[0]))
        .rename(columns={"label": "group_label"})
    )

    group_ids = group_df[group_col].to_numpy()
    group_labels = group_df["group_label"].to_numpy()

    try:
        outer = StratifiedShuffleSplit(
            n_splits=1,
            test_size=(1.0 - train_ratio),
            random_state=seed,
        )
        train_group_idx, temp_group_idx = next(outer.split(group_ids, group_labels))

        train_groups = set(group_ids[train_group_idx])
        temp_groups = group_ids[temp_group_idx]
        temp_labels = group_labels[temp_group_idx]

        val_relative = val_ratio / (val_ratio + test_ratio)
        inner = StratifiedShuffleSplit(
            n_splits=1,
            test_size=(1.0 - val_relative),
            random_state=seed,
        )
        val_group_idx, test_group_idx = next(inner.split(temp_groups, temp_labels))

        val_groups = set(temp_groups[val_group_idx])
        test_groups = set(temp_groups[test_group_idx])
    except ValueError:
        # Fallback to grouped split if stratification cannot satisfy rare classes.
        groups = df[group_col].to_numpy()
        outer = GroupShuffleSplit(n_splits=1, test_size=(1.0 - train_ratio), random_state=seed)
        train_idx, temp_idx = next(outer.split(df, groups=groups))

        train_part = df.iloc[train_idx].reset_index(drop=True)
        temp_part = df.iloc[temp_idx].reset_index(drop=True)

        val_relative = val_ratio / (val_ratio + test_ratio)
        inner = GroupShuffleSplit(n_splits=1, test_size=(1.0 - val_relative), random_state=seed)
        val_idx, test_idx = next(inner.split(temp_part, groups=temp_part[group_col].to_numpy()))

        train_groups = set(train_part[group_col])
        val_groups = set(temp_part.iloc[val_idx][group_col])
        test_groups = set(temp_part.iloc[test_idx][group_col])

    train_df = df[df[group_col].isin(train_groups)].reset_index(drop=True)
    val_df = df[df[group_col].isin(val_groups)].reset_index(drop=True)
    test_df = df[df[group_col].isin(test_groups)].reset_index(drop=True)

    integrity = compute_split_integrity_report(train_df, val_df, test_df)
    if group_col == "patient_id" and integrity["patient_overlap"] is not None:
        if any(v > 0 for v in integrity["patient_overlap"].values()):
            raise RuntimeError("Patient-level leakage detected in split.")
    if any(v > 0 for v in integrity["lesion_overlap"].values()):
        raise RuntimeError("Lesion-level leakage detected in split.")
    if any(v > 0 for v in integrity["image_overlap"].values()):
        raise RuntimeError("Image-level leakage detected in split.")

    return train_df, val_df, test_df


def split_by_lesion(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leak-free split on lesion_id with lesion-level stratification when possible."""
    return split_by_group(
        df=df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        group_col="lesion_id",
    )


def save_split_manifest(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_path: Path) -> None:
    split_df = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    split_df.to_csv(output_path, index=False)


def load_split_manifest(path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split_df = pd.read_csv(path)
    if set(split_df["split"].unique()) != {"train", "val", "test"}:
        raise ValueError("Split manifest must contain exactly the nonempty partitions train, val and test.")
    train_df = split_df[split_df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    return train_df, val_df, test_df
