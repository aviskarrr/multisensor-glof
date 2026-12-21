"""Create per-lake 12-month training and 2023 validation windows."""

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "model_ready.csv"
OUTPUT_FILE = PROCESSED_DIR / "windows.npz"

WINDOW_LENGTH = 12
EXPECTED_LAKES = 494
EXPECTED_ROWS = 41_496
EXPECTED_TRAIN_WINDOWS = 18_278

FEATURES = [
    "S2_NDWI_mean",
    "S2_water_area_km2",
    "VV_mean",
    "VH_mean",
    "GPM_Precipitation_mm",
    "ERA5_temp_C",
    "LST_mean_C",
]
INPUT_FLAGS = ["s1_observed", "s2_observed"]
INPUT_COLUMNS = FEATURES + INPUT_FLAGS
KEY_COLUMNS = ["GL_ID", "date", "year"]


def build_mask(flags: np.ndarray) -> np.ndarray:
    """Build target masks in the same feature order as FEATURES."""

    mask = np.ones((WINDOW_LENGTH, len(FEATURES)), dtype=np.float32)
    s1_observed = flags[:, 0]
    s2_observed = flags[:, 1]

    mask[:, 0] = s2_observed
    mask[:, 1] = s2_observed
    mask[:, 2] = s1_observed
    mask[:, 3] = s1_observed
    return mask


def window_arrays(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = rows[FEATURES].to_numpy(dtype=np.float32)
    flags = rows[INPUT_FLAGS].to_numpy(dtype=np.float32)
    inputs = np.concatenate([features, flags], axis=1)
    targets = features.copy()
    mask = build_mask(flags)
    return inputs, targets, mask


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Model-ready input not found: {INPUT_FILE}")
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing window file: {OUTPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE, dtype={"GL_ID": "string"})
    required_columns = KEY_COLUMNS + INPUT_COLUMNS
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Input is missing required columns: {missing_columns}")

    if len(df) != EXPECTED_ROWS or df["GL_ID"].nunique() != EXPECTED_LAKES:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows and {EXPECTED_LAKES} lakes; "
            f"found {len(df):,} rows and {df['GL_ID'].nunique()} lakes."
        )
    if df.duplicated(["GL_ID", "date"]).any():
        raise ValueError("Input contains duplicate lake-month rows.")
    if df[FEATURES + INPUT_FLAGS].isna().any().any():
        raise ValueError("Input features or observation flags contain NaNs.")
    if not df[INPUT_FLAGS].isin([0, 1]).all().all():
        raise ValueError("Observation flags must contain only 0/1 values.")

    df["_parsed_date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["_parsed_date"].isna().any():
        raise ValueError("Input contains invalid dates.")
    df = (
        df.sort_values(["GL_ID", "_parsed_date"])
        .drop(columns="_parsed_date")
        .reset_index(drop=True)
    )

    expected_months = pd.period_range("2019-01", "2025-12", freq="M")
    expected_month_set = set(expected_months)
    for lake_id, lake_rows in df.groupby("GL_ID", sort=False):
        dates = pd.to_datetime(lake_rows["date"], errors="raise")
        if len(lake_rows) != 84 or set(dates.dt.to_period("M")) != expected_month_set:
            raise ValueError(
                f"{lake_id} must have one row for each month from 2019-01 "
                "through 2025-12."
            )

    train_inputs = []
    train_targets = []
    train_masks = []
    validation_inputs = []
    validation_targets = []
    validation_masks = []

    for lake_id, lake_rows in df.groupby("GL_ID", sort=False):
        train_rows = lake_rows.loc[lake_rows["year"].between(2019, 2022)]
        if len(train_rows) != 48:
            raise ValueError(
                f"{lake_id} has {len(train_rows)} training months; expected 48."
            )

        for start in range(len(train_rows) - WINDOW_LENGTH + 1):
            window = train_rows.iloc[start : start + WINDOW_LENGTH]
            inputs, targets, mask = window_arrays(window)
            train_inputs.append(inputs)
            train_targets.append(targets)
            train_masks.append(mask)

        validation_rows = lake_rows.loc[lake_rows["year"].eq(2023)]
        if len(validation_rows) != WINDOW_LENGTH:
            raise ValueError(
                f"{lake_id} has {len(validation_rows)} validation months for 2023; "
                f"expected {WINDOW_LENGTH}."
            )
        inputs, targets, mask = window_arrays(validation_rows)
        validation_inputs.append(inputs)
        validation_targets.append(targets)
        validation_masks.append(mask)

    X_train = np.stack(train_inputs)
    y_train = np.stack(train_targets)
    mask_train = np.stack(train_masks)
    X_val = np.stack(validation_inputs)
    y_val = np.stack(validation_targets)
    mask_val = np.stack(validation_masks)

    if X_train.shape != (EXPECTED_TRAIN_WINDOWS, WINDOW_LENGTH, 9):
        raise ValueError(f"Unexpected X_train shape: {X_train.shape}")
    if y_train.shape != (EXPECTED_TRAIN_WINDOWS, WINDOW_LENGTH, 7):
        raise ValueError(f"Unexpected y_train shape: {y_train.shape}")
    if mask_train.shape != (EXPECTED_TRAIN_WINDOWS, WINDOW_LENGTH, 7):
        raise ValueError(f"Unexpected mask_train shape: {mask_train.shape}")
    if X_val.shape != (EXPECTED_LAKES, WINDOW_LENGTH, 9):
        raise ValueError(f"Unexpected X_val shape: {X_val.shape}")
    if y_val.shape != (EXPECTED_LAKES, WINDOW_LENGTH, 7):
        raise ValueError(f"Unexpected y_val shape: {y_val.shape}")
    if mask_val.shape != (EXPECTED_LAKES, WINDOW_LENGTH, 7):
        raise ValueError(f"Unexpected mask_val shape: {mask_val.shape}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        X_train=X_train,
        y_train=y_train,
        mask_train=mask_train,
        X_val=X_val,
        y_val=y_val,
        mask_val=mask_val,
    )

    print(f"Saved windows: {OUTPUT_FILE}")
    print(f"Training inputs:   {X_train.shape}")
    print(f"Training targets:  {y_train.shape}")
    print(f"Training masks:    {mask_train.shape}")
    print(f"Validation inputs: {X_val.shape}")
    print(f"Validation targets:{y_val.shape}")
    print(f"Validation masks:  {mask_val.shape}")


if __name__ == "__main__":
    main()
