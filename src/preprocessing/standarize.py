"""Prepare the 2019-2025 model table and standardized feature dataset."""
# the output of this script is model_ready.csv and model_table.csv
# model_table.csv — unscaled, log-transformed table
# model_ready.csv — standardized and processed table
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "master-data.csv"
MODEL_TABLE_FILE = PROCESSED_DIR / "model_table.csv"
MODEL_READY_FILE = PROCESSED_DIR / "model_ready.csv"
SCALERS_FILE = PROCESSED_DIR / "scalers.csv"

START_YEAR = 2019
END_TRAIN_YEAR = 2022
END_YEAR = 2025
EXPECTED_LAKES = 494
MONTHS_PER_LAKE = 84
EXPECTED_ROWS = EXPECTED_LAKES * MONTHS_PER_LAKE

WEATHER_FEATURES = [
    "GPM_Precipitation_mm",
    "ERA5_temp_C",
    "LST_mean_C",
]
SATELLITE_FEATURES = [
    "S2_NDWI_mean",
    "S2_water_area_km2",
    "VV_mean",
    "VH_mean",
]
FEATURES = WEATHER_FEATURES + SATELLITE_FEATURES
OUTPUT_COLUMNS = [
    "GL_ID",
    "date",
    "year",
    "s1_observed",
    "s2_observed",
    *FEATURES,
]
LOG1P_FEATURES = [
    "S2_water_area_km2",
    "GPM_Precipitation_mm",
]


def interpolate_short_internal_gaps(values: pd.Series) -> pd.Series:
    """Interpolate only fully bounded NaN runs of one or two rows."""

    result = values.to_numpy(dtype=float, copy=True)
    position = 0

    while position < len(result):
        if not np.isnan(result[position]):
            position += 1
            continue

        gap_start = position
        while position < len(result) and np.isnan(result[position]):
            position += 1
        gap_end = position
        gap_length = gap_end - gap_start

        if (
            gap_length in (1, 2)
            and gap_start > 0
            and gap_end < len(result)
            and not np.isnan(result[gap_start - 1])
            and not np.isnan(result[gap_end])
        ):
            left_value = result[gap_start - 1]
            right_value = result[gap_end]
            for offset in range(1, gap_length + 1):
                fraction = offset / (gap_length + 1)
                result[gap_start + offset - 1] = (
                    left_value + fraction * (right_value - left_value)
                )

    return pd.Series(result, index=values.index, name=values.name)


def ensure_outputs_do_not_exist() -> None:
    """Refuse to overwrite any requested output file."""

    existing = [
        path
        for path in [MODEL_TABLE_FILE, MODEL_READY_FILE, SCALERS_FILE]
        if path.exists()
    ]
    if existing:
        paths = "\n".join(str(path) for path in existing)
        raise FileExistsError(
            "Refusing to overwrite existing output file(s):\n" + paths
        )


def validate_input(df: pd.DataFrame) -> pd.Series:
    required_columns = [
        "GL_ID",
        "date",
        "year",
        "VV_mean",
        "S2_NDWI_mean",
        "S2_water_area_km2",
        "GPM_Precipitation_mm",
        "ERA5_temp_C",
        "VH_mean",
    ]
    if "LST_mean_C" not in df.columns:
        required_columns.extend(["LST_Day_C", "LST_Night_C"])
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Input is missing required columns: {missing_columns}")

    if df["GL_ID"].isna().any() or df["GL_ID"].str.strip().eq("").any():
        raise ValueError("Input contains a missing or empty GL_ID.")

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("Input contains invalid dates.")

    years = pd.to_numeric(df["year"], errors="coerce")
    if years.isna().any() or not years.between(START_YEAR, END_YEAR).all():
        raise ValueError(f"Input years must all be {START_YEAR}-{END_YEAR}.")

    if not parsed_dates.dt.year.eq(years).all():
        raise ValueError("Some date values do not match their year column.")

    if df.duplicated(["GL_ID", "date"]).any():
        raise ValueError("Input contains duplicate (GL_ID, date) rows.")

    lake_count = int(df["GL_ID"].nunique())
    if lake_count != EXPECTED_LAKES or len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows for {EXPECTED_LAKES} lakes; "
            f"found {len(df):,} rows for {lake_count} lakes."
        )

    row_counts = df.groupby("GL_ID").size()
    if not row_counts.eq(MONTHS_PER_LAKE).all():
        raise ValueError(
            f"Every lake must have {MONTHS_PER_LAKE} monthly rows."
        )

    expected_periods = pd.period_range(
        f"{START_YEAR}-01",
        f"{END_YEAR}-12",
        freq="M",
    )
    expected_period_set = set(expected_periods)
    actual_periods = parsed_dates.dt.to_period("M")
    for lake_id, row_index in df.groupby("GL_ID", sort=False).groups.items():
        periods = set(actual_periods.loc[row_index])
        if periods != expected_period_set:
            raise ValueError(
                f"{lake_id} does not contain every month from "
                f"{START_YEAR}-01 through {END_YEAR}-12."
            )

    return parsed_dates


def main() -> None:
    ensure_outputs_do_not_exist()
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    source = pd.read_csv(INPUT_FILE, dtype={"GL_ID": "string"})
    parsed_dates = validate_input(source)

    source = source.copy()
    source["_sort_date"] = parsed_dates
    source = (
        source.sort_values(["GL_ID", "_sort_date"])
        .drop(columns="_sort_date")
        .reset_index(drop=True)
    )

    if "LST_mean_C" not in source.columns:
        source["LST_mean_C"] = source[
            ["LST_Day_C", "LST_Night_C"]
        ].mean(axis=1)

    if "s1_observed" not in source.columns:
        source["s1_observed"] = source["VV_mean"].notna().astype("int8")
    if "s2_observed" not in source.columns:
        source["s2_observed"] = source["S2_NDWI_mean"].notna().astype("int8")

    for flag in ["s1_observed", "s2_observed"]:
        if source[flag].isna().any() or not source[flag].isin([0, 1]).all():
            raise ValueError(f"{flag} must contain only non-null 0/1 values.")

    for feature in LOG1P_FEATURES:
        values = pd.to_numeric(source[feature], errors="coerce")
        if values.dropna().lt(0).any():
            raise ValueError(
                f"{feature} contains negative values and cannot use log1p."
            )
        # Inspection confirmed these input values match the raw updated master.
        source[feature] = np.log1p(values)

    model_table = source[OUTPUT_COLUMNS].copy()
    model_table["year"] = pd.to_numeric(
        model_table["year"], errors="raise"
    ).astype(int)

    original_s1_missing = model_table["VV_mean"].isna()
    original_s2_missing = model_table["S2_NDWI_mean"].isna()
    training_mask = model_table["year"].between(START_YEAR, END_TRAIN_YEAR)
    if not training_mask.any():
        raise ValueError("No rows found in training years 2019-2022.")

    standardized = model_table.copy()
    scaler_rows: List[Dict[str, object]] = []

    for feature in WEATHER_FEATURES:
        training_values = model_table.loc[training_mask, feature].dropna()
        if training_values.empty:
            raise ValueError(f"No training observations for {feature}.")

        mean = float(training_values.mean())
        scale = float(training_values.std(ddof=0))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid training standard deviation for {feature}.")

        standardized[feature] = (model_table[feature] - mean) / scale
        scaler_rows.append({
            "feature": feature,
            "scope": "global",
            "GL_ID": "",
            "mean": mean,
            "std": scale,
            "std_floor": np.nan,
            "training_observations": int(training_values.count()),
        })

    for feature in SATELLITE_FEATURES:
        overall_values = model_table.loc[training_mask, feature].dropna()
        if overall_values.empty:
            raise ValueError(f"No training observations for {feature}.")

        overall_std = float(overall_values.std(ddof=0))
        if not np.isfinite(overall_std) or overall_std <= 0:
            raise ValueError(
                f"Invalid overall training standard deviation for {feature}."
            )
        std_floor = 0.1 * overall_std

        for lake_id, lake_rows in model_table.groupby("GL_ID", sort=False):
            lake_training = lake_rows.loc[
                training_mask.loc[lake_rows.index], feature
            ].dropna()
            if lake_training.empty:
                raise ValueError(
                    f"No 2019-2022 training observations for {feature} "
                    f"at lake {lake_id}; cannot fit a per-lake scaler."
                )

            mean = float(lake_training.mean())
            lake_std = float(lake_training.std(ddof=0))
            scale = max(lake_std, std_floor) if np.isfinite(lake_std) else std_floor
            if scale <= 0:
                raise ValueError(
                    f"Invalid scale for {feature} at lake {lake_id}."
                )

            standardized.loc[lake_rows.index, feature] = (
                model_table.loc[lake_rows.index, feature] - mean
            ) / scale
            scaler_rows.append({
                "feature": feature,
                "scope": "per_lake",
                "GL_ID": lake_id,
                "mean": mean,
                "std": scale,
                "std_floor": std_floor,
                "training_observations": int(lake_training.count()),
            })

    print("Percentage of non-null standardized values with |z| > 5:")
    for feature in FEATURES:
        valid_values = standardized[feature].dropna()
        percentage = (
            float(valid_values.abs().gt(5).mean() * 100)
            if not valid_values.empty
            else 0.0
        )
        print(f"  {feature}: {percentage:.4f}%")

    standardized[FEATURES] = standardized[FEATURES].clip(-5, 5)

    for feature in SATELLITE_FEATURES:
        for _, lake_rows in standardized.groupby("GL_ID", sort=False):
            indices = lake_rows.index
            standardized.loc[indices, feature] = interpolate_short_internal_gaps(
                standardized.loc[indices, feature]
            )

    standardized[FEATURES] = standardized[FEATURES].fillna(0.0)

    if standardized.shape != (EXPECTED_ROWS, len(OUTPUT_COLUMNS)):
        raise ValueError(
            f"Unexpected model-ready shape: {standardized.shape}; expected "
            f"({EXPECTED_ROWS}, {len(OUTPUT_COLUMNS)})."
        )

    feature_nan_count = int(standardized[FEATURES].isna().sum().sum())
    if feature_nan_count != 0:
        raise ValueError(
            f"Model-ready features still contain {feature_nan_count} NaN values."
        )

    if not standardized["s1_observed"].equals(model_table["s1_observed"]):
        raise ValueError("s1_observed changed during preprocessing.")
    if not standardized["s2_observed"].equals(model_table["s2_observed"]):
        raise ValueError("s2_observed changed during preprocessing.")
    if not standardized.loc[original_s1_missing, "s1_observed"].eq(0).all():
        raise ValueError("s1_observed is not 0 for originally missing VV_mean.")
    if not standardized.loc[original_s2_missing, "s2_observed"].eq(0).all():
        raise ValueError(
            "s2_observed is not 0 for originally missing S2_NDWI_mean."
        )

    scaler_table = pd.DataFrame(scaler_rows)
    scaler_table = scaler_table[
        [
            "feature",
            "scope",
            "GL_ID",
            "mean",
            "std",
            "std_floor",
            "training_observations",
        ]
    ]

    model_table.to_csv(MODEL_TABLE_FILE, index=False)
    standardized.to_csv(MODEL_READY_FILE, index=False)
    scaler_table.to_csv(SCALERS_FILE, index=False)

    print("\nFinal checks:")
    print(f"  model_table shape: {model_table.shape}")
    print(f"  model_ready shape: {standardized.shape}")
    print(f"  feature NaN count: {feature_nan_count}")
    print(f"  s1_observed zeros at missing VV_mean: {int(original_s1_missing.sum())}")
    print(
        "  s2_observed zeros at missing S2_NDWI_mean: "
        f"{int(original_s2_missing.sum())}"
    )
    print(f"  scaler rows: {len(scaler_table):,}")
    print(f"\nSaved unscaled table: {MODEL_TABLE_FILE}")
    print(f"Saved standardized table: {MODEL_READY_FILE}")
    print(f"Saved scaler values: {SCALERS_FILE}")


if __name__ == "__main__":
    main()