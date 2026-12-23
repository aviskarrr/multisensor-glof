"""Compute masked, leave-one-year-out seasonal anomaly scores for each lake-month."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_READY_FILE = PROCESSED_DIR / "model_ready.csv"
MODEL_TABLE_FILE = PROCESSED_DIR / "model_table.csv"
SCORES_FILE = PROJECT_ROOT / "outputs" / "predictions" / "seasonal_scores.csv"
SUMMARY_FILE = PROJECT_ROOT / "outputs" / "tables" / "seasonal_lake_summary.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

FEATURE_FLAGS = {
    "S2_NDWI_mean": "s2_observed",
    "S2_water_area_km2": "s2_observed",
    "VV_mean": "s1_observed",
    "VH_mean": "s1_observed",
}
FEATURES = list(FEATURE_FLAGS)
TRAINING_YEARS = range(2019, 2023)
EXPECTED_ROWS = 41_496
EXPECTED_LAKES = 494
SELECTED_LAKES = (
    "GL083791E28641N",
    "GL083789E28642N",
    "GL083787E28641N",
)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the scaled scoring data and unscaled plotting data."""
    for path in (MODEL_READY_FILE, MODEL_TABLE_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    ready = pd.read_csv(MODEL_READY_FILE, dtype={"GL_ID": "string"})
    table = pd.read_csv(MODEL_TABLE_FILE, dtype={"GL_ID": "string"})
    required = {
        "GL_ID",
        "date",
        "year",
        "s1_observed",
        "s2_observed",
        *FEATURES,
    }
    for name, frame in (("model_ready.csv", ready), ("model_table.csv", table)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        frame["_parsed_date"] = pd.to_datetime(frame["date"], errors="raise")
        if frame.duplicated(["GL_ID", "_parsed_date"]).any():
            raise ValueError(f"{name} contains duplicate lake-month rows.")

    if len(ready) != EXPECTED_ROWS or ready["GL_ID"].nunique() != EXPECTED_LAKES:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows across {EXPECTED_LAKES} lakes; "
            f"found {len(ready):,} rows across {ready['GL_ID'].nunique()} lakes."
        )
    if len(table) != len(ready) or set(table["GL_ID"]) != set(ready["GL_ID"]):
        raise ValueError("model_table.csv does not match model_ready.csv lake rows.")

    ready = ready.sort_values(["GL_ID", "_parsed_date"]).reset_index(drop=True)
    table = table.sort_values(["GL_ID", "_parsed_date"]).reset_index(drop=True)
    if not ready[["GL_ID", "date"]].equals(table[["GL_ID", "date"]]):
        raise ValueError("model_table.csv lake-month rows do not match model_ready.csv.")

    for flag in ("s1_observed", "s2_observed"):
        if not ready[flag].isin((0, 1)).all():
            raise ValueError(f"{flag} must contain only 0 or 1.")
    for feature, flag in FEATURE_FLAGS.items():
        if ready.loc[ready[flag].eq(1), feature].isna().any():
            raise ValueError(f"{feature} is missing a value where {flag} is 1.")

    ready["_month"] = ready["_parsed_date"].dt.month
    ready["_year"] = ready["_parsed_date"].dt.year
    return ready, table


def calculate_scores(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build seasonal expectations, masked scores, and fallback diagnostics."""
    result = frame.copy()
    observed = {
        feature: result[flag].eq(1)
        for feature, flag in FEATURE_FLAGS.items()
    }
    squared_errors = np.full((len(result), len(FEATURES)), np.nan, dtype=float)
    fallback_masks = np.zeros((len(result), len(FEATURES)), dtype=bool)
    signed_differences: dict[str, np.ndarray] = {}

    training = result.loc[result["_year"].between(2019, 2022)]
    if training.empty:
        raise ValueError("No 2019-2022 training rows are available.")

    for feature_index, feature in enumerate(FEATURES):
        flag = FEATURE_FLAGS[feature]
        observed_values = training.loc[training[flag].eq(1)]
        if observed_values.empty:
            raise ValueError(f"No observed 2019-2022 training values for {feature}.")

        expectations = np.full(len(result), np.nan, dtype=float)
        for year in sorted(result["_year"].unique()):
            target_mask = result["_year"].eq(year)
            target = result.loc[target_mask]
            year_training = (
                training.loc[training["_year"].ne(year)]
                if year in TRAINING_YEARS
                else training
            )
            year_observed = year_training.loc[year_training[flag].eq(1)]
            monthly_means = year_observed.groupby(
                ["GL_ID", "_month"], sort=False
            )[feature].mean()
            lake_means = year_observed.groupby("GL_ID", sort=False)[feature].mean()
            keys = pd.MultiIndex.from_arrays(
                [target["GL_ID"], target["_month"]]
            )
            month_expected = monthly_means.reindex(keys).to_numpy(dtype=float)
            missing_month = np.isnan(month_expected)
            lake_expected = target["GL_ID"].map(lake_means).to_numpy(dtype=float)
            used_fallback = missing_month
            month_expected[used_fallback] = lake_expected[used_fallback]
            if np.isnan(month_expected).any():
                unresolved = target.loc[np.isnan(month_expected), "GL_ID"].unique()
                raise ValueError(
                    f"No observed reference for {feature} in scored year {year}: "
                    f"{unresolved.tolist()}"
                )
            expectations[target_mask.to_numpy()] = month_expected
            fallback_masks[target_mask.to_numpy(), feature_index] = used_fallback

        is_observed = observed[feature].to_numpy()
        differences = result[feature].to_numpy(dtype=float) - expectations
        squared_errors[is_observed, feature_index] = (
            differences[is_observed] ** 2
        )
        if feature in ("S2_NDWI_mean", "S2_water_area_km2"):
            signed_differences[feature] = np.where(is_observed, differences, np.nan)

    feature_count = np.column_stack(
        [mask.to_numpy(dtype=bool) for mask in observed.values()]
    ).sum(axis=1)
    error_sum = np.nansum(squared_errors, axis=1)
    scores = np.divide(
        error_sum,
        feature_count,
        out=np.full(len(result), np.nan, dtype=float),
        where=feature_count > 0,
    )

    score_rows = pd.DataFrame(
        {
            "GL_ID": result["GL_ID"],
            "date": result["date"],
            "score": scores,
            "signed_NDWI_difference": signed_differences["S2_NDWI_mean"],
            "signed_water_area_difference": signed_differences[
                "S2_water_area_km2"
            ],
            "s1_observed": result["s1_observed"],
            "s2_observed": result["s2_observed"],
            "n_features_used": feature_count,
            "_year": result["_year"],
            "_month": result["_month"],
        }
    )

    fallback_rows = []
    for feature_index, feature in enumerate(FEATURES):
        used = fallback_masks[:, feature_index]
        if not used.any():
            continue
        details = (
            result.loc[used, ["GL_ID", "_year", "_month"]]
            .groupby(["GL_ID", "_year", "_month"], sort=False)
            .size()
            .rename("fallback_rows")
            .reset_index()
        )
        details.insert(0, "feature", feature)
        fallback_rows.append(details)
    fallback_details = (
        pd.concat(fallback_rows, ignore_index=True)
        if fallback_rows
        else pd.DataFrame(columns=["feature", "GL_ID", "_year", "_month", "fallback_rows"])
    )
    return score_rows, fallback_details


def make_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Summarize seasonal scores and signed area changes per lake."""
    summary_rows = []
    for lake_id, lake_rows in scores.groupby("GL_ID", sort=True):
        valid = lake_rows.loc[lake_rows["score"].notna()]
        if valid.empty:
            max_score = np.nan
            max_month = pd.NA
        else:
            max_index = valid["score"].idxmax()
            max_score = float(valid.loc[max_index, "score"])
            max_month = valid.loc[max_index, "date"]
        recent = lake_rows["_year"].between(2024, 2025)
        historical = lake_rows["_year"].between(2019, 2022)
        summary_rows.append(
            {
                "GL_ID": lake_id,
                "mean_score": lake_rows["score"].mean(),
                "max_score": max_score,
                "max_score_month": max_month,
                "mean_score_2024_2025": lake_rows.loc[recent, "score"].mean(),
                "mean_score_2019_2022": lake_rows.loc[historical, "score"].mean(),
                "mean_signed_area_difference_2024_2025": lake_rows.loc[
                    recent, "signed_water_area_difference"
                ].mean(),
            }
        )
    return pd.DataFrame(summary_rows)


def plot_lakes(
    table: pd.DataFrame,
    lake_ids: list[str],
    title: str,
    output_file: Path,
) -> None:
    """Plot unscaled water area and NDWI for each lake in a 5-by-2 grid."""
    fig, axes = plt.subplots(5, 2, figsize=(16, 18), sharex=True)
    for axis, lake_id in zip(axes.flat, lake_ids):
        lake = table.loc[table["GL_ID"].eq(lake_id)]
        area_axis = axis.twinx()
        area_line = axis.plot(
            lake["_parsed_date"],
            lake["S2_NDWI_mean"],
            color="tab:blue",
            linewidth=1.1,
            label="NDWI",
        )
        water_line = area_axis.plot(
            lake["_parsed_date"],
            lake["S2_water_area_km2"],
            color="tab:green",
            linewidth=1.1,
            label="Water area (km²)",
        )
        axis.set_title(lake_id, fontsize=9)
        axis.grid(True, alpha=0.25)
        axis.tick_params(axis="x", labelrotation=35, labelsize=7)
        axis.tick_params(axis="y", labelsize=7, colors="tab:blue")
        area_axis.tick_params(axis="y", labelsize=7, colors="tab:green")
        axis.legend(area_line + water_line, ["NDWI", "Water area (km²)"], fontsize=7)

    for axis in axes.flat[len(lake_ids) :]:
        axis.set_visible(False)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_file, dpi=180)
    plt.close(fig)
    print(f"Saved plot: {output_file}")


def pairwise_correlations(table: pd.DataFrame, lake_ids: tuple[str, ...]) -> None:
    """Report pairwise time-series and month-to-month correlations for selected lakes."""
    features = ("S2_water_area_km2", "S2_NDWI_mean")
    values = table.pivot(index="_parsed_date", columns="GL_ID", values=list(features))
    print("\nSelected-lake pairwise correlations (unscaled, pairwise observed months):")
    for feature in features:
        print(f"\n{feature}:")
        level = values[feature]
        changes = level.diff()
        for left_index, left in enumerate(lake_ids):
            for right in lake_ids[left_index + 1 :]:
                level_pair = level[[left, right]].dropna()
                change_pair = changes[[left, right]].dropna()
                level_corr = level_pair[left].corr(level_pair[right])
                change_corr = change_pair[left].corr(change_pair[right])
                print(
                    f"  {left} vs {right}: level r={level_corr:.3f} "
                    f"(n={len(level_pair)}), monthly-change r={change_corr:.3f} "
                    f"(n={len(change_pair)})"
                )


def main() -> None:
    ready, table = load_data()
    scores, fallback_details = calculate_scores(ready)
    summary = make_summary(scores)

    score_output = scores.drop(columns=["_year", "_month"])
    SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    score_output.to_csv(SCORES_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)

    score_nan_count = int(score_output["score"].isna().sum())
    print(f"Rows: {len(score_output):,}; lakes: {score_output['GL_ID'].nunique()}")
    print(
        f"NaN scores: {score_nan_count}; a score is NaN only when no satellite "
        "features are observed for that month."
    )
    print(f"Fallback expectation cases: {len(fallback_details):,}")
    if not fallback_details.empty:
        print("Fallback cases by feature and scored year:")
        print(
            fallback_details.groupby(["feature", "_year"], sort=True)[
                "fallback_rows"
            ]
            .sum()
            .to_string()
        )
        print("Every fallback case (feature, lake, year, month, rows):")
        print(fallback_details.to_string(index=False))

    print("\nMean score by year:")
    print(scores.groupby("_year", sort=True)["score"].mean().to_string())
    print("\nMean score by calendar month:")
    print(scores.groupby("_month", sort=True)["score"].mean().to_string())

    overall_top = summary.nlargest(10, "mean_score")
    recent_top = summary.nlargest(10, "mean_score_2024_2025")
    print("\nTop 10 lakes by mean score:")
    print(overall_top[["GL_ID", "mean_score"]].to_string(index=False))
    print("\nTop 10 lakes by 2024-2025 mean score:")
    print(recent_top[["GL_ID", "mean_score_2024_2025"]].to_string(index=False))

    table_lakes = set(table["GL_ID"])
    selected_missing = set(SELECTED_LAKES) - table_lakes
    if selected_missing:
        raise ValueError(f"Selected lakes are missing from model_table.csv: {sorted(selected_missing)}")
    plot_lakes(
        table,
        overall_top["GL_ID"].tolist(),
        "Top 10 lakes by mean seasonal anomaly score",
        FIGURES_DIR / "seasonal_top10_overall_timeseries.png",
    )
    plot_lakes(
        table,
        recent_top["GL_ID"].tolist(),
        "Top 10 lakes by 2024-2025 mean seasonal anomaly score",
        FIGURES_DIR / "seasonal_top10_2024_2025_timeseries.png",
    )
    plot_lakes(
        table,
        list(SELECTED_LAKES),
        "Selected lakes: unscaled water area and NDWI",
        FIGURES_DIR / "seasonal_selected_lakes_timeseries.png",
    )
    pairwise_correlations(table, SELECTED_LAKES)
    print(f"\nSaved scores: {SCORES_FILE}")
    print(f"Saved lake summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
