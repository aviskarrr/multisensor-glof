from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
GIS_DIR = ROOT / "outputs" / "gis"
LSTM_PATH = ROOT / "data" / "processed" / "lstm_leakage_safe_lake_anomaly_summary.csv"
SEASONAL_PATH = ROOT / "data" / "processed" / "seasonal_baseline_lake_anomaly_summary.csv"
OUTPUT_PATH = GIS_DIR / "top20_lakes_comparison.csv"


def get_top20(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"GL_ID": "string"})
    required = {"GL_ID", "mean_anomaly_percentile"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    df["mean_anomaly_percentile"] = pd.to_numeric(
        df["mean_anomaly_percentile"], errors="raise"
    )
    if df["GL_ID"].isna().any() or df["mean_anomaly_percentile"].isna().any():
        raise ValueError(f"{path.name} contains missing IDs or mean percentiles")
    return (
        df.sort_values("mean_anomaly_percentile", ascending=False, kind="mergesort")
        .head(20)
        .reset_index(drop=True)
    )


def main() -> None:
    lstm = get_top20(LSTM_PATH)
    seasonal = get_top20(SEASONAL_PATH)
    lstm_ids = set(lstm["GL_ID"].astype(str))
    seasonal_ids = set(seasonal["GL_ID"].astype(str))

    comparison = pd.DataFrame(
        {
            "rank": range(1, 21),
            "lstm_GL_ID": lstm["GL_ID"].astype(str),
            "lstm_mean_pct": lstm["mean_anomaly_percentile"],
            "lstm_in_both": lstm["GL_ID"].astype(str).isin(seasonal_ids),
            "seasonal_GL_ID": seasonal["GL_ID"].astype(str),
            "seasonal_mean_pct": seasonal["mean_anomaly_percentile"],
            "seasonal_in_both": seasonal["GL_ID"].astype(str).isin(lstm_ids),
        }
    )

    comparison.to_csv(OUTPUT_PATH, index=False)
    print(f"Shared lakes in the two top-20 lists: {len(lstm_ids & seasonal_ids)}")
    print(f"Saved {len(comparison)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
