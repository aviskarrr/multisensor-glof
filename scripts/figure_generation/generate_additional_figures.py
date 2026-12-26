"""Generate evaluation figures using the verified leakage-safe LSTM baseline."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import shapefile
from scipy.stats import rankdata, spearmanr
import torch


SCRIPT_FILE = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_FILE.parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "lstm_ae_leakage_safe"
FINETUNING_DIR = PROJECT_ROOT / "outputs" / "experiments" / "lstm_ae_finetuning"
SOURCE_DIR = PROJECT_ROOT / "src" / "anomaly_detection"
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import run_experiment as baseline  # noqa: E402
import seasonal_score as seasonal_protocol  # noqa: E402
import synthetic_growth_test as growth_protocol  # noqa: E402
import synthetic_anomaly_test as point_protocol  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "additional"
CHECKPOINT_PATH = EXPERIMENT_DIR / "checkpoints" / "latent16_hidden48.pt"
BEST_CONFIG_PATH = EXPERIMENT_DIR / "best_config.json"
HISTORY_PATH = EXPERIMENT_DIR / "training_history.csv"
LSTM_SCORES_PATH = EXPERIMENT_DIR / "lstm_anomaly_scores.csv"
SEASONAL_SCORES_PATH = PROJECT_ROOT / "outputs" / "predictions" / "seasonal_scores.csv"
SYNTHETIC_PATH = EXPERIMENT_DIR / "synthetic_results.csv"
FINETUNING_SYNTHETIC_PATH = FINETUNING_DIR / "synthetic_results.csv"
FINETUNING_CONFIG_PATH = FINETUNING_DIR / "best_config.json"
FINETUNING_RANKING_PATH = FINETUNING_DIR / "ranked_candidates.csv"
MODEL_READY_PATH = PROJECT_ROOT / "data" / "processed" / "model_ready.csv"
MODEL_TABLE_PATH = PROJECT_ROOT / "data" / "processed" / "model_table.csv"
INVENTORY_PATH = PROJECT_ROOT / "data" / "inventory" / "final_glaciers_master.csv"
POLYGON_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Nepal_GlacialLake_2020"
    / "Nepal_glacial_lake_2020.shp"
)
REPORT_PATH = OUTPUT_DIR / "figure_generation_report.md"

FEATURES = [
    "S2_NDWI_mean",
    "S2_water_area_km2",
    "VV_mean",
    "VH_mean",
]
ALL_FEATURES = [
    "S2_NDWI_mean",
    "S2_water_area_km2",
    "VV_mean",
    "VH_mean",
    "GPM_Precipitation_mm",
    "ERA5_temp_C",
    "LST_mean_C",
]
FLAG_COLUMNS = ["s1_observed", "s2_observed"]
FIGURE_NAMES = [
    "lstm_selected_architecture",
    "lstm_training_validation_loss",
    "synthetic_anomaly_injection_patterns",
    "synthetic_auc_comparison",
    "spatial_anomaly_distribution",
    "lstm_seasonal_ranking_agreement",
    "seasonal_top_anomalous_lake_case_study",
]
SCENARIOS = [
    "point_anomaly",
    "sudden_persistent_step",
    "gradual_growth",
]
SCENARIO_LABELS = {
    "point_anomaly": "Point anomaly",
    "sudden_persistent_step": "Persistent step",
    "gradual_growth": "Gradual growth",
}
def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required figure input is missing: {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _markdown_table(frame: pd.DataFrame, float_format: str = ".4f") -> str:
    def render(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return format(float(value), float_format)
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(render(value) for value in row) + " |")
    return "\n".join(lines)


def _set_publication_style() -> None:
    from matplotlib import font_manager

    font_path = font_manager.findfont(
        "Times New Roman",
        fallback_to_default=False,
    )
    if "times" not in Path(font_path).name.lower():
        raise RuntimeError(
            f"Times New Roman resolved to an unexpected font file: {font_path}"
        )
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 14,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_figure(fig: plt.Figure, stem: str) -> None:
    for extension in ("pdf", "png"):
        path = OUTPUT_DIR / f"{stem}.{extension}"
        fig.savefig(path, bbox_inches="tight", dpi=300 if extension == "png" else None)
    plt.close(fig)


def _validate_output_files() -> list[str]:
    generated = []
    for stem in [*FIGURE_NAMES, "synthetic_gradual_auc_by_severity"]:
        for extension in ("pdf", "png"):
            path = OUTPUT_DIR / f"{stem}.{extension}"
            if extension == "png":
                with Image.open(path) as image:
                    image.verify()
            else:
                with path.open("rb") as stream:
                    if stream.read(5) != b"%PDF-":
                        raise ValueError(f"Invalid PDF output: {path}")
            generated.append(path.name)
    return generated


def _read_checkpoint_and_config() -> tuple[dict[str, Any], dict[str, Any]]:
    _require_file(BEST_CONFIG_PATH)
    _require_file(CHECKPOINT_PATH)
    experiment_config = json.loads(BEST_CONFIG_PATH.read_text(encoding="utf-8"))
    if experiment_config.get("selected_model") != "latent16_hidden48":
        raise ValueError(
            "Selected architecture metadata does not identify latent16_hidden48."
        )
    selected = experiment_config.get("selected_architecture", {})
    expected = {
        "name": "latent16_hidden48",
        "latent_size": 16,
        "hidden_size": 48,
        "dropout": 0.2,
        "learning_rate": 0.001,
        "optimizer": "Adam",
        "best_epoch": 31,
        "seed": 42,
    }
    for key, value in expected.items():
        if selected.get(key) != value:
            raise ValueError(
                f"Selected model configuration mismatch for {key}: "
                f"{selected.get(key)!r} != {value!r}"
            )
    expected_checkpoint = (EXPERIMENT_DIR / experiment_config["checkpoint"]).resolve()
    if expected_checkpoint != CHECKPOINT_PATH.resolve():
        raise ValueError(
            "The best-config checkpoint path differs from the required baseline path: "
            f"{expected_checkpoint}"
        )
    if FINETUNING_CONFIG_PATH.is_file():
        finetuning = json.loads(FINETUNING_CONFIG_PATH.read_text(encoding="utf-8"))
        selected_finetuned = finetuning.get("selected_candidate")
        if selected_finetuned and selected_finetuned.endswith("_huber"):
            raise ValueError(
                "Fine-tuning metadata unexpectedly selects Huber; recheck model "
                "selection before making figures."
            )
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    metadata = checkpoint.get("metadata", {})
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f"Checkpoint metadata mismatch for {key}: "
                f"{metadata.get(key)!r} != {value!r}"
            )
    model = baseline.LeakageSafeLSTMAutoencoder(
        hidden_size=48,
        latent_size=16,
        dropout=0.2,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if model.encoder.input_size != 9 or model.decoder.input_size != 16:
        raise ValueError("Checkpoint architecture dimensions do not match the diagram.")
    return checkpoint, experiment_config


def _verify_saved_history(metadata: dict[str, Any]) -> pd.DataFrame:
    _require_file(HISTORY_PATH)
    history = pd.read_csv(HISTORY_PATH)
    required = {"model", "epoch", "train_loss", "validation_loss"}
    if not required.issubset(history.columns):
        raise ValueError(f"Training history is missing columns: {sorted(required - set(history.columns))}")
    selected = history.loc[history["model"].eq("latent16_hidden48")].copy()
    if selected.empty or selected["epoch"].duplicated().any():
        raise ValueError("Selected-model training history is absent or duplicated.")
    selected = selected.sort_values("epoch").reset_index(drop=True)
    best_epoch = int(selected.loc[selected["validation_loss"].idxmin(), "epoch"])
    if best_epoch != int(metadata["best_epoch"]):
        raise ValueError(
            f"Training history best epoch {best_epoch} does not match checkpoint "
            f"epoch {metadata['best_epoch']}."
        )
    if not np.isclose(
        float(selected.loc[selected["epoch"].eq(best_epoch), "validation_loss"].iloc[0]),
        float(metadata["best_validation_loss"]),
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Saved validation loss at selected epoch differs from metadata.")
    return selected


def _verify_score_csv(
    checkpoint: dict[str, Any],
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _require_file(LSTM_SCORES_PATH)
    _require_file(SEASONAL_SCORES_PATH)
    lake_ids = sorted(frame["GL_ID"].astype(str).unique().tolist())
    model = baseline.LeakageSafeLSTMAutoencoder(
        hidden_size=48,
        latent_size=16,
        dropout=0.2,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    reproduced = baseline.generate_anomaly_scores(model, frame, lake_ids)
    saved = pd.read_csv(LSTM_SCORES_PATH, dtype={"GL_ID": "string"})
    key_columns = ["GL_ID", "date"]
    if not reproduced[key_columns].astype(str).equals(saved[key_columns].astype(str)):
        raise ValueError(
            "The existing LSTM score CSV keys do not match the selected baseline "
            "checkpoint's regenerated lake-month rows."
        )
    score_columns = [
        "lstm_satellite_score",
        "n_valid_features",
        *[f"{feature}_squared_error" for feature in FEATURES],
        *FLAG_COLUMNS,
    ]
    for column in score_columns:
        if column not in saved.columns:
            raise ValueError(f"Final LSTM score CSV is missing {column}.")
        np.testing.assert_allclose(
            reproduced[column].to_numpy(dtype=np.float64),
            saved[column].to_numpy(dtype=np.float64),
            rtol=0,
            atol=1e-7,
            equal_nan=True,
            err_msg=(
                "The score CSV differs from the selected leakage-safe baseline "
                f"checkpoint at {column}; stopping before figure generation."
            ),
        )
    if len(saved) != 41_496 or saved["GL_ID"].nunique() != 494:
        raise ValueError(
            "The final LSTM score CSV does not contain 41,496 rows for 494 lakes."
        )
    if saved.duplicated(key_columns).any():
        raise ValueError("The final LSTM score CSV has duplicate lake-month keys.")
    if not np.array_equal(saved["n_valid_features"].to_numpy(), saved[FLAG_COLUMNS[0]].to_numpy() * 2 + saved[FLAG_COLUMNS[1]].to_numpy() * 2):
        raise ValueError("LSTM feature counts do not agree with observation flags.")

    seasonal_saved = pd.read_csv(SEASONAL_SCORES_PATH, dtype={"GL_ID": "string"})
    if len(seasonal_saved) != 41_496 or seasonal_saved.duplicated(key_columns).any():
        raise ValueError("Seasonal score CSV has an unexpected row count or duplicate keys.")
    joined = saved.merge(
        seasonal_saved[
            ["GL_ID", "date", "score", "s1_observed", "s2_observed"]
        ],
        on=key_columns,
        how="inner",
        validate="one_to_one",
        suffixes=("_lstm", "_seasonal"),
    )
    if len(joined) != 41_496:
        raise ValueError(
            f"Expected 41,496 matched lake-month rows, found {len(joined)}."
        )
    for flag in FLAG_COLUMNS:
        if not np.array_equal(
            joined[f"{flag}_lstm"].to_numpy(dtype=int),
            joined[f"{flag}_seasonal"].to_numpy(dtype=int),
        ):
            raise ValueError(f"Score methods use different {flag} observation masks.")

    common, score_metrics = baseline.compare_score_methods(saved)
    all_period = score_metrics.loc[score_metrics["period"].eq("all_common_months")].iloc[0]
    if int(all_period["common_lake_months"]) != 41_496:
        raise ValueError("Existing ranking metrics do not use all common lake-months.")
    if not np.isclose(
        float(all_period["spearman_rho_raw_scores"]),
        0.5376237492970981,
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Recalculated score correlation differs from saved evaluation.")

    saved_metrics_path = EXPERIMENT_DIR / "score_comparison_metrics.csv"
    saved_metrics = pd.read_csv(saved_metrics_path)
    saved_all = saved_metrics.loc[
        saved_metrics["period"].eq("all_common_months")
    ].iloc[0]
    for column in (
        "common_lake_months",
        "top_5_percent_count",
        "top_5_percent_overlap",
    ):
        if int(all_period[column]) != int(saved_all[column]):
            raise ValueError(f"Saved score comparison disagrees on {column}.")
    if not np.isclose(
        float(all_period["top_5_percent_jaccard"]),
        float(saved_all["top_5_percent_jaccard"]),
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Saved top-5% Jaccard value does not reproduce.")
    return saved, common, score_metrics


def _verify_seasonal_scores(
    ready: pd.DataFrame,
    seasonal_saved: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _require_file(MODEL_TABLE_PATH)
    calculated, _ = seasonal_protocol.calculate_scores(ready)
    keys = ["GL_ID", "date"]
    calculated = calculated.drop(columns=["_year", "_month"])
    compared = calculated.merge(
        seasonal_saved,
        on=keys,
        how="inner",
        suffixes=("_recomputed", "_saved"),
        validate="one_to_one",
    )
    if len(compared) != 41_496:
        raise ValueError("Seasonal score recalculation did not match every lake-month.")
    for column in ("score", "signed_NDWI_difference", "signed_water_area_difference"):
        np.testing.assert_allclose(
            compared[f"{column}_recomputed"].to_numpy(dtype=float),
            compared[f"{column}_saved"].to_numpy(dtype=float),
            rtol=0,
            atol=1e-7,
            equal_nan=True,
            err_msg=f"Seasonal score recalculation differs in {column}.",
        )
    inventory = pd.read_csv(INVENTORY_PATH, dtype={"GL_ID": "string"})
    expected_columns = {"GL_ID", "Latitude", "Longitude"}
    if not expected_columns.issubset(inventory.columns):
        raise ValueError("The lake inventory lacks GL_ID or coordinate fields.")
    if inventory["GL_ID"].duplicated().any() or len(inventory) != 494:
        raise ValueError("The spatial inventory does not contain 494 unique GL_ID rows.")
    if inventory[["Latitude", "Longitude"]].isna().any().any():
        raise ValueError("Lake inventory contains missing coordinates.")
    if not np.isfinite(inventory[["Latitude", "Longitude"]].to_numpy(float)).all():
        raise ValueError("Lake inventory contains non-finite coordinates.")
    return compared, inventory


def _load_polygons(inventory: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _require_file(POLYGON_PATH)
    reader = shapefile.Reader(str(POLYGON_PATH))
    fields = {field.name for field in reader.fields[1:]}
    if not {"GLAKE_ID", "GL_Long", "GL_Lati"}.issubset(fields):
        raise ValueError(
            "The lake polygon shapefile lacks the verified GLAKE_ID join fields."
        )
    prj_path = POLYGON_PATH.with_suffix(".prj")
    _require_file(prj_path)
    prj_text = prj_path.read_text(encoding="utf-8", errors="replace")
    if "UTM_Zone_44N" not in prj_text and "UTM Zone 44N" not in prj_text:
        raise ValueError("Unexpected polygon CRS; do not plot without transformation.")
    transformer = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True)
    inventory_ids = set(inventory["GL_ID"].astype(str))
    polygon_rows = []
    polygon_ids = set()
    center_deltas = []
    inventory_centroids = inventory.set_index("GL_ID")[["Latitude", "Longitude"]]
    for shape_record in reader.iterShapeRecords():
        record = shape_record.record.as_dict()
        lake_id = str(record["GLAKE_ID"])
        if lake_id not in inventory_ids:
            continue
        shape = shape_record.shape
        points = np.asarray(shape.points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError(f"Invalid polygon coordinates for {lake_id}.")
        longitude, latitude = transformer.transform(points[:, 0], points[:, 1])
        transformed = np.column_stack([longitude, latitude])
        if not np.isfinite(transformed).all():
            raise ValueError(f"Polygon projection failed for {lake_id}.")
        inventory_row = inventory_centroids.loc[lake_id]
        center_deltas.append(
            math.hypot(
                float(record["GL_Long"]) - float(inventory_row["Longitude"]),
                float(record["GL_Lati"]) - float(inventory_row["Latitude"]),
            )
        )
        parts = list(shape.parts) + [len(transformed)]
        rings = [
            transformed[start:end]
            for start, end in zip(parts[:-1], parts[1:])
            if end - start >= 3
        ]
        polygon_rows.append({"GL_ID": lake_id, "rings": rings})
        polygon_ids.add(lake_id)
    if len(polygon_ids) != len(polygon_rows):
        raise ValueError("The study inventory has duplicate polygon IDs in the layer.")
    if center_deltas and max(center_deltas) > 0.2:
        raise ValueError(
            "Polygon centroid attributes are inconsistent with the inventory "
            f"coordinates (maximum delta {max(center_deltas):.3f} degrees)."
        )
    return polygon_rows, {
        "polygon_records_total": len(reader),
        "study_lakes_with_polygons": len(polygon_ids),
        "study_lakes_using_inventory_centroids": len(inventory_ids - polygon_ids),
        "polygon_source_crs": "WGS 84 / UTM zone 44N (EPSG:32644)",
        "map_crs": "WGS 84 (EPSG:4326)",
        "maximum_polygon_centroid_attribute_delta_degrees": (
            float(max(center_deltas)) if center_deltas else None
        ),
    }


def _seasonal_feature_contributions(
    ready: pd.DataFrame,
    saved_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Reconstruct observed-only seasonal feature errors and verify their sum."""
    frame = ready.copy()
    if "_year" not in frame:
        frame["_year"] = pd.to_datetime(frame["date"], errors="raise").dt.year
    if "_month" not in frame:
        frame["_month"] = pd.to_datetime(frame["date"], errors="raise").dt.month
    frame = frame.sort_values(["GL_ID", "date"]).reset_index(drop=True)
    if not frame[["GL_ID", "date"]].astype(str).equals(
        saved_scores[["GL_ID", "date"]].astype(str)
    ):
        raise ValueError(
            "Seasonal features and saved seasonal scores are not in identical "
            "GL_ID/date order."
        )
    training = frame.loc[frame["_year"].between(2019, 2022)]
    valid_counts = saved_scores["n_features_used"].to_numpy(dtype=float)
    contributions: dict[str, np.ndarray] = {}
    feature_flag = {
        "S2_NDWI_mean": "s2_observed",
        "S2_water_area_km2": "s2_observed",
        "VV_mean": "s1_observed",
        "VH_mean": "s1_observed",
    }
    for feature in FEATURES:
        flag = feature_flag[feature]
        expected = np.full(len(frame), np.nan, dtype=np.float64)
        for year in sorted(frame["_year"].unique()):
            target_mask = frame["_year"].eq(year)
            target = frame.loc[target_mask]
            year_training = (
                training.loc[training["_year"].ne(year)]
                if year in range(2019, 2023)
                else training
            )
            observed_training = year_training.loc[year_training[flag].eq(1)]
            monthly_means = observed_training.groupby(
                ["GL_ID", "_month"], sort=False
            )[feature].mean()
            lake_means = observed_training.groupby("GL_ID", sort=False)[feature].mean()
            keys = pd.MultiIndex.from_arrays([target["GL_ID"], target["_month"]])
            values = monthly_means.reindex(keys).to_numpy(dtype=float)
            missing_month = np.isnan(values)
            values[missing_month] = target["GL_ID"].map(lake_means).to_numpy(float)[
                missing_month
            ]
            if not np.isfinite(values).all():
                raise ValueError(f"Unable to reproduce seasonal reference for {feature}.")
            expected[target_mask.to_numpy()] = values
        observed = frame[flag].eq(1).to_numpy()
        residual = frame[feature].to_numpy(dtype=float) - expected
        if feature == "S2_NDWI_mean":
            saved_diff = saved_scores["signed_NDWI_difference"].to_numpy(float)
            np.testing.assert_allclose(
                residual[observed],
                saved_diff[observed],
                rtol=1e-6,
                atol=1e-7,
            )
            residual = saved_diff
        elif feature == "S2_water_area_km2":
            saved_diff = saved_scores["signed_water_area_difference"].to_numpy(float)
            np.testing.assert_allclose(
                residual[observed],
                saved_diff[observed],
                rtol=1e-6,
                atol=1e-7,
            )
            residual = saved_diff
        values = residual**2 / valid_counts
        contributions[feature] = np.where(observed, values, np.nan)
    frame_contributions = pd.DataFrame(contributions)
    component_total = frame_contributions.fillna(0).sum(axis=1).to_numpy(float)
    score_values = saved_scores["score"].to_numpy(float)
    np.testing.assert_allclose(
        component_total,
        score_values,
        rtol=0,
        atol=1e-6,
        err_msg="Seasonal feature contributions do not sum to the saved score.",
    )
    frame_contributions.insert(0, "date", frame["date"].to_numpy())
    frame_contributions.insert(0, "GL_ID", frame["GL_ID"].astype(str).to_numpy())
    return frame_contributions


def _ranked_lake_summary(
    common: pd.DataFrame,
    seasonal_scores: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    per_lake = (
        common.groupby("GL_ID", sort=True)
        .agg(
            lstm_mean_score=("lstm_satellite_score", "mean"),
            seasonal_mean_score=("score", "mean"),
            valid_common_months=("score", "count"),
        )
        .reset_index()
    )
    if len(per_lake) != 494 or per_lake["valid_common_months"].min() < 1:
        raise ValueError("Lake score summary is incomplete.")
    per_lake["lstm_percentile"] = rankdata(
        per_lake["lstm_mean_score"],
        method="average",
    ) / len(per_lake) * 100.0
    per_lake["seasonal_percentile"] = rankdata(
        per_lake["seasonal_mean_score"],
        method="average",
    ) / len(per_lake) * 100.0

    season = seasonal_scores.copy()
    season["date"] = pd.to_datetime(season["date"], errors="raise")
    season = season.sort_values(["GL_ID", "date"])
    valid = season.loc[season["score"].notna()].copy()
    if valid.empty:
        raise ValueError("No valid seasonal anomaly scores are available.")
    threshold = float(valid["score"].quantile(0.95))
    valid["above_global_95th_percentile"] = valid["score"].ge(threshold)
    persistence = (
        valid.groupby("GL_ID", sort=True)
        .agg(
            valid_months=("score", "count"),
            months_above_q95=("above_global_95th_percentile", "sum"),
            mean_seasonal_score=("score", "mean"),
        )
        .reset_index()
    )
    persistence["share_months_above_q95"] = (
        persistence["months_above_q95"] / persistence["valid_months"]
    )
    persistence = persistence.sort_values(
        ["share_months_above_q95", "mean_seasonal_score"],
        ascending=[False, False],
        kind="stable",
    ).reset_index(drop=True)
    selected_id = str(persistence.iloc[0]["GL_ID"])
    if int(persistence.iloc[0]["valid_months"]) != 84:
        raise ValueError(
            "Top seasonal case study has incomplete score coverage; assess coverage "
            "before selecting a lake."
        )
    return per_lake, {
        "lake_id": selected_id,
        "selection_rule": (
            "Highest share of valid lake-month scores at or above the global "
            "empirical 95th percentile; tie-break by mean seasonal score."
        ),
        "global_q95_threshold": threshold,
        "valid_months": int(persistence.iloc[0]["valid_months"]),
        "months_above_q95": int(persistence.iloc[0]["months_above_q95"]),
        "share_months_above_q95": float(
            persistence.iloc[0]["share_months_above_q95"]
        ),
        "mean_score": float(persistence.iloc[0]["mean_seasonal_score"]),
        "max_score": float(
            valid.loc[valid["GL_ID"].eq(selected_id), "score"].max()
        ),
        "ranking_table": persistence,
    }


def _draw_map_context(ax: plt.Axes, inventory: pd.DataFrame) -> None:
    ax.set_xlim(
        float(inventory["Longitude"].min()) - 0.25,
        float(inventory["Longitude"].max()) + 0.25,
    )
    ax.set_ylim(
        float(inventory["Latitude"].min()) - 0.18,
        float(inventory["Latitude"].max()) + 0.18,
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_aspect(1 / math.cos(math.radians(float(inventory["Latitude"].mean()))))
    ax.annotate(
        "N",
        xy=(0.94, 0.93),
        xytext=(0.94, 0.82),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": "black"},
        fontsize=11,
        fontweight="bold",
    )
    center_lat = float(inventory["Latitude"].mean())
    scale_km = 25
    scale_degrees = scale_km / (111.32 * math.cos(math.radians(center_lat)))
    x0 = 0.06
    y0 = 0.06
    x_limits = ax.get_xlim()
    y_limits = ax.get_ylim()
    x_start = x_limits[0] + x0 * (x_limits[1] - x_limits[0])
    x_end = x_start + scale_degrees
    y = y_limits[0] + y0 * (y_limits[1] - y_limits[0])
    ax.plot([x_start, x_end], [y, y], color="black", linewidth=2)
    ax.text(
        (x_start + x_end) / 2,
        y + 0.015 * (y_limits[1] - y_limits[0]),
        f"~{scale_km} km",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    ax.text(
        0.01,
        -0.19,
        "Lake locations from final_glaciers_master.csv; WGS 84 (EPSG:4326). "
        "District boundaries unavailable.",
        transform=ax.transAxes,
        fontsize=7.5,
        va="top",
    )


def _plot_lake_distribution(
    ax: plt.Axes,
    inventory: pd.DataFrame,
    lakes: pd.DataFrame,
    percentile_column: str,
    polygons: list[dict[str, Any]],
    selected_lake_id: str,
    title: str,
) -> None:
    lookup = lakes.set_index("GL_ID")[percentile_column]
    matched = {row["GL_ID"] for row in polygons}
    polygon_vertices = []
    polygon_values = []
    for lake in polygons:
        value = float(lookup.loc[lake["GL_ID"]])
        for ring in lake["rings"]:
            polygon_vertices.append(ring)
            polygon_values.append(value)
    if polygon_vertices:
        collection = PolyCollection(
            polygon_vertices,
            array=np.asarray(polygon_values),
            cmap="viridis",
            norm=Normalize(0, 100),
            edgecolors="white",
            linewidths=0.15,
            zorder=2,
        )
        ax.add_collection(collection)
    centroids = inventory.loc[~inventory["GL_ID"].isin(matched)].merge(
        lakes[["GL_ID", percentile_column]],
        on="GL_ID",
        how="inner",
        validate="one_to_one",
    )
    if not centroids.empty:
        points = ax.scatter(
            centroids["Longitude"],
            centroids["Latitude"],
            c=centroids[percentile_column],
            cmap="viridis",
            norm=Normalize(0, 100),
            s=12,
            edgecolors="white",
            linewidths=0.25,
            zorder=3,
        )
    else:
        points = collection
    selected = inventory.loc[inventory["GL_ID"].eq(selected_lake_id)]
    if len(selected) != 1:
        raise ValueError(f"Could not locate selected lake {selected_lake_id}.")
    ax.scatter(
        selected["Longitude"],
        selected["Latitude"],
        marker="*",
        s=90,
        c="#d62728",
        edgecolors="black",
        linewidths=0.6,
        zorder=5,
    )
    ax.annotate(
        selected_lake_id,
        xy=(float(selected["Longitude"].iloc[0]), float(selected["Latitude"].iloc[0])),
        xytext=(7, 7),
        textcoords="offset points",
        fontsize=7.5,
        color="#8b0000",
        fontweight="bold",
        zorder=6,
    )
    _draw_map_context(ax, inventory)
    ax.set_title(title)
    return points


def _generate_architecture_figure(metadata: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(15, 6.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    stages = [
        (0.25, 2.25, 1.75, 1.75, "Input sequence", "12 months × 9 channels\n7 features + 2 flags", "#e8f1fb"),
        (2.35, 2.25, 1.75, 1.75, "LSTM encoder", "1 layer\nhidden = 48", "#d8e8f5"),
        (4.45, 2.25, 1.55, 1.75, "Latent vector", "dimension = 16", "#e7e3f5"),
        (6.35, 2.25, 1.45, 1.75, "Dropout", "p = 0.2", "#f7ead2"),
        (8.15, 2.25, 1.65, 1.75, "Repeat", "12 time steps\n12 × 16", "#e7e3f5"),
        (10.15, 2.25, 1.75, 1.75, "LSTM decoder", "1 layer\nhidden = 48", "#d8e8f5"),
        (12.25, 2.25, 2.25, 1.75, "Reconstruction", "12 months × 7 features", "#e5f2e3"),
    ]
    centers = []
    for x, y, width, height, title, subtitle, color in stages:
        block = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=color,
            edgecolor="#38516c",
            linewidth=1.2,
        )
        ax.add_patch(block)
        ax.text(
            x + width / 2,
            y + height * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
        ax.text(
            x + width / 2,
            y + height * 0.34,
            subtitle,
            ha="center",
            va="center",
            fontsize=9,
        )
        centers.append((x, x + width, y + height / 2))
    for left, right in zip(centers[:-1], centers[1:]):
        ax.add_patch(
            FancyArrowPatch(
                (left[1] + 0.05, left[2]),
                (right[0] - 0.05, right[2]),
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=1.3,
                color="#38516c",
            )
        )
    ax.text(
        7.5,
        5.45,
        "Selected leakage-safe LSTM autoencoder (16/48)",
        ha="center",
        fontsize=15,
        fontweight="bold",
    )
    ax.text(
        7.5,
        4.95,
        "Adam, lr=0.001  |  masked MSE  |  best validation checkpoint: "
        f"epoch {metadata['best_epoch']}",
        ha="center",
        fontsize=10,
    )
    ax.text(
        7.5,
        1.20,
        "Input features: S2_NDWI_mean, S2_water_area_km2, VV_mean, VH_mean, "
        "GPM_Precipitation_mm, ERA5_temp_C, LST_mean_C",
        ha="center",
        fontsize=8.8,
    )
    ax.text(
        7.5,
        0.74,
        "Observation flags: s1_observed and s2_observed. "
        "The output reconstructs the 7 features (not the flags); invalid "
        "satellite targets are excluded by the feature masks.",
        ha="center",
        fontsize=8.8,
    )
    _save_figure(fig, FIGURE_NAMES[0])


def _generate_loss_figure(
    history: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    best_epoch = int(metadata["best_epoch"])
    best_row = history.loc[history["epoch"].eq(best_epoch)].iloc[0]
    fig, ax = plt.subplots(figsize=(8.7, 5.4))
    ax.plot(
        history["epoch"],
        history["train_loss"],
        color="#2878b5",
        linewidth=1.8,
        label="Training",
    )
    ax.plot(
        history["epoch"],
        history["validation_loss"],
        color="#d9534f",
        linewidth=1.8,
        label="Validation",
    )
    ax.scatter(
        [best_epoch],
        [best_row["validation_loss"]],
        marker="*",
        s=130,
        c="#d9534f",
        edgecolors="black",
        linewidths=0.5,
        zorder=4,
        label=f"Selected checkpoint (epoch {best_epoch})",
    )
    ax.axvline(best_epoch, color="#444444", linestyle="--", linewidth=1)
    ax.annotate(
        f"Best val loss = {float(best_row['validation_loss']):.4f}",
        xy=(best_epoch, best_row["validation_loss"]),
        xytext=(best_epoch + 1.5, best_row["validation_loss"] + 0.08),
        arrowprops={"arrowstyle": "->", "lw": 0.8},
        fontsize=9,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked reconstruction MSE")
    ax.set_title("Leakage-safe LSTM 16/48: training history")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    _save_figure(fig, FIGURE_NAMES[1])


def _step_example_assignments(masks: np.ndarray, seed: int = 42) -> list[dict[str, Any]]:
    """Mirror the persistent-step evaluator's seeded case-assignment procedure."""
    from itertools import product

    rng = np.random.default_rng(seed)
    cases = list(product(point_protocol.ANOMALY_TYPES, point_protocol.SIZES_SD))
    counts = np.full(len(cases), 5, dtype=int)
    counts[rng.choice(len(cases), size=4, replace=False)] += 1
    order = rng.permutation(len(cases))
    chosen: set[int] = set()
    assignments: list[dict[str, Any]] = []
    feature_pairs = {
        "water_jump": (0, 1),
        "water_drop": (0, 1),
        "vv_vh_shift": (2, 3),
    }
    for case_index in order:
        anomaly_type, severity = cases[case_index]
        pair = feature_pairs[anomaly_type]
        eligible_observations = (
            (masks[:, 6:12, pair[0]] == 1)
            & (masks[:, 6:12, pair[1]] == 1)
        ).any(axis=1)
        available = np.asarray(
            [i for i in np.flatnonzero(eligible_observations) if i not in chosen],
            dtype=int,
        )
        selected = rng.choice(available, size=int(counts[case_index]), replace=False)
        for lake_index in selected:
            direction = -1 if anomaly_type == "water_drop" else 1
            if anomaly_type == "vv_vh_shift":
                direction = int(rng.choice((-1, 1)))
            assignments.append(
                {
                    "lake_index": int(lake_index),
                    "anomaly_type": anomaly_type,
                    "size_sd": int(severity),
                    "direction": int(direction),
                }
            )
            chosen.add(int(lake_index))
    return assignments


def _make_synthetic_examples(
    windows: dict[str, np.ndarray],
    lake_ids: list[str],
    frame: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    sanitized_inputs, _ = baseline.sanitize_inputs(windows["X_val"])
    targets = windows["y_val"].astype(np.float32, copy=True)
    masks = windows["mask_val"].astype(np.float32, copy=False)
    targets[masks == 0] = 0.0
    stds = point_protocol.observed_training_stds(frame)

    point_assignments = point_protocol.choose_cases(
        np.random.default_rng(42),
        masks,
    )
    point_assignment = next(
        assignment
        for assignment in point_assignments
        if assignment["anomaly_type"] == "water_jump"
        and int(assignment["size_sd"]) == 2
    )
    point_inputs, point_targets = point_protocol.inject_anomalies(
        sanitized_inputs,
        targets,
        [point_assignment],
        stds,
    )
    point_index = int(point_assignment["lake_index"])

    step_assignment = next(
        assignment
        for assignment in _step_example_assignments(masks, seed=42)
        if assignment["anomaly_type"] == "water_jump"
        and int(assignment["size_sd"]) == 2
    )
    step_index = int(step_assignment["lake_index"])
    step_targets = targets.copy()
    step_feature_pair = (0, 1)
    step_months = []
    for month_index in range(6, 12):
        if masks[step_index, month_index, step_feature_pair[0]] != 1:
            continue
        step_months.append(month_index)
        for feature_index in step_feature_pair:
            feature = ALL_FEATURES[feature_index]
            delta = (
                int(step_assignment["direction"])
                * int(step_assignment["size_sd"])
                * stds[feature]
            )
            step_targets[step_index, month_index, feature_index] += delta

    growth_assignments = point_protocol.choose_cases(
        np.random.default_rng(42),
        masks,
    )
    growth_assignment = next(
        assignment
        for assignment in growth_assignments
        if assignment["anomaly_type"] == "water_jump"
        and int(assignment["size_sd"]) == 2
    )
    growth_inputs, growth_targets = growth_protocol.inject_growth(
        sanitized_inputs,
        targets,
        masks,
        [growth_assignment],
        stds,
    )
    growth_index = int(growth_assignment["lake_index"])
    growth_months = list(range(6, 12))
    if not step_months:
        raise ValueError("The selected persistent-step example has no observed months.")
    return {
        "point": {
            "lake_index": point_index,
            "GL_ID": lake_ids[point_index],
            "targets": point_targets,
            "affected_months": [int(point_assignment["month_index"])],
            "magnitude": "one-month +2 SD water jump",
        },
        "step": {
            "lake_index": step_index,
            "GL_ID": lake_ids[step_index],
            "targets": step_targets,
            "affected_months": step_months,
            "magnitude": "months 7-12; +2 SD water jump where observed",
        },
        "growth": {
            "lake_index": growth_index,
            "GL_ID": lake_ids[growth_index],
            "targets": growth_targets,
            "affected_months": growth_months,
            "magnitude": "six-month linear ramp from 0 to +2 SD",
            "inputs": growth_inputs,
        },
        "original_targets": targets,
        "masks": masks,
    }


def _generate_injection_figure(
    examples: dict[str, Any],
    months: pd.DatetimeIndex,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.4), sharex=True)
    columns = [
        ("point", "Point anomaly"),
        ("step", "Persistent step"),
        ("growth", "Gradual growth"),
    ]
    row_features = [
        (0, "S2_NDWI_mean (model-ready scale)"),
        (1, "S2_water_area_km2 (model-ready scale)"),
    ]
    legend_handles = None
    for column_index, (scenario, title) in enumerate(columns):
        example = examples[scenario]
        lake_index = int(example["lake_index"])
        for row_index, (feature_index, feature_label) in enumerate(row_features):
            ax = axes[row_index, column_index]
            mask = examples["masks"][lake_index, :, feature_index].astype(bool)
            actual = examples["original_targets"][lake_index, :, feature_index].copy()
            altered = example["targets"][lake_index, :, feature_index].copy()
            actual[~mask] = np.nan
            altered[~mask] = np.nan
            original_line, = ax.plot(
                months,
                actual,
                "o-",
                color="#4c78a8",
                linewidth=1.3,
                markersize=4,
                label="Original observed",
            )
            injected_line, = ax.plot(
                months,
                altered,
                "o-",
                color="#e45756",
                linewidth=1.4,
                markersize=4,
                label="Injected (observed only)",
            )
            for month_index in example["affected_months"]:
                ax.axvspan(
                    months[month_index] - pd.Timedelta(days=12),
                    months[month_index] + pd.Timedelta(days=12),
                    color="#f2cf5b",
                    alpha=0.23,
                    linewidth=0,
                )
            ax.set_title(
                title if row_index == 0 else "",
                fontsize=10,
                fontweight="bold" if row_index == 0 else "normal",
            )
            if column_index == 0:
                ax.set_ylabel(feature_label)
            if row_index == 1:
                ax.set_xlabel("2023 month")
            ax.grid(alpha=0.2)
            if row_index == 0 and column_index == 0:
                legend_handles = [original_line, injected_line]
            if row_index == 1:
                ax.text(
                    0.02,
                    0.03,
                    f"{example['GL_ID']}\n{example['magnitude']}",
                    transform=ax.transAxes,
                    fontsize=7.5,
                    va="bottom",
                )
    if legend_handles:
        fig.legend(
            legend_handles,
            ["Original observed", "Injected (observed only)"],
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.98),
        )
    fig.suptitle(
        "Reproducible synthetic perturbations on 2023 validation observations",
        y=1.02,
        fontsize=14,
    )
    fig.text(
        0.5,
        0.005,
        "Shaded months indicate injection context; missing Sentinel-2 targets are omitted. "
        "Patterns are synthetic evaluation scenarios, not observed GLOF events.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    _save_figure(fig, FIGURE_NAMES[2])


def _family_replica_values(
    data: pd.DataFrame,
    method_column: str,
    method: str,
    scenario: str,
    include_training_seed: bool,
) -> np.ndarray:
    subset = data.loc[
        data[method_column].eq(method)
        & data["scenario"].eq(scenario)
    ].copy()
    if subset.empty:
        raise ValueError(f"No {scenario} synthetic results found for {method}.")
    group_keys = ["seed"]
    if include_training_seed:
        group_keys.insert(0, "training_seed")
    return (
        subset.groupby(group_keys, dropna=False)["roc_auc"]
        .mean()
        .to_numpy(dtype=float)
    )


def _architecture_auc_table(raw: pd.DataFrame) -> pd.DataFrame:
    method_map = {
        "Selected 16/48 (seed 42)": "Corrected 16/48",
        "16/64 (seed 42)": "Corrected 16/64",
        "24/64 (seed 42)": "Corrected 24/64",
        "Seasonal baseline": "Seasonal baseline",
    }
    rows = []
    for label, method in method_map.items():
        for scenario in SCENARIOS:
            values = _family_replica_values(
                raw,
                "method",
                method,
                scenario,
                include_training_seed=False,
            )
            rows.append(
                {
                    "model": label,
                    "scenario": scenario,
                    "mean_auc": float(values.mean()),
                    "std_auc": float(values.std(ddof=1)),
                    "replicates": len(values),
                    "source": "leakage-safe architecture experiment; seed 42",
                }
            )
    return pd.DataFrame(rows)


def _finetuning_auc_table(raw: pd.DataFrame) -> pd.DataFrame:
    ranking = pd.read_csv(FINETUNING_RANKING_PATH)
    expected_huber = "lr0p001_drop0p2_latent16_huber"
    expected_baseline = "lr0p001_drop0p2_latent16_mse"
    selected = json.loads(FINETUNING_CONFIG_PATH.read_text(encoding="utf-8"))
    if selected.get("selected_candidate") != expected_baseline:
        raise ValueError(
            "Fine-tuning metadata no longer selects the baseline MSE candidate; "
            "check saved evaluation metadata before plotting."
        )
    if expected_huber not in set(ranking["candidate_id"].astype(str)):
        raise ValueError("Huber fine-tuning comparison is not present in candidate ranking.")
    available = set(raw["candidate_id"].dropna().astype(str))
    if not {expected_baseline, expected_huber}.issubset(available):
        raise ValueError("Baseline/HUBER fine-tuning synthetic results are incomplete.")
    rows = []
    labels = {
        expected_baseline: "Selected 16/48 masked MSE",
        expected_huber: "16/48 Huber (not selected)",
    }
    for candidate_id, label in labels.items():
        subset = raw.loc[
            raw["candidate_id"].eq(candidate_id)
            & raw["training_seed"].notna()
        ].copy()
        seeds = sorted(subset["training_seed"].astype(int).unique())
        if seeds != [42, 43, 44]:
            raise ValueError(
                f"Expected three final training seeds for {candidate_id}; got {seeds}."
            )
        for scenario in SCENARIOS:
            values = _family_replica_values(
                subset,
                "candidate_id",
                candidate_id,
                scenario,
                include_training_seed=True,
            )
            rows.append(
                {
                    "model": label,
                    "scenario": scenario,
                    "mean_auc": float(values.mean()),
                    "std_auc": float(values.std(ddof=1)),
                    "replicates": len(values),
                    "source": "fine-tuning experiment; 3 training seeds × 10 scenario seeds",
                }
            )
    seasonal = raw.loc[raw["candidate_id"].eq("seasonal_naive")].drop_duplicates(
        subset=["scenario", "anomaly_type", "severity_sd", "replicate", "seed"]
    )
    for scenario in SCENARIOS:
        values = _family_replica_values(
            seasonal,
            "candidate_id",
            "seasonal_naive",
            scenario,
            include_training_seed=False,
        )
        rows.append(
            {
                "model": "Seasonal baseline",
                "scenario": scenario,
                "mean_auc": float(values.mean()),
                "std_auc": float(values.std(ddof=1)),
                "replicates": len(values),
                "source": "fine-tuning experiment; 10 scenario seeds",
            }
        )
    return pd.DataFrame(rows)


def _generate_auc_figure(
    architecture_table: pd.DataFrame,
    finetuning_table: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw={"width_ratios": [1, 1]})
    panels = [
        (
            axes[0],
            architecture_table,
            "Leakage-safe architecture comparison\n(one training seed per LSTM)",
        ),
        (
            axes[1],
            finetuning_table,
            "Selected baseline vs Huber fine-tuning\n(three training seeds per LSTM)",
        ),
    ]
    image = None
    for ax, table, title in panels:
        matrix = table.pivot(index="model", columns="scenario", values="mean_auc")
        matrix = matrix.reindex(columns=SCENARIOS)
        image = ax.imshow(
            matrix.to_numpy(dtype=float),
            cmap="viridis",
            vmin=0.5,
            vmax=1.0,
            aspect="auto",
        )
        ax.set_xticks(range(len(SCENARIOS)))
        ax.set_xticklabels([SCENARIO_LABELS[value] for value in SCENARIOS], rotation=22, ha="right")
        ax.set_yticks(range(len(matrix.index)))
        ax.set_yticklabels(matrix.index)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Synthetic evaluation scenario")
        for row_index, model_name in enumerate(matrix.index):
            for column_index, scenario in enumerate(SCENARIOS):
                summary = table.loc[
                    table["model"].eq(model_name)
                    & table["scenario"].eq(scenario)
                ].iloc[0]
                ax.text(
                    column_index,
                    row_index,
                    f"{summary['mean_auc']:.3f}\n±{summary['std_auc']:.3f}",
                    ha="center",
                    va="center",
                    color="white" if summary["mean_auc"] < 0.73 else "black",
                    fontsize=8,
                )
    if image is not None:
        fig.subplots_adjust(left=0.15, right=0.87, bottom=0.22, top=0.84, wspace=0.48)
        colorbar = fig.colorbar(
            image,
            cax=fig.add_axes((0.9, 0.25, 0.018, 0.5)),
        )
        colorbar.set_label("Mean ROC-AUC (colour; cell text: mean ± SD)")
    fig.suptitle(
        "Synthetic anomaly evaluation on 2023 validation data (exploratory)",
        fontsize=14,
    )
    fig.text(
        0.5,
        0.01,
        "Left: original leakage-safe architecture experiment (10 scenario seeds). "
        "Right: fine-tuning results (10 scenario seeds; LSTM mean pools three "
        "training seeds). Seasonal baseline has no training-seed variation.",
        ha="center",
        fontsize=8.5,
    )
    _save_figure(fig, FIGURE_NAMES[3])


def _severity_summary(data: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        data.groupby(["model", "severity_sd", "replicate_key"], dropna=False)
        ["roc_auc"]
        .mean()
        .reset_index()
    )
    return (
        grouped.groupby(["model", "severity_sd"])["roc_auc"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )


def _generate_gradual_severity_figure(
    architecture_raw: pd.DataFrame,
    finetuning_raw: pd.DataFrame,
) -> None:
    arch = architecture_raw.loc[
        architecture_raw["scenario"].eq("gradual_growth")
    ].copy()
    arch = arch.loc[
        arch["method"].isin(
            [
                "Corrected 16/48",
                "Corrected 16/64",
                "Corrected 24/64",
                "Seasonal baseline",
            ]
        )
    ]
    arch["model"] = arch["method"]
    arch["replicate_key"] = arch["seed"].astype(str)

    fine = finetuning_raw.loc[
        finetuning_raw["scenario"].eq("gradual_growth")
    ].copy()
    fine = fine.loc[
        fine["candidate_id"].isin(
            [
                "lr0p001_drop0p2_latent16_mse",
                "lr0p001_drop0p2_latent16_huber",
                "seasonal_naive",
            ]
        )
    ]
    fine["model"] = fine["candidate_id"].map(
        {
            "lr0p001_drop0p2_latent16_mse": "Selected 16/48 MSE (3 seeds)",
            "lr0p001_drop0p2_latent16_huber": "16/48 Huber (3 seeds)",
            "seasonal_naive": "Seasonal baseline",
        }
    )
    fine["replicate_key"] = (
        fine["training_seed"].fillna("seasonal").astype(str)
        + "_"
        + fine["seed"].astype(str)
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), sharey=True)
    panels = [
        (axes[0], _severity_summary(arch), "Architecture study\n(seed 42; 10 scenario seeds)"),
        (axes[1], _severity_summary(fine), "Fine-tuning study\n(3 LSTM training seeds × 10 scenario seeds)"),
    ]
    for ax, summary, title in panels:
        for method, rows in summary.groupby("model", sort=False):
            rows = rows.sort_values("severity_sd")
            ax.errorbar(
                rows["severity_sd"],
                rows["mean"],
                yerr=rows["std"].fillna(0),
                marker="o",
                capsize=3,
                linewidth=1.5,
                label=method,
            )
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Gradual-growth severity (training SD)")
        ax.set_title(title)
        ax.set_ylim(0.45, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("ROC-AUC (mean ± SD)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Gradual-growth AUC by severity; 2023 results are exploratory")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save_figure(fig, "synthetic_gradual_auc_by_severity")


def _generate_spatial_figure(
    inventory: pd.DataFrame,
    lake_summary: pd.DataFrame,
    polygons: list[dict[str, Any]],
    selected_lake_id: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.4), sharex=True, sharey=True)
    norm = Normalize(0, 100)
    point_handles = []
    for ax, percentile_column, title in (
        (
            axes[0],
            "lstm_percentile",
            "Leakage-safe LSTM AE\nmean four-feature score rank",
        ),
        (
            axes[1],
            "seasonal_percentile",
            "Seasonal statistical baseline\nmean score rank",
        ),
    ):
        artist = _plot_lake_distribution(
            ax,
            inventory,
            lake_summary,
            percentile_column,
            polygons,
            selected_lake_id,
            title,
        )
        point_handles.append(artist)
    cbar =     fig.colorbar(
        point_handles[-1],
        cax=fig.add_axes((0.93, 0.2, 0.018, 0.6)),
    )
    cbar.set_label("Within-method percentile rank of mean lake score")
    fig.suptitle(
        "Spatial distribution of anomaly-score ranks across 494 lakes",
        fontsize=14,
    )
    fig.text(
        0.5,
        0.012,
        f"Red star = seasonal persistence-ranked case study ({selected_lake_id}). "
        "162 lakes have matching 2020 polygons; remaining locations use verified "
        "inventory centroids. No hazard or risk classes are implied.",
        ha="center",
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.07, right=0.90, bottom=0.16, top=0.89, wspace=0.2)
    _save_figure(fig, FIGURE_NAMES[4])


def _generate_ranking_agreement_figure(
    common: pd.DataFrame,
    metrics: pd.DataFrame,
) -> dict[str, Any]:
    all_metrics = metrics.loc[metrics["period"].eq("all_common_months")].iloc[0]
    count = int(math.ceil(len(common) * 0.05))
    lstm_top = set(
        common.nlargest(count, "lstm_satellite_score")["GL_ID"].astype(str)
        + "|"
        + common.nlargest(count, "lstm_satellite_score")["_month_key"].astype(str)
    )
    seasonal_top = set(
        common.nlargest(count, "score")["GL_ID"].astype(str)
        + "|"
        + common.nlargest(count, "score")["_month_key"].astype(str)
    )
    overlap = len(lstm_top & seasonal_top)
    jaccard = overlap / len(lstm_top | seasonal_top)
    if (
        count != int(all_metrics["top_5_percent_count"])
        or overlap != int(all_metrics["top_5_percent_overlap"])
        or not np.isclose(jaccard, all_metrics["top_5_percent_jaccard"])
    ):
        raise ValueError("Top-5% score overlap does not reproduce saved evaluation.")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 6.3),
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    scatter = axes[0].scatter(
        common["seasonal_training_reference_percentile"],
        common["lstm_training_reference_percentile"],
        c=common["year"],
        cmap="viridis",
        s=5,
        alpha=0.33,
        linewidths=0,
        rasterized=True,
    )
    axes[0].plot([0, 100], [0, 100], color="#555555", linestyle="--", linewidth=1)
    axes[0].set(
        xlim=(0, 100),
        ylim=(0, 100),
        xlabel="Seasonal baseline percentile rank",
        ylabel="Selected LSTM baseline percentile rank",
        title=(
            f"Common lake-month ranks (n={len(common):,})\n"
            f"Spearman ρ = {all_metrics['spearman_rho_raw_scores']:.4f}"
        ),
    )
    axes[0].grid(alpha=0.2)
    cbar = fig.colorbar(scatter, ax=axes[0])
    cbar.set_label("Year")

    only_lstm = len(lstm_top - seasonal_top)
    only_seasonal = len(seasonal_top - lstm_top)
    portions = [
        ("LSTM only", only_lstm, "#4c78a8"),
        ("Shared", overlap, "#59a14f"),
        ("Seasonal only", only_seasonal, "#f28e2b"),
    ]
    left = 0
    for label, value, color in portions:
        axes[1].barh(
            [0],
            [value],
            left=[left],
            height=0.52,
            color=color,
            edgecolor="white",
            label=f"{label}: {value:,}",
        )
        axes[1].text(left + value / 2, 0, f"{value:,}", ha="center", va="center", color="white", fontweight="bold")
        left += value
    axes[1].set_yticks([])
    axes[1].set_xlabel("Distinct lake-months in union of top 5% sets")
    axes[1].set_title(
        f"Top-5% overlap: {overlap:,}/{count:,} each\n"
        f"Jaccard similarity = {jaccard:.4f}"
    )
    axes[1].legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        fontsize=8,
    )
    axes[1].grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Agreement between the final baseline LSTM and seasonal score rankings",
        fontsize=14,
    )
    fig.text(
        0.5,
        0.015,
        "Percentiles are within-method ranks against each method's 2019–2022 "
        "reference scores. Top sets contain lake-months, not unique lakes; "
        "disagreement alone does not establish which method is correct.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.29, top=0.87, wspace=0.33)
    _save_figure(fig, FIGURE_NAMES[5])
    return {
        "spearman_rho_raw_scores": float(all_metrics["spearman_rho_raw_scores"]),
        "common_lake_months": int(len(common)),
        "top5_count_per_method": count,
        "top5_overlap": overlap,
        "top5_lstm_only": only_lstm,
        "top5_seasonal_only": only_seasonal,
        "top5_jaccard": jaccard,
    }


def _generate_case_study_figure(
    selected_id: str,
    selection: dict[str, Any],
    inventory: pd.DataFrame,
    model_table: pd.DataFrame,
    seasonal_scores: pd.DataFrame,
    contributions: pd.DataFrame,
) -> None:
    lake = model_table.loc[model_table["GL_ID"].astype(str).eq(selected_id)].copy()
    if len(lake) != 84:
        raise ValueError(f"Expected 84 rows for case-study lake {selected_id}.")
    lake = lake.sort_values("date")
    lake["date"] = pd.to_datetime(lake["date"], errors="raise")
    lake_scores = seasonal_scores.loc[
        seasonal_scores["GL_ID"].astype(str).eq(selected_id)
    ].copy()
    lake_scores["date"] = pd.to_datetime(lake_scores["date"], errors="raise")
    if len(lake_scores) != 84:
        raise ValueError("Case-study seasonal score series is incomplete.")
    lake_contributions = contributions.loc[
        contributions["GL_ID"].eq(selected_id)
    ].copy()
    lake_contributions["date"] = pd.to_datetime(lake_contributions["date"], errors="raise")
    lake = lake.merge(
        lake_scores[
            ["date", "score", "n_features_used", "s1_observed", "s2_observed"]
        ],
        on="date",
        how="inner",
        suffixes=("", "_score"),
        validate="one_to_one",
    )
    if len(lake) != 84:
        raise ValueError("Case-study observation and score dates do not align.")
    for feature in ("S2_NDWI_mean", "S2_water_area_km2"):
        if feature not in lake:
            raise ValueError(f"Case study lacks {feature} values.")
        lake.loc[lake["s2_observed_score"].ne(1), feature] = np.nan

    coordinates = inventory.loc[inventory["GL_ID"].eq(selected_id)]
    if len(coordinates) != 1:
        raise ValueError("Case-study lake does not have one verified inventory centroid.")
    fig = plt.figure(figsize=(14.4, 10))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.9, 1.1], hspace=0.32, wspace=0.28)
    map_ax = fig.add_subplot(grid[0, 0])
    _draw_map_context(map_ax, inventory)
    map_ax.scatter(
        inventory["Longitude"],
        inventory["Latitude"],
        s=7,
        color="#a8a8a8",
        alpha=0.55,
        linewidths=0,
    )
    lon = float(coordinates["Longitude"].iloc[0])
    lat = float(coordinates["Latitude"].iloc[0])
    map_ax.scatter(lon, lat, marker="*", s=130, color="#d62728", edgecolors="black", zorder=5)
    map_ax.annotate(selected_id, (lon, lat), xytext=(7, 7), textcoords="offset points", fontsize=8, color="#8b0000", fontweight="bold")
    map_ax.set_title("(a) Verified inventory location")

    area_ax = fig.add_subplot(grid[0, 1])
    ndwi_ax = area_ax.twinx()
    area_ax.plot(
        lake["date"],
        lake["S2_water_area_km2"],
        "o-",
        color="#2a9d8f",
        linewidth=1.3,
        markersize=3.5,
        label="Observed S2 water area",
    )
    ndwi_ax.plot(
        lake["date"],
        lake["S2_NDWI_mean"],
        "o-",
        color="#457b9d",
        linewidth=1.3,
        markersize=3.5,
        label="Observed S2 NDWI",
    )
    area_ax.set_ylabel("Water area (km²)", color="#2a9d8f")
    ndwi_ax.set_ylabel("NDWI", color="#457b9d")
    area_ax.set_title("(b) Observed Sentinel-2 time series")
    area_ax.grid(alpha=0.2)
    lines = area_ax.get_lines() + ndwi_ax.get_lines()
    area_ax.legend(lines, [line.get_label() for line in lines], frameon=False, fontsize=8)

    score_ax = fig.add_subplot(grid[1, 0])
    score_ax.plot(
        lake_scores["date"],
        lake_scores["score"],
        color="#7b2cbf",
        linewidth=1.4,
        marker="o",
        markersize=3.3,
        label="Seasonal baseline score",
    )
    score_ax.axhline(
        selection["global_q95_threshold"],
        color="#d62728",
        linestyle="--",
        linewidth=1,
        label="Global empirical 95th percentile",
    )
    above = lake_scores["score"].ge(selection["global_q95_threshold"])
    for row in lake_scores.loc[above].itertuples():
        score_ax.axvspan(
            row.date - pd.Timedelta(days=12),
            row.date + pd.Timedelta(days=12),
            color="#f2cf5b",
            alpha=0.16,
            linewidth=0,
        )
    score_ax.set_ylabel("Masked mean squared error (score)")
    score_ax.set_title("(c) Seasonal anomaly-score history")
    score_ax.legend(frameon=False, fontsize=8)
    score_ax.grid(alpha=0.2)

    contribution_ax = fig.add_subplot(grid[1, 1])
    lake_contributions = lake_contributions.sort_values("date")
    for feature in FEATURES:
        contribution_ax.plot(
            lake_contributions["date"],
            lake_contributions[feature],
            marker=".",
            linewidth=1,
            markersize=3,
            label=feature,
        )
    contribution_ax.set_ylabel("Per-feature contribution to mean squared score")
    contribution_ax.set_title("(d) Observed-feature error contributions")
    contribution_ax.legend(frameon=False, fontsize=7, loc="upper left")
    contribution_ax.grid(alpha=0.2)
    for ax in (area_ax, score_ax, contribution_ax):
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle(
        f"Seasonal-baseline persistent high-score case study: {selected_id}",
        fontsize=14,
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        f"Selected by share of months ≥ global q95: "
        f"{selection['months_above_q95']}/{selection['valid_months']} "
        f"({selection['share_months_above_q95']:.1%}); mean score "
        f"{selection['mean_score']:.3f}. Missing S2 observations are omitted. "
        "No local satellite imagery or verified common name was available; "
        "anomaly score is not a GLOF hazard label.",
        ha="center",
        fontsize=8.5,
    )
    _save_figure(fig, FIGURE_NAMES[6])


def preflight_inputs() -> dict[str, Any]:
    """Verify all provenance and score files before creating any figure."""
    _set_publication_style()
    checkpoint, config = _read_checkpoint_and_config()
    metadata = checkpoint["metadata"]
    history = _verify_saved_history(metadata)
    frame, windows = baseline.load_frame_and_windows()
    saved_lstm_scores, common, score_metrics = _verify_score_csv(checkpoint, frame)
    ready, model_table = seasonal_protocol.load_data()
    seasonal_saved = pd.read_csv(SEASONAL_SCORES_PATH, dtype={"GL_ID": "string"})
    _, inventory = _verify_seasonal_scores(ready, seasonal_saved)
    common_keys = set(zip(common["GL_ID"].astype(str), common["_month_key"].astype(str)))
    seasonal_keys = set(
        zip(
            seasonal_saved["GL_ID"].astype(str),
            pd.to_datetime(seasonal_saved["date"], errors="raise").dt.to_period("M").astype(str),
        )
    )
    if common_keys != seasonal_keys:
        raise ValueError("Common LSTM/seasonal lake-month keys failed set equality.")

    polygon_rows, spatial_metadata = _load_polygons(inventory)
    seasonal_joined = seasonal_saved.merge(
        ready[["GL_ID", "date", *ALL_FEATURES, *FLAG_COLUMNS]],
        on=["GL_ID", "date"],
        how="inner",
        validate="one_to_one",
    )
    if len(seasonal_joined) != 41_496:
        raise ValueError("Seasonal score input join does not cover every lake-month.")
    seasonal_components = _seasonal_feature_contributions(ready, seasonal_saved)
    per_lake_scores, selection = _ranked_lake_summary(common, seasonal_saved)
    inventory_ids = set(inventory["GL_ID"].astype(str))
    if inventory_ids != set(saved_lstm_scores["GL_ID"].astype(str)):
        raise ValueError("Lake inventory and anomaly score IDs do not match.")

    synthetic = pd.read_csv(SYNTHETIC_PATH)
    required_methods = {
        "Corrected 16/48",
        "Corrected 16/64",
        "Corrected 24/64",
        "Seasonal baseline",
    }
    if not required_methods.issubset(set(synthetic["method"].astype(str))):
        raise ValueError("Leakage-safe synthetic results lack required AUC methods.")
    finetuning_synthetic = pd.read_csv(FINETUNING_SYNTHETIC_PATH)
    if not {"candidate_id", "training_seed", "scenario", "roc_auc"}.issubset(
        finetuning_synthetic.columns
    ):
        raise ValueError("Fine-tuning AUC results lack required provenance columns.")
    raster_extensions = {".tif", ".tiff", ".img", ".jp2"}
    local_imagery = [
        path
        for path in (PROJECT_ROOT / "data").rglob("*")
        if path.is_file() and path.suffix.lower() in raster_extensions
    ]
    inventory_name_fields = [
        column for column in inventory.columns if "name" in column.lower()
    ]
    return {
        "checkpoint": checkpoint,
        "checkpoint_metadata": metadata,
        "checkpoint_config": config,
        "checkpoint_sha256": _sha256(CHECKPOINT_PATH),
        "history": history,
        "frame": frame,
        "windows": windows,
        "saved_lstm_scores": saved_lstm_scores,
        "common_scores": common,
        "score_metrics": score_metrics,
        "ready": ready,
        "model_table": model_table,
        "seasonal_scores": seasonal_saved,
        "seasonal_feature_contributions": seasonal_components,
        "lake_summary": per_lake_scores,
        "selected_lake": selection,
        "selection_ranking": selection.pop("ranking_table"),
        "inventory": inventory,
        "polygons": polygon_rows,
        "spatial_metadata": spatial_metadata,
        "synthetic_results": synthetic,
        "finetuning_synthetic_results": finetuning_synthetic,
        "local_imagery": local_imagery,
        "inventory_name_fields": inventory_name_fields,
        "seasonal_score_reproduction_checked": True,
        "lstm_score_reproduction_checked": True,
        "common_lake_months": len(common),
    }


def _write_report(context: dict[str, Any], generated: list[str], agreement: dict[str, Any]) -> None:
    metadata = context["checkpoint_metadata"]
    selection = context["selected_lake"]
    score_metrics = agreement
    seasonal_auc_table = _architecture_auc_table(context["synthetic_results"])
    finetuning_auc_table = _finetuning_auc_table(
        context["finetuning_synthetic_results"]
    )
    architecture_metrics = (
        seasonal_auc_table.pivot(
            index="model",
            columns="scenario",
            values="mean_auc",
        )
        .reindex(columns=SCENARIOS)
        .reset_index()
        .pipe(_markdown_table, float_format=".4f")
    )
    finetune_metrics = (
        finetuning_auc_table.pivot(
            index="model",
            columns="scenario",
            values="mean_auc",
        )
        .reindex(columns=SCENARIOS)
        .reset_index()
        .pipe(_markdown_table, float_format=".4f")
    )
    score_path = LSTM_SCORES_PATH.relative_to(PROJECT_ROOT).as_posix()
    checkpoint_relative = CHECKPOINT_PATH.relative_to(PROJECT_ROOT).as_posix()
    report = f"""# Additional figure generation report

## Selected-checkpoint gate and evaluation provenance

- Selected model: **leakage-safe LSTM autoencoder, latent=16 / hidden=48, dropout=0.2, Adam lr=0.001, masked MSE, seed=42**.
- Exact checkpoint: `{checkpoint_relative}`.
- Checkpoint SHA-256: `{context['checkpoint_sha256']}`.
- `best_config.json` and checkpoint metadata agree; best epoch={metadata['best_epoch']}, best validation masked MSE={metadata['best_validation_loss']:.12f}.
- The selected model implementation is the leakage-safe encoder/decoder in `outputs/experiments/lstm_ae_leakage_safe/run_experiment.py`: 9 input channels, one-layer encoder and decoder, 16-dimensional latent vector, latent dropout, and 7 output channels.
- Before plotting, the checkpoint was loaded and its generated 41,496 score rows were compared against `{score_path}`. The keys, masks, valid-feature counts, and four feature-wise squared errors matched with maximum absolute numerical tolerance 1e-7. The existing score file therefore corresponds to this selected baseline; no Huber checkpoint was substituted.
- The epoch-level history was filtered to `latent16_hidden48`; the saved minimum was epoch {metadata['best_epoch']}. The figure uses the actual logged masked reconstruction losses.
- Seasonal score source: `outputs/predictions/seasonal_scores.csv`; its leave-one-year-out scoring implementation is `src/anomaly_detection/seasonal_score.py`. Monthly expectations use observed 2019–2022 values by lake and calendar month; for training-reference years the target year is excluded, and for 2023–2025 all training years are used. The score is the mean squared error over available satellite features; absent observations are excluded.
- Both methods use the same 41,496 lake-month keys and the same S1/S2 observation flags. LSTM score aggregation is one 12-month calendar-year reconstruction window per lake-year and one mean valid satellite-feature error per lake-month; the score is retrospective, not a causal forecast.

## Figures and inputs

All figures were generated with Times New Roman, saved as 300-DPI PNG and vector PDF, and written only to `reports/figures/additional/`.

1. **Architecture** (`lstm_selected_architecture`): selected checkpoint metadata and `LeakageSafeLSTMAutoencoder`; diagrams the actual 9-channel input, hidden=48 encoder, latent=16, dropout=0.2, repeated latent vector, hidden=48 decoder, and 7-feature output. Observation flags are distinguished from reconstruction targets.
2. **Training history** (`lstm_training_validation_loss`): selected model's saved epoch-level rows from `outputs/experiments/lstm_ae_leakage_safe/training_history.csv`; the best validation epoch is marked from the saved minimum.
3. **Synthetic injections** (`synthetic_anomaly_injection_patterns`): 2023 validation targets and the seeded point, persistent-step, and six-month linear-growth injection routines in `src/anomaly_detection/synthetic_anomaly_test.py`, `src/anomaly_detection/synthetic_growth_test.py`, and the leakage-safe runner. The plotted values are model-ready scaled units; only observed S2 target months are shown.
4. **Synthetic AUC heatmap** (`synthetic_auc_comparison`): `outputs/experiments/lstm_ae_leakage_safe/synthetic_results.csv` for the 16/48, 16/64, 24/64 architecture screen and seasonal method; a separate panel uses the 3-training-seed MSE/Huber comparison from `outputs/experiments/lstm_ae_finetuning/synthetic_results.csv`. Results are not pooled across those panels. A separate severity plot reports gradual-growth AUC at 1, 2, and 3 SD. All synthetic evaluations use 2023, which informed early stopping/selection, so they are exploratory.
5. **Spatial distribution** (`spatial_anomaly_distribution`): the 41,496 final score rows joined by `GL_ID` to `data/inventory/final_glaciers_master.csv`. Lake-level means are ranked within each method; colors are within-method percentiles rather than comparable raw magnitudes. The 2020 lake polygon layer matches {context['spatial_metadata']['study_lakes_with_polygons']} inventory GL_IDs; other lakes use inventory centroids. The selected seasonal case is marked by a red star.
6. **Ranking agreement** (`lstm_seasonal_ranking_agreement`): common lake-month scores and saved-method percentile ranks. Recalculated raw-score Spearman ρ={score_metrics['spearman_rho_raw_scores']:.6f}; top-5% sets contain {score_metrics['top5_count_per_method']:,} lake-months each, with {score_metrics['top5_overlap']:,} overlap and Jaccard={score_metrics['top5_jaccard']:.6f}. Top sets refer to lake-months, not unique lakes.
7. **Seasonal case study** (`seasonal_top_anomalous_lake_case_study`): `{selection['lake_id']}`, selected by the highest fraction of valid seasonal lake-months at/above the global empirical q95={selection['global_q95_threshold']:.6f}, with mean score as tie-breaker. It had {selection['months_above_q95']}/{selection['valid_months']} months above that descriptive threshold. Observed Sentinel-2 values, seasonal score, and independently recomputed per-feature contributions are shown; contribution components were verified to sum to the saved score within 1e-6.

### AUC summary (architecture screen; 10 scenario seeds)

{architecture_metrics}

### AUC summary (fine-tuning comparison; 3 LSTM seeds × 10 scenario seeds)

{finetune_metrics}

## Missing artifacts and limitations

- The polygon layer includes 2,420 Nepal lake polygons overall; only {context['spatial_metadata']['study_lakes_with_polygons']} match the 494 study inventory IDs. All matches use `GLAKE_ID` ↔ `GL_ID`; unmatched study lakes are shown at inventory centroids. The polygon CRS is EPSG:32644 and is transformed to EPSG:4326 for display.
- No district-boundary vector layer is available, so five district outlines/labels are not drawn. The current inventory also has no common-name field; all lake labels use GL_ID.
- The local data directory contains no satellite-image raster, so Figure 7 omits the requested image panel. No external imagery was added.
- Synthetic perturbations are evaluation scenarios, not verified historical GLOF events. Reconstruction/anomaly scores do not establish GLOF occurrence, hazard, risk, or warning.
- The LSTM reconstructs full calendar-year windows and is retrospective. It should not be described as real-time prediction.
- Figures were generated from existing checkpoints and result files only. No model was retrained and no original data, checkpoint, seasonal output, or prior figure was modified.

## Generated files

{chr(10).join('- `' + name + '`' for name in generated)}
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def generate_all_figures(context: dict[str, Any] | None = None) -> list[str]:
    """Generate the seven requested figures plus the gradual severity supplement."""
    context = context or preflight_inputs()
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing figure directory: {OUTPUT_DIR}"
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    _set_publication_style()
    metadata = context["checkpoint_metadata"]
    _generate_architecture_figure(metadata)
    _generate_loss_figure(context["history"], metadata)
    sorted_lakes = sorted(context["frame"]["GL_ID"].astype(str).unique().tolist())
    months = pd.date_range("2023-01-01", periods=12, freq="MS")
    examples = _make_synthetic_examples(
        context["windows"],
        sorted_lakes,
        context["frame"],
    )
    _generate_injection_figure(examples, months)
    architecture_table = _architecture_auc_table(context["synthetic_results"])
    finetuning_table = _finetuning_auc_table(context["finetuning_synthetic_results"])
    _generate_auc_figure(architecture_table, finetuning_table)
    _generate_gradual_severity_figure(
        context["synthetic_results"],
        context["finetuning_synthetic_results"],
    )
    _generate_spatial_figure(
        context["inventory"],
        context["lake_summary"],
        context["polygons"],
        context["selected_lake"]["lake_id"],
    )
    agreement = _generate_ranking_agreement_figure(
        context["common_scores"],
        context["score_metrics"],
    )
    _generate_case_study_figure(
        selected_id=context["selected_lake"]["lake_id"],
        selection=context["selected_lake"],
        inventory=context["inventory"],
        model_table=context["model_table"],
        seasonal_scores=context["seasonal_scores"],
        contributions=context["seasonal_feature_contributions"],
    )
    generated = _validate_output_files()
    _write_report(context, generated, agreement)
    generated.append(REPORT_PATH.name)
    return generated


def main() -> None:
    context = preflight_inputs()
    print(
        "Verified selected baseline checkpoint and reproduced final LSTM anomaly "
        f"scores: {CHECKPOINT_PATH}"
    )
    print(
        f"Checkpoint best epoch={context['checkpoint_metadata']['best_epoch']}; "
        f"score rows={len(context['saved_lstm_scores']):,}; "
        f"common lake-months={context['common_lake_months']:,}; "
        f"selected seasonal case={context['selected_lake']['lake_id']}."
    )
    if "--check-only" in sys.argv:
        print("Preflight passed; no figures were written.")
        return
    generated = generate_all_figures(context)
    print(f"Generated {len(generated)} files in {OUTPUT_DIR}")
    for name in generated:
        print(f"  {name}")


if __name__ == "__main__":
    main()
