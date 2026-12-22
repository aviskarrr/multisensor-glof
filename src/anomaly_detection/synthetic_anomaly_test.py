"""Evaluate synthetic one-month satellite anomalies on 2023 windows."""

from itertools import product
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import torch

from lstm_autoencoder import LSTMAutoencoder


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WINDOWS_FILE = PROCESSED_DIR / "windows.npz"
MODEL_READY_FILE = PROCESSED_DIR / "model_ready.csv"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_FILE = PROJECT_ROOT / "outputs" / "tables" / "synthetic_anomaly_test_2023.csv"

FEATURES = [
    "S2_NDWI_mean",
    "S2_water_area_km2",
    "VV_mean",
    "VH_mean",
    "GPM_Precipitation_mm",
    "ERA5_temp_C",
    "LST_mean_C",
]
SATELLITE_FEATURE_COUNT = 4
FEATURE_FLAGS = {
    "S2_NDWI_mean": "s2_observed",
    "S2_water_area_km2": "s2_observed",
    "VV_mean": "s1_observed",
    "VH_mean": "s1_observed",
}
ANOMALY_TYPES = ("water_jump", "water_drop", "vv_vh_shift")
SIZES_SD = (1, 2, 3)
REPEATS = 10
SEED = 42
BATCH_SIZE = 256

MODEL_SPECS = [
    ("LSTM original baseline 12/48", "lstm_ae.pt", 12, 48),
    ("LSTM 12/48", "lstm_ae_latent12_hidden48.pt", 12, 48),
    ("LSTM 16/48", "lstm_ae_latent16_hidden48.pt", 16, 48),
    ("LSTM 24/48", "lstm_ae_latent24_hidden48.pt", 24, 48),
    ("LSTM 12/64", "lstm_ae_latent12_hidden64.pt", 12, 64),
    ("LSTM 16/64", "lstm_ae_latent16_hidden64.pt", 16, 64),
    ("LSTM 24/64", "lstm_ae_latent24_hidden64.pt", 24, 64),
]


def build_mask(flags: np.ndarray) -> np.ndarray:
    mask = np.ones((12, len(FEATURES)), dtype=np.float32)
    mask[:, 0:2] = flags[:, 1:2]
    mask[:, 2:4] = flags[:, 0:1]
    return mask


def load_windows() -> dict[str, np.ndarray]:
    if not WINDOWS_FILE.exists():
        raise FileNotFoundError(f"Window data not found: {WINDOWS_FILE}")
    with np.load(WINDOWS_FILE, allow_pickle=False) as archive:
        windows = {name: archive[name] for name in archive.files}

    expected_names = {
        "X_train",
        "y_train",
        "mask_train",
        "X_val",
        "y_val",
        "mask_val",
    }
    if set(windows) != expected_names:
        raise ValueError(f"Unexpected arrays in windows.npz: {sorted(windows)}")
    if windows["X_val"].shape != (494, 12, 9):
        raise ValueError(f"Unexpected validation input shape: {windows['X_val'].shape}")
    if windows["y_val"].shape != (494, 12, 7):
        raise ValueError(f"Unexpected validation target shape: {windows['y_val'].shape}")
    if windows["mask_val"].shape != windows["y_val"].shape:
        raise ValueError("Validation masks do not match validation targets.")
    return windows


def load_2023_source_rows() -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(MODEL_READY_FILE, dtype={"GL_ID": "string"})
    required = {
        "GL_ID",
        "date",
        "year",
        *FEATURES,
        "s1_observed",
        "s2_observed",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"model_ready.csv is missing columns: {sorted(missing)}")

    df["_parsed_date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.sort_values(["GL_ID", "_parsed_date"]).reset_index(drop=True)
    lake_groups = [group for _, group in df.groupby("GL_ID", sort=False)]
    lake_ids = [str(group["GL_ID"].iloc[0]) for group in lake_groups]
    validation_groups = [
        group.loc[group["year"].eq(2023)].reset_index(drop=True)
        for group in lake_groups
    ]
    if len(lake_ids) != 494 or any(len(group) != 12 for group in validation_groups):
        raise ValueError("Expected 494 lakes with 12 monthly rows each in 2023.")

    source_targets = np.stack(
        [group[FEATURES].to_numpy(dtype=np.float32) for group in validation_groups]
    )
    source_flags = np.stack(
        [
            group[["s1_observed", "s2_observed"]].to_numpy(dtype=np.float32)
            for group in validation_groups
        ]
    )
    source_inputs = np.concatenate([source_targets, source_flags], axis=2)
    source_masks = np.stack([build_mask(flags) for flags in source_flags])
    return df, lake_ids, source_inputs, source_targets, source_masks


def load_models() -> dict[str, LSTMAutoencoder]:
    models = {}
    for model_name, filename, latent_size, hidden_size in MODEL_SPECS:
        model_path = MODEL_DIR / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        model = LSTMAutoencoder(
            input_size=9,
            hidden_size=hidden_size,
            latent_size=latent_size,
            output_size=7,
        )
        model.load_state_dict(
            torch.load(model_path, map_location="cpu", weights_only=True)
        )
        model.eval()
        models[model_name] = model
    return models


def observed_training_stds(df: pd.DataFrame) -> dict[str, float]:
    train = df.loc[df["year"].between(2019, 2022)]
    stds = {}
    for feature in FEATURES[:SATELLITE_FEATURE_COUNT]:
        observed = train.loc[train[FEATURE_FLAGS[feature]].eq(1), feature].to_numpy()
        if len(observed) == 0:
            raise ValueError(f"No observed training values for {feature}.")
        feature_std = float(np.std(observed, ddof=0))
        if not np.isfinite(feature_std) or feature_std <= 0:
            raise ValueError(f"Invalid training standard deviation for {feature}.")
        stds[feature] = feature_std
    return stds


def make_seasonal_baseline(
    df: pd.DataFrame,
    lake_ids: list[str],
) -> tuple[np.ndarray, dict[str, int]]:
    df = df.copy()
    df["_month"] = df["_parsed_date"].dt.month
    training = df.loc[df["year"].between(2019, 2022)]
    baseline = np.zeros((len(lake_ids), 12, SATELLITE_FEATURE_COUNT), dtype=np.float32)
    fallbacks = {feature: 0 for feature in FEATURES[:SATELLITE_FEATURE_COUNT]}

    for feature_index, feature in enumerate(FEATURES[:SATELLITE_FEATURE_COUNT]):
        observed_training = training.loc[
            training[FEATURE_FLAGS[feature]].eq(1)
        ]
        monthly_means = observed_training.groupby(["GL_ID", "_month"])[feature].mean()
        lake_means = observed_training.groupby("GL_ID")[feature].mean()

        for lake_index, lake_id in enumerate(lake_ids):
            for month_index in range(1, 13):
                value = monthly_means.get((lake_id, month_index), np.nan)
                if pd.isna(value):
                    value = lake_means.get(lake_id, np.nan)
                    fallbacks[feature] += 1
                if pd.isna(value):
                    raise ValueError(
                        f"No seasonal reference for {lake_id}, month {month_index}, "
                        f"feature {feature}."
                    )
                baseline[lake_index, month_index - 1, feature_index] = value
    return baseline, fallbacks


def fit_pca_models(
    train_targets: np.ndarray,
) -> dict[str, PCA]:
    flattened_train = train_targets.reshape(len(train_targets), -1)
    models = {}
    for component_count in (12, 16, 24):
        pca = PCA(n_components=component_count, svd_solver="full")
        pca.fit(flattened_train)
        models[f"PCA-{component_count}"] = pca
    return models


def choose_cases(
    rng: np.random.Generator,
    val_masks: np.ndarray,
) -> list[dict[str, int | str]]:
    cases = list(product(ANOMALY_TYPES, SIZES_SD))
    per_case_counts = np.full(len(cases), 5, dtype=int)
    extra_case_indices = rng.choice(len(cases), size=4, replace=False)
    per_case_counts[extra_case_indices] += 1

    assignments = []
    chosen_lakes = set()
    case_order = rng.permutation(len(cases))
    for case_index in case_order:
        anomaly_type, size_sd = cases[case_index]
        if anomaly_type in ("water_jump", "water_drop"):
            target_features = (0, 1)
        else:
            target_features = (2, 3)

        pair_observed = (
            (val_masks[:, :, target_features[0]] == 1)
            & (val_masks[:, :, target_features[1]] == 1)
        )
        eligible = np.flatnonzero(pair_observed.any(axis=1))
        available = np.asarray(
            [lake_index for lake_index in eligible if lake_index not in chosen_lakes],
            dtype=int,
        )
        count = int(per_case_counts[case_index])
        if len(available) < count:
            raise ValueError(
                f"Not enough eligible lakes for {anomaly_type}, {size_sd} SD."
            )
        selected = rng.choice(available, size=count, replace=False)
        for lake_index in selected:
            eligible_months = np.flatnonzero(pair_observed[lake_index])
            month_index = int(rng.choice(eligible_months))
            direction = -1 if anomaly_type == "water_drop" else 1
            if anomaly_type == "vv_vh_shift":
                direction = int(rng.choice((-1, 1)))
            assignments.append(
                {
                    "lake_index": int(lake_index),
                    "month_index": month_index,
                    "anomaly_type": anomaly_type,
                    "size_sd": int(size_sd),
                    "direction": direction,
                }
            )
            chosen_lakes.add(int(lake_index))
    return assignments


def inject_anomalies(
    X_val: np.ndarray,
    y_val: np.ndarray,
    assignments: list[dict[str, int | str]],
    stds: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    modified_inputs = X_val.copy()
    modified_targets = y_val.copy()
    feature_pairs = {
        "water_jump": (0, 1),
        "water_drop": (0, 1),
        "vv_vh_shift": (2, 3),
    }
    for assignment in assignments:
        lake_index = int(assignment["lake_index"])
        month_index = int(assignment["month_index"])
        size_sd = int(assignment["size_sd"])
        direction = int(assignment["direction"])
        anomaly_type = str(assignment["anomaly_type"])
        for feature_index in feature_pairs[anomaly_type]:
            feature = FEATURES[feature_index]
            delta = direction * size_sd * stds[feature]
            modified_targets[lake_index, month_index, feature_index] += delta
            modified_inputs[lake_index, month_index, feature_index] += delta
    if not np.array_equal(modified_inputs[:, :, :7], modified_targets):
        raise AssertionError("Synthetic inputs and targets were not changed together.")
    return modified_inputs, modified_targets


def select_scoring_months(
    rng: np.random.Generator,
    assignments: list[dict[str, int | str]],
    masks: np.ndarray,
) -> np.ndarray:
    months = np.full(len(masks), -1, dtype=int)
    for assignment in assignments:
        months[int(assignment["lake_index"])] = int(assignment["month_index"])

    event_month_counts = np.bincount(
        [int(assignment["month_index"]) for assignment in assignments],
        minlength=12,
    ).astype(float)
    for lake_index in np.flatnonzero(months < 0):
        eligible_months = np.flatnonzero(masks[lake_index, :, :4].sum(axis=1) > 0)
        if len(eligible_months) == 0:
            raise ValueError(f"Control lake {lake_index} has no observed satellite month.")
        weights = event_month_counts[eligible_months]
        if weights.sum() == 0:
            weights = np.ones(len(eligible_months), dtype=float)
        weights = weights / weights.sum()
        months[lake_index] = int(rng.choice(eligible_months, p=weights))
    return months


def selected_month_scores(
    predictions: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    month_indices: np.ndarray,
) -> np.ndarray:
    scores = np.empty(len(targets), dtype=np.float64)
    for lake_index, month_index in enumerate(month_indices):
        month_mask = masks[lake_index, month_index, :SATELLITE_FEATURE_COUNT]
        denominator = float(month_mask.sum())
        if denominator <= 0:
            raise ValueError(
                f"Lake {lake_index}, month {month_index} has no satellite observations."
            )
        difference = (
            predictions[lake_index, month_index, :SATELLITE_FEATURE_COUNT]
            - targets[lake_index, month_index, :SATELLITE_FEATURE_COUNT]
        )
        scores[lake_index] = float(
            (difference**2 * month_mask).sum() / denominator
        )
    return scores


def evaluate_replicate(
    replicate: int,
    models: dict[str, LSTMAutoencoder],
    pca_models: dict[str, PCA],
    X_val: np.ndarray,
    y_val: np.ndarray,
    masks: np.ndarray,
    seasonal_baseline: np.ndarray,
    stds: dict[str, float],
) -> list[dict[str, float | int | str]]:
    rng = np.random.default_rng(SEED + replicate)
    assignments = choose_cases(rng, masks)
    modified_inputs, modified_targets = inject_anomalies(
        X_val, y_val, assignments, stds
    )
    scoring_months = select_scoring_months(rng, assignments, masks)
    predictions_by_model = {
        name: selected_month_scores(
            predict_model(model, modified_inputs),
            modified_targets,
            masks,
            scoring_months,
        )
        for name, model in models.items()
    }

    flattened_targets = modified_targets.reshape(len(modified_targets), -1)
    for name, pca in pca_models.items():
        reconstructed = pca.inverse_transform(
            pca.transform(flattened_targets)
        ).reshape(modified_targets.shape)
        predictions_by_model[name] = selected_month_scores(
            reconstructed,
            modified_targets,
            masks,
            scoring_months,
        )
    predictions_by_model["Seasonal baseline"] = selected_month_scores(
        seasonal_baseline,
        modified_targets[:, :, :SATELLITE_FEATURE_COUNT],
        masks[:, :, :SATELLITE_FEATURE_COUNT],
        scoring_months,
    )

    injected_indices = {int(item["lake_index"]) for item in assignments}
    untouched_indices = np.asarray(
        [index for index in range(len(X_val)) if index not in injected_indices],
        dtype=int,
    )
    assignments_by_case: dict[tuple[str, int], list[int]] = {}
    for item in assignments:
        case = (str(item["anomaly_type"]), int(item["size_sd"]))
        assignments_by_case.setdefault(case, []).append(int(item["lake_index"]))

    top_count = ceil(0.10 * len(X_val))
    results = []
    for model_name, lake_scores in predictions_by_model.items():
        top_indices = set(np.argsort(lake_scores, kind="stable")[-top_count:])
        for (anomaly_type, size_sd), positive_indices in assignments_by_case.items():
            positive_indices = np.asarray(positive_indices, dtype=int)
            labels = np.concatenate(
                [
                    np.ones(len(positive_indices), dtype=int),
                    np.zeros(len(untouched_indices), dtype=int),
                ]
            )
            comparison_scores = np.concatenate(
                [lake_scores[positive_indices], lake_scores[untouched_indices]]
            )
            auc = float(roc_auc_score(labels, comparison_scores))
            top10_share = float(
                sum(index in top_indices for index in positive_indices)
                / len(positive_indices)
            )
            results.append(
                {
                    "replicate": replicate + 1,
                    "seed": SEED + replicate,
                    "model": model_name,
                    "anomaly_type": anomaly_type,
                    "size_sd": size_sd,
                    "anomaly_lakes": len(positive_indices),
                    "untouched_lakes": len(untouched_indices),
                    "roc_auc": auc,
                    "top10_share": top10_share,
                }
            )
    return results


def predict_model(model: LSTMAutoencoder, inputs: np.ndarray) -> np.ndarray:
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(inputs), BATCH_SIZE):
            batch = torch.from_numpy(inputs[start : start + BATCH_SIZE])
            batches.append(model(batch).numpy())
    return np.concatenate(batches)


def main() -> None:
    if RESULTS_FILE.exists():
        raise FileExistsError(f"Refusing to overwrite results file: {RESULTS_FILE}")
    for path in (WINDOWS_FILE, MODEL_READY_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    windows = load_windows()
    df, lake_ids, source_inputs, source_targets, source_masks = (
        load_2023_source_rows()
    )
    if not np.array_equal(source_inputs, windows["X_val"]):
        raise ValueError("model_ready rows do not match validation inputs.")
    if not np.array_equal(source_targets, windows["y_val"]):
        raise ValueError("model_ready rows do not match validation targets.")
    if not np.array_equal(source_masks, windows["mask_val"]):
        raise ValueError("model_ready observation flags do not match validation masks.")

    model_paths = [MODEL_DIR / spec[1] for spec in MODEL_SPECS]
    missing_models = [path for path in model_paths if not path.exists()]
    if missing_models:
        raise FileNotFoundError(f"Required model checkpoints are missing: {missing_models}")
    models = load_models()
    stds = observed_training_stds(df)
    seasonal_baseline, seasonal_fallbacks = make_seasonal_baseline(df, lake_ids)
    pca_models = fit_pca_models(windows["y_train"])

    print("Synthetic 2023-only evaluation; no LSTM training.")
    print("Seeds:", list(range(SEED, SEED + REPEATS)))
    print("Training-observed feature standard deviations:", stds)
    print(
        "Design: 49 of 494 lakes per repeat (9.9%), balanced over 9 "
        "type/size cases; each lake receives at most one anomaly."
    )
    print(
        "Water jump/drop changes NDWI and area together; VV/VH shifts share "
        "a randomized sign. Each delta is size × that feature's 2019–2022 "
        "observed standard deviation."
    )
    print(
        "Scores use the selected month and observed satellite channels only. "
        "ROC-AUC compares a type/size group with untouched lakes; top-10 "
        "share uses the top 10% of all 494 lake scores."
    )
    print("Seasonal fallback counts:", seasonal_fallbacks)
    print("Methods:", list(models) + list(pca_models) + ["Seasonal baseline"])

    raw_results = []
    for replicate in range(REPEATS):
        raw_results.extend(
            evaluate_replicate(
                replicate=replicate,
                models=models,
                pca_models=pca_models,
                X_val=windows["X_val"],
                y_val=windows["y_val"],
                masks=windows["mask_val"],
                seasonal_baseline=seasonal_baseline,
                stds=stds,
            )
        )
        print(f"Completed synthetic selection {replicate + 1}/{REPEATS}.")

    results = pd.DataFrame(raw_results)
    summary = (
        results.groupby(["model", "anomaly_type", "size_sd"], sort=False)
        .agg(
            repeats=("replicate", "count"),
            anomaly_lakes_mean=("anomaly_lakes", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            top10_share_mean=("top10_share", "mean"),
            top10_share_std=("top10_share", "std"),
        )
        .reset_index()
    )
    if len(summary) != len(models.keys() | pca_models.keys() | {"Seasonal baseline"}) * 9:
        raise AssertionError("Unexpected number of model/type/size result groups.")

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_FILE, index=False)
    print("\nMean and sample standard deviation over 10 selections:")
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(f"\nSaved summary: {RESULTS_FILE}")
    print("No files under data/ or models/ were written by this test.")


if __name__ == "__main__":
    main()
