"""Evaluate gradual lake-growth anomalies on 2023 windows without retraining."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from synthetic_anomaly_test import (
    FEATURES,
    MODEL_SPECS,
    REPEATS,
    SEED,
    choose_cases,
    fit_pca_models,
    load_2023_source_rows,
    load_models,
    load_windows,
    make_seasonal_baseline,
    observed_training_stds,
    predict_model,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
RESULTS_DIR = PROJECT_ROOT / "outputs" / "tables"
PER_SEED_FILE = RESULTS_DIR / "synthetic_growth_test_2023_per_seed.csv"
SUMMARY_FILE = RESULTS_DIR / "synthetic_growth_test_2023_summary.csv"
GROWTH_SIZES_SD = (1, 2, 3)
RAMP_MONTHS = tuple(range(6, 12))


def inject_growth(
    inputs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    assignments: list[dict[str, int | str]],
    feature_stds: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    modified_inputs = inputs.copy()
    modified_targets = targets.copy()
    ramp = np.linspace(0.0, 1.0, len(RAMP_MONTHS), dtype=np.float32)

    for assignment in assignments:
        lake_index = int(assignment["lake_index"])
        size_sd = int(assignment["size_sd"])
        for ramp_index, month_index in enumerate(RAMP_MONTHS):
            if masks[lake_index, month_index, 0] != 1:
                continue
            for feature_index, feature in enumerate(FEATURES[:2]):
                delta = ramp[ramp_index] * size_sd * feature_stds[feature]
                modified_targets[lake_index, month_index, feature_index] += delta
                modified_inputs[lake_index, month_index, feature_index] += delta

    if not np.array_equal(modified_inputs[:, :, :7], modified_targets):
        raise AssertionError("Synthetic inputs and targets were not changed together.")
    if not np.array_equal(modified_inputs[:, :, 7:], inputs[:, :, 7:]):
        raise AssertionError("Observation flags changed during anomaly injection.")
    return modified_inputs, modified_targets


def mean_last_six_month_satellite_error(
    predictions: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:
    differences = predictions[:, 6:12, :4] - targets[:, 6:12, :4]
    selected_masks = masks[:, 6:12, :4]
    denominators = selected_masks.sum(axis=(1, 2))
    if np.any(denominators == 0):
        raise ValueError("A lake has no observed satellite values in the final six months.")
    return (
        (differences**2 * selected_masks).sum(axis=(1, 2)) / denominators
    )


def evaluate_seed(
    replicate: int,
    windows: dict[str, np.ndarray],
    models: dict,
    pca_models: dict,
    seasonal_baseline: np.ndarray,
    feature_stds: dict[str, float],
) -> list[dict[str, float | int | str]]:
    seed = SEED + replicate
    rng = np.random.default_rng(seed)
    assignments = choose_cases(rng, windows["mask_val"])
    distinct_lakes = {int(item["lake_index"]) for item in assignments}
    if len(distinct_lakes) != 49:
        raise AssertionError(f"Expected 49 injected lakes; got {len(distinct_lakes)}.")
    if any(int(item["size_sd"]) not in GROWTH_SIZES_SD for item in assignments):
        raise ValueError("Seed selection contains an unexpected anomaly size.")

    modified_inputs, modified_targets = inject_growth(
        windows["X_val"],
        windows["y_val"],
        windows["mask_val"],
        assignments,
        feature_stds,
    )
    scores_by_method = {
        method: mean_last_six_month_satellite_error(
            predict_model(model, modified_inputs),
            modified_targets,
            windows["mask_val"],
        )
        for method, model in models.items()
    }

    flattened_targets = modified_targets.reshape(len(modified_targets), -1)
    for method, pca in pca_models.items():
        reconstruction = pca.inverse_transform(
            pca.transform(flattened_targets)
        ).reshape(modified_targets.shape)
        scores_by_method[method] = mean_last_six_month_satellite_error(
            reconstruction,
            modified_targets,
            windows["mask_val"],
        )
    scores_by_method["Seasonal baseline"] = mean_last_six_month_satellite_error(
        seasonal_baseline,
        modified_targets[:, :, :4],
        windows["mask_val"][:, :, :4],
    )

    untouched = np.asarray(
        [index for index in range(len(windows["X_val"])) if index not in distinct_lakes],
        dtype=int,
    )
    results = []
    seasonal_aucs = {}
    for size_sd in GROWTH_SIZES_SD:
        positives = np.asarray(
            [
                int(item["lake_index"])
                for item in assignments
                if int(item["size_sd"]) == size_sd
            ],
            dtype=int,
        )
        if len(positives) == 0:
            raise ValueError(f"No lakes selected for the {size_sd} SD growth case.")
        labels = np.concatenate(
            [np.ones(len(positives), dtype=int), np.zeros(len(untouched), dtype=int)]
        )
        seasonal_auc = float(
            roc_auc_score(
                labels,
                np.concatenate(
                    [
                        scores_by_method["Seasonal baseline"][positives],
                        scores_by_method["Seasonal baseline"][untouched],
                    ]
                ),
            )
        )
        seasonal_aucs[size_sd] = seasonal_auc

        for method, scores in scores_by_method.items():
            auc = float(
                roc_auc_score(
                    labels,
                    np.concatenate([scores[positives], scores[untouched]]),
                )
            )
            results.append(
                {
                    "replicate": replicate + 1,
                    "seed": seed,
                    "method": method,
                    "size_sd": size_sd,
                    "anomaly_lakes": len(positives),
                    "untouched_lakes": len(untouched),
                    "roc_auc": auc,
                    "seasonal_baseline_roc_auc": seasonal_auc,
                    "roc_auc_difference_from_seasonal": auc - seasonal_auc,
                }
            )
    return results


def main() -> None:
    if PER_SEED_FILE.exists() or SUMMARY_FILE.exists():
        raise FileExistsError(
            "Refusing to overwrite existing growth-test results: "
            f"{PER_SEED_FILE}, {SUMMARY_FILE}"
        )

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

    models = load_models()
    pca_models = fit_pca_models(windows["y_train"])
    feature_stds = observed_training_stds(df)
    seasonal_baseline, seasonal_fallbacks = make_seasonal_baseline(df, lake_ids)

    print("Gradual-growth synthetic test on 2023 only; no LSTM retraining.")
    print(f"Seeds: {list(range(SEED, SEED + REPEATS))}")
    print(f"Methods: {list(models) + list(pca_models) + ['Seasonal baseline']}")
    print("Ramp: six final months, linear from 0 to the selected SD magnitude.")
    print("Feature standard deviations:", feature_stds)
    print("Seasonal reference fallbacks:", seasonal_fallbacks)
    print("Each seed reuses the 49-lake selection and size assignments from the prior test.")
    print("AUC positives are one growth-size group; negatives are untouched lakes.")

    per_seed_rows = []
    for replicate in range(REPEATS):
        per_seed_rows.extend(
            evaluate_seed(
                replicate=replicate,
                windows=windows,
                models=models,
                pca_models=pca_models,
                seasonal_baseline=seasonal_baseline,
                feature_stds=feature_stds,
            )
        )
        print(f"Completed seed {SEED + replicate}.")

    per_seed = pd.DataFrame(per_seed_rows)
    summary = (
        per_seed.groupby(["method", "size_sd"], sort=False)
        .agg(
            repeats=("replicate", "count"),
            anomaly_lakes_mean=("anomaly_lakes", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            roc_auc_difference_mean=("roc_auc_difference_from_seasonal", "mean"),
            roc_auc_difference_std=("roc_auc_difference_from_seasonal", "std"),
        )
        .reset_index()
    )
    expected_groups = (len(MODEL_SPECS) + 4) * len(GROWTH_SIZES_SD)
    if len(summary) != expected_groups:
        raise AssertionError(f"Expected {expected_groups} summary rows; got {len(summary)}.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(PER_SEED_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    print("\nAUC and paired difference from seasonal baseline (mean ± sample SD):")
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(f"\nSaved per-seed results: {PER_SEED_FILE}")
    print(f"Saved summary results: {SUMMARY_FILE}")
    print("No files under data/ or models/ were written.")


if __name__ == "__main__":
    main()
