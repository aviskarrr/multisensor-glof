"""Reproduce and diagnose the 2023 LSTM-vs-seasonal synthetic AUC gap.

All generated artifacts are confined to this diagnostics directory. This script
does inference only; it never writes checkpoints or changes source data.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


DIAGNOSTICS_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = DIAGNOSTICS_DIR.parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
SOURCE_DIR = PROJECT_ROOT / "src" / "anomaly_detection"
for directory in (EXPERIMENT_DIR, SOURCE_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import run_experiment as experiment
import synthetic_anomaly_test as point_protocol
import synthetic_growth_test as growth_protocol


CHECKPOINT = (
    EXPERIMENT_DIR / "checkpoints" / "latent16_hidden48.pt"
)
SAVED_RESULTS = EXPERIMENT_DIR / "synthetic_results.csv"
FEATURE_PAIRS = {
    "water_jump": (0, 1),
    "water_drop": (0, 1),
    "vv_vh_shift": (2, 3),
    "water_growth": (0, 1),
}
SEED = 42
REPEATS = 10
BOOTSTRAP_REPEATS = 1000
FEATURE_NAMES = experiment.SATELLITE_FEATURES
EXPECTED = {
    "LSTM 16/48": {
        "point_anomaly": 0.8847673741156888,
        "sudden_persistent_step": 0.9275272575946735,
        "gradual_growth": 0.7882526253947271,
        "composite": 0.8471999706249541,
    },
    "Seasonal baseline": {
        "point_anomaly": 0.8807715355805245,
        "sudden_persistent_step": 0.9495414065751144,
        "gradual_growth": 0.8255876783922058,
        "composite": 0.8703720747350127,
    },
}


def ensure_new_outputs() -> None:
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        "table_reproduction.csv",
        "step0_checks.json",
        "paired_lake_scores.csv",
        "paired_auc_summary.csv",
        "synthetic_auc_by_severity.csv",
        "pass_through.csv",
        "pass_through_summary.csv",
        "h1_example_trajectories.csv",
        "h1_pass_through_examples.png",
        "h2_oracle_auc.png",
        "h3_reference_check.csv",
        "h4_score_scale.csv",
        "h5_clean_month_diagnostics.csv",
        "h8_missingness_auc.csv",
    ]
    existing = [name for name in paths if (DIAGNOSTICS_DIR / name).exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite diagnostic outputs: " + ", ".join(existing)
        )


def reproduce_reference_table() -> pd.DataFrame:
    if not SAVED_RESULTS.is_file():
        raise FileNotFoundError(f"Saved synthetic results are missing: {SAVED_RESULTS}")
    results = pd.read_csv(SAVED_RESULTS)
    required = {
        "scenario",
        "method",
        "severity_sd",
        "replicate",
        "seed",
        "roc_auc",
    }
    if required - set(results.columns):
        raise ValueError(f"Synthetic result file lacks: {sorted(required - set(results.columns))}")
    if sorted(results["seed"].unique().tolist()) != list(range(42, 52)):
        raise ValueError("Saved synthetic results do not contain seeds 42-51.")

    expected_rows = []
    for method in EXPECTED:
        method_name = "Corrected 16/48" if method == "LSTM 16/48" else method
        for scenario, target in EXPECTED[method].items():
            if scenario == "composite":
                continue
            subset = results.loc[
                results["method"].eq(method_name) & results["scenario"].eq(scenario)
            ]
            if subset.empty:
                raise ValueError(f"No saved scores for {method_name}/{scenario}.")
            value = float(subset["roc_auc"].mean())
            if not np.isclose(value, target, atol=1e-12, rtol=0):
                raise ValueError(
                    f"Saved {method_name}/{scenario} mean {value:.12f} "
                    f"does not match expected {target:.12f}."
                )
        means = {
            scenario: float(
                results.loc[
                    results["method"].eq(method_name)
                    & results["scenario"].eq(scenario),
                    "roc_auc",
                ].mean()
            )
            for scenario in (
                "point_anomaly",
                "sudden_persistent_step",
                "gradual_growth",
            )
        }
        composite = (
            0.25 * means["point_anomaly"]
            + 0.25 * means["sudden_persistent_step"]
            + 0.5 * means["gradual_growth"]
        )
        expected_rows.append(
            {
                "method": method,
                **means,
                "composite_0_25_0_25_0_50": composite,
                "point_vs_seasonal": np.nan,
                "step_vs_seasonal": np.nan,
                "growth_vs_seasonal": np.nan,
                "composite_vs_seasonal": np.nan,
            }
        )
    table = pd.DataFrame(expected_rows)
    seasonal = table.loc[table["method"].eq("Seasonal baseline")].iloc[0]
    for index, row in table.iterrows():
        for scenario, col in (
            ("point_anomaly", "point_vs_seasonal"),
            ("sudden_persistent_step", "step_vs_seasonal"),
            ("gradual_growth", "growth_vs_seasonal"),
            ("composite_0_25_0_25_0_50", "composite_vs_seasonal"),
        ):
            table.loc[index, col] = row[scenario] - seasonal[scenario]

    table.to_csv(DIAGNOSTICS_DIR / "table_reproduction.csv", index=False)
    print("Reference table reproduced from saved per-seed scores:")
    print(
        table[["method", "point_anomaly", "sudden_persistent_step",
               "gradual_growth", "composite_0_25_0_25_0_50"]]
        .to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    return table


def load_inputs_and_model():
    frame, windows = experiment.load_frame_and_windows()
    train_inputs, train_sanitization = experiment.sanitize_inputs(windows["X_train"])
    val_inputs, val_sanitization = experiment.sanitize_inputs(windows["X_val"])
    experiment.verify_mask_contract(windows)
    targets = windows["y_val"].copy()
    masks = windows["mask_val"]
    targets[masks == 0] = 0.0
    if not np.array_equal(val_inputs[..., :7], targets):
        raise ValueError("Sanitized validation inputs and masked targets do not align.")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    required_config = {
        "latent_size": 16,
        "hidden_size": 48,
        "dropout": 0.2,
        "learning_rate": 0.001,
        "seed": 42,
        "best_epoch": 31,
    }
    for key, value in required_config.items():
        if metadata.get(key) != value:
            raise ValueError(
                f"Selected checkpoint metadata mismatch: {key}={metadata.get(key)!r}; "
                f"expected {value!r}."
            )
    model = experiment.LeakageSafeLSTMAutoencoder(hidden_size=48, latent_size=16)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    if model.training or model.latent_dropout.training:
        raise AssertionError("Dropout must be disabled at inference.")
    lake_ids = sorted(frame["GL_ID"].astype(str).unique().tolist())
    if len(lake_ids) != len(windows["X_val"]):
        raise ValueError("Validation window order cannot be matched to lake IDs.")
    ordered = frame.sort_values(["GL_ID", "_parsed_date"]).reset_index(drop=True)
    groups = [g for _, g in ordered.groupby("GL_ID", sort=True)]
    if [str(g["GL_ID"].iloc[0]) for g in groups] != lake_ids:
        raise AssertionError("Lake ordering differs from validation window ordering.")
    seasonal, fallbacks = point_protocol.make_seasonal_baseline(frame, lake_ids)
    stds = point_protocol.observed_training_stds(frame)
    base_prediction = experiment.predict(model, val_inputs)
    clean_seasonal_score = np.mean(
        [
            float(x)
            for x in [
                np.nanmean(
                    np.where(
                        masks[..., :4].astype(bool),
                        (base_prediction[..., :4] - targets[..., :4]) ** 2,
                        np.nan,
                    )
                )
            ]
        ]
    )
    saved_inference = pd.read_csv(EXPERIMENT_DIR / "synthetic_results.csv")
    if set(saved_inference["method"].unique()) < {"Corrected 16/48", "Seasonal baseline"}:
        raise ValueError("Saved synthetic output lacks selected model or comparator.")
    checks = {
        "reproduced_reference_table": True,
        "checkpoint": str(CHECKPOINT.relative_to(PROJECT_ROOT)),
        "checkpoint_configuration": required_config,
        "checkpoint_best_validation_epoch": int(metadata["best_epoch"]),
        "train_split_years": [2019, 2020, 2021, 2022],
        "validation_year": 2023,
        "input_features": 9,
        "reconstruction_targets": 7,
        "score_features": FEATURE_NAMES,
        "dropout_disabled_at_inference": True,
        "input_standardized_values": "existing model_ready.csv; scalers.csv fitted only on 2019-2022",
        "satellite_missing_inputs_zeroed_in_memory": True,
        "satellite_target_masks_preserved": True,
        "s1_missing_months_in_train_windows": train_sanitization["s1_missing_months"],
        "s2_missing_months_in_train_windows": train_sanitization["s2_missing_months"],
        "s1_missing_months_in_validation_windows": val_sanitization["s1_missing_months"],
        "s2_missing_months_in_validation_windows": val_sanitization["s2_missing_months"],
        "seasonal_2023_reference_years": [2019, 2020, 2021, 2022],
        "seasonal_reference_fallbacks": fallbacks,
        "feature_standard_deviations_for_injections": stds,
        "clean_validation_lstm_satellite_mse": clean_seasonal_score,
        "rows_2024_2025_used_for_selection": False,
    }
    import json

    (DIAGNOSTICS_DIR / "step0_checks.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    return frame, windows, val_inputs, targets, masks, model, base_prediction, seasonal, stds, lake_ids


def safe_square_mean(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    feature_scale: np.ndarray | None = None,
) -> np.ndarray:
    observed = mask.astype(bool)
    errors = np.where(observed, prediction - target, 0.0)
    if feature_scale is not None:
        errors = errors / np.maximum(feature_scale, 1e-6)
    squared = errors**2
    axes = (1,) if observed.ndim == 2 else (1, 2)
    counts = observed.sum(axis=axes)
    sums = squared.sum(axis=axes)
    if np.any(counts == 0):
        raise ValueError("At least one lake has no valid satellite feature in a scored month.")
    return sums / counts


def selected_month_scores(pred, targets, masks, months, scale=None):
    values = []
    for lake_index, month_index in enumerate(months):
        values.append(
            safe_square_mean(
                pred[lake_index, month_index : month_index + 1, :4],
                targets[lake_index, month_index : month_index + 1, :4],
                masks[lake_index, month_index : month_index + 1, :4],
                scale[lake_index, month_index : month_index + 1]
                if scale is not None
                else None,
            )[0]
        )
    return np.asarray(values)


def period_scores(pred, targets, masks, scale=None):
    return np.asarray(
        [
            safe_square_mean(
                pred[i : i + 1, 6:12, :4],
                targets[i : i + 1, 6:12, :4],
                masks[i : i + 1, 6:12, :4],
                scale[i, 6:12] if scale is not None else None,
            )[0]
            for i in range(len(pred))
        ]
    )


def auc_rows(
    rows: list[dict],
    *,
    scenario: str,
    replicate: int,
    seed: int,
    anomaly_type: str,
    severity: int,
    labels: np.ndarray,
    lake_ids: list[str],
    score_sets: dict[str, np.ndarray],
    event_months: np.ndarray,
    observed_months: np.ndarray,
) -> None:
    included = labels >= 0
    for method, lake_scores in score_sets.items():
        if len(lake_scores) != len(labels):
            raise ValueError(f"{method} score count does not match the labels.")
        auc = float(roc_auc_score(labels[included], lake_scores[included]))
        for i in np.flatnonzero(included):
            lake_id = lake_ids[i]
            rows.append(
                {
                    "scenario": scenario,
                    "replicate": replicate + 1,
                    "seed": seed,
                    "anomaly_type": anomaly_type,
                    "severity_sd": severity,
                    "method": method,
                    "lake_id": lake_id,
                    "is_anomaly": int(labels[i]),
                    "score": float(lake_scores[i]),
                    "roc_auc_group": auc,
                    "event_month_index": int(event_months[i]),
                    "observed_satellite_months_scored": int(observed_months[i]),
                }
            )


def assignments_for_point(replicate: int, masks: np.ndarray):
    rng = np.random.default_rng(point_protocol.SEED + replicate)
    assignments = point_protocol.choose_cases(rng, masks)
    months = point_protocol.select_scoring_months(rng, assignments, masks)
    return assignments, months


def point_scenario(
    replicate,
    val_inputs,
    targets,
    masks,
    model,
    clean_prediction,
    seasonal,
    stds,
    lake_ids,
    rows,
    pass_rows,
    trajectory_rows,
):
    seed = point_protocol.SEED + replicate
    assignments, scoring_months = assignments_for_point(replicate, masks)
    modified_inputs, modified_targets = point_protocol.inject_anomalies(
        val_inputs, targets, assignments, stds
    )
    injected_prediction = experiment.predict(model, modified_inputs)
    original_prediction = clean_prediction
    months = scoring_months
    base_scores = selected_month_scores(
        injected_prediction, modified_targets, masks, months
    )
    oracle_scores = selected_month_scores(
        original_prediction, modified_targets, masks, months
    )
    seasonal_scores = selected_month_scores(
        seasonal, modified_targets[..., :4], masks[..., :4], months
    )

    assigned = {int(a["lake_index"]): a for a in assignments}
    for assignment in assignments:
        lake = int(assignment["lake_index"])
        month = int(assignment["month_index"])
        feature_pair = FEATURE_PAIRS[str(assignment["anomaly_type"])]
        for feature in feature_pair:
            delta = float(modified_targets[lake, month, feature] - targets[lake, month, feature])
            if delta == 0:
                continue
            pass_rows.append(
                {
                    "scenario": "point_anomaly",
                    "replicate": replicate + 1,
                    "seed": seed,
                    "lake_id": lake_ids[lake],
                    "anomaly_type": assignment["anomaly_type"],
                    "severity_sd": int(assignment["size_sd"]),
                    "month": month + 1,
                    "feature": FEATURE_NAMES[feature],
                    "pass_through": float(
                        (injected_prediction[lake, month, feature]
                         - original_prediction[lake, month, feature]) / delta
                    ),
                }
            )
    for case in {(str(a["anomaly_type"]), int(a["size_sd"])) for a in assignments}:
        anomaly_type, severity = case
        positive = np.asarray(
            [
                int(a["lake_index"])
                for a in assignments
                if (str(a["anomaly_type"]), int(a["size_sd"])) == case
            ],
            dtype=int,
        )
        labels = np.full(len(lake_ids), -1, dtype=int)
        labels[[i for i in range(len(lake_ids)) if i not in assigned]] = 0
        labels[positive] = 1
        case_months = np.full(len(lake_ids), -1, dtype=int)
        for a in assignments:
            if (str(a["anomaly_type"]), int(a["size_sd"])) == case:
                case_months[int(a["lake_index"])] = int(a["month_index"])
        auc_rows(
            rows,
            scenario="point_anomaly",
            replicate=replicate,
            seed=seed,
            anomaly_type=anomaly_type,
            severity=severity,
            labels=labels,
            lake_ids=lake_ids,
            score_sets={
                "LSTM 16/48": base_scores,
                "LSTM oracle clean-input": oracle_scores,
                "Seasonal baseline (2019-2022 ref)": seasonal_scores,
            },
            event_months=case_months,
            observed_months=masks[
                np.arange(len(months)), months, :4
            ].astype(bool).any(axis=1),
        )


def step_scenario(
    replicate,
    val_inputs,
    targets,
    masks,
    model,
    clean_prediction,
    seasonal,
    stds,
    lake_ids,
    rows,
    pass_rows,
    trajectory_rows,
):
    seed = experiment.SYNTHETIC_SEED + replicate
    rng = np.random.default_rng(seed)
    cases = list(point_protocol.product(point_protocol.ANOMALY_TYPES, point_protocol.SIZES_SD))
    counts = np.full(len(cases), 5, dtype=int)
    counts[rng.choice(len(cases), size=4, replace=False)] += 1
    order = rng.permutation(len(cases))
    chosen = set()
    assignments = []
    for case_index in order:
        anomaly_type, severity = cases[case_index]
        pair = FEATURE_PAIRS[anomaly_type]
        eligible = ((masks[:, 6:12, pair[0]] == 1) & (masks[:, 6:12, pair[1]] == 1)).any(axis=1)
        available = np.asarray([i for i in np.flatnonzero(eligible) if i not in chosen], dtype=int)
        selected = rng.choice(available, size=int(counts[case_index]), replace=False)
        for lake_index in selected:
            direction = -1 if anomaly_type == "water_drop" else 1
            if anomaly_type == "vv_vh_shift":
                direction = int(rng.choice((-1, 1)))
            assignments.append(
                {"lake_index": int(lake_index), "anomaly_type": anomaly_type,
                 "size_sd": int(severity), "direction": direction}
            )
            chosen.add(int(lake_index))

    changed_inputs = val_inputs.copy()
    changed_targets = targets.copy()
    case_lakes = {}
    for a in assignments:
        lake = int(a["lake_index"])
        pair = FEATURE_PAIRS[str(a["anomaly_type"])]
        case_lakes.setdefault((str(a["anomaly_type"]), int(a["size_sd"])), []).append(lake)
        for month in range(6, 12):
            if masks[lake, month, pair[0]] != 1:
                continue
            for feature in pair:
                delta = (
                    int(a["direction"])
                    * int(a["size_sd"])
                    * stds[experiment.FEATURES[feature]]
                )
                changed_inputs[lake, month, feature] += delta
                changed_targets[lake, month, feature] += delta

    injected_prediction = experiment.predict(model, changed_inputs)
    base_scores = period_scores(injected_prediction, changed_targets, masks)
    oracle_scores = period_scores(clean_prediction, changed_targets, masks)
    seasonal_scores = period_scores(
        seasonal, changed_targets[..., :4], masks[..., :4]
    )
    assigned_by_lake = {int(a["lake_index"]): a for a in assignments}
    for a in assignments:
        lake = int(a["lake_index"])
        pair = FEATURE_PAIRS[str(a["anomaly_type"])]
        for month in range(6, 12):
            if masks[lake, month, pair[0]] != 1:
                continue
            for feature in pair:
                delta = float(changed_targets[lake, month, feature] - targets[lake, month, feature])
                if delta == 0:
                    continue
                pass_rows.append(
                    {
                        "scenario": "sudden_persistent_step",
                        "replicate": replicate + 1, "seed": seed,
                        "lake_id": lake_ids[lake], "anomaly_type": a["anomaly_type"],
                        "severity_sd": int(a["size_sd"]), "month": month + 1,
                        "feature": FEATURE_NAMES[feature],
                        "pass_through": float((injected_prediction[lake, month, feature]
                                               - clean_prediction[lake, month, feature]) / delta),
                    }
                )
    for (anomaly_type, severity), positive in case_lakes.items():
        labels = np.full(len(lake_ids), -1, dtype=int)
        labels[[i for i in range(len(lake_ids)) if i not in chosen]] = 0
        labels[np.asarray(positive, dtype=int)] = 1
        event_months = np.full(len(lake_ids), -1, dtype=int)
        event_months[labels == 1] = 6
        auc_rows(
            rows, scenario="sudden_persistent_step", replicate=replicate, seed=seed,
            anomaly_type=anomaly_type, severity=severity, labels=labels,
            lake_ids=lake_ids,
            score_sets={"LSTM 16/48": base_scores,
                        "LSTM oracle clean-input": oracle_scores,
                        "Seasonal baseline (2019-2022 ref)": seasonal_scores},
            event_months=event_months,
            observed_months=masks[:, 6:12, :4].astype(bool).any(axis=2).sum(axis=1),
        )


def growth_scenario(
    replicate,
    val_inputs,
    targets,
    masks,
    model,
    clean_prediction,
    seasonal,
    stds,
    lake_ids,
    rows,
    pass_rows,
    trajectory_rows,
):
    seed = growth_protocol.SEED + replicate
    rng = np.random.default_rng(seed)
    assignments = growth_protocol.choose_cases(rng, masks)
    changed_inputs, changed_targets = growth_protocol.inject_growth(
        val_inputs, targets, masks, assignments, stds
    )
    injected_prediction = experiment.predict(model, changed_inputs)
    base_scores = period_scores(injected_prediction, changed_targets, masks)
    oracle_scores = period_scores(clean_prediction, changed_targets, masks)
    seasonal_scores = period_scores(
        seasonal, changed_targets[..., :4], masks[..., :4]
    )
    case_lakes = {}
    ramp = np.linspace(0.0, 1.0, len(growth_protocol.RAMP_MONTHS), dtype=np.float32)
    for a in assignments:
        lake = int(a["lake_index"])
        severity = int(a["size_sd"])
        case_lakes.setdefault(severity, []).append(lake)
        for ramp_index, month in enumerate(growth_protocol.RAMP_MONTHS):
            if masks[lake, month, 0] != 1:
                continue
            for feature in (0, 1):
                delta = float(ramp[ramp_index] * severity * stds[experiment.FEATURES[feature]])
                if delta == 0:
                    continue
                ratio = float(
                    (injected_prediction[lake, month, feature]
                     - clean_prediction[lake, month, feature]) / delta
                )
                pass_rows.append(
                    {
                        "scenario": "gradual_growth", "replicate": replicate + 1,
                        "seed": seed, "lake_id": lake_ids[lake],
                        "anomaly_type": "water_growth", "severity_sd": severity,
                        "month": month + 1, "feature": FEATURE_NAMES[feature],
                        "pass_through": ratio,
                    }
                )
                if feature == 1:
                    for t in range(12):
                        trajectory_rows.append(
                            {
                                "replicate": replicate + 1, "seed": seed,
                                "lake_id": lake_ids[lake], "severity_sd": severity,
                                "month": t + 1, "feature": FEATURE_NAMES[feature],
                                "clean_target": float(targets[lake, t, feature]),
                                "injected_target": float(changed_targets[lake, t, feature]),
                                "clean_reconstruction": float(clean_prediction[lake, t, feature]),
                                "injected_reconstruction": float(injected_prediction[lake, t, feature]),
                                "pass_through": ratio if t == month else np.nan,
                            }
                        )
    for severity, positive in case_lakes.items():
        assigned_lakes = {int(a["lake_index"]) for a in assignments}
        labels = np.full(len(lake_ids), -1, dtype=int)
        labels[[i for i in range(len(lake_ids)) if i not in assigned_lakes]] = 0
        labels[np.asarray(positive, dtype=int)] = 1
        event_months = np.full(len(lake_ids), -1, dtype=int)
        event_months[labels == 1] = 6
        auc_rows(
            rows, scenario="gradual_growth", replicate=replicate, seed=seed,
            anomaly_type="water_growth", severity=severity, labels=labels,
            lake_ids=lake_ids,
            score_sets={"LSTM 16/48": base_scores,
                        "LSTM oracle clean-input": oracle_scores,
                        "Seasonal baseline (2019-2022 ref)": seasonal_scores},
            event_months=event_months,
            observed_months=masks[:, 6:12, :4].astype(bool).any(axis=2).sum(axis=1),
        )


def bootstrap_paired_differences(rows: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(92542)
    methods = [
        ("LSTM 16/48", "Seasonal baseline (2019-2022 ref)", "LSTM - seasonal"),
        ("LSTM oracle clean-input", "LSTM 16/48", "Oracle - LSTM"),
    ]
    all_lakes = np.asarray(sorted(rows["lake_id"].unique()))
    lake_to_index = {lake_id: i for i, lake_id in enumerate(all_lakes)}
    key_columns = ["scenario", "replicate", "anomaly_type", "severity_sd", "lake_id"]
    wide = rows.pivot_table(
        index=key_columns, columns="method", values="score", aggfunc="first"
    ).reset_index()
    labels = rows[key_columns + ["is_anomaly"]].drop_duplicates()
    wide = wide.merge(
        labels, on=key_columns, how="left", validate="one_to_one"
    )
    case_groups = []
    for key, case in wide.groupby(
        ["scenario", "replicate", "anomaly_type", "severity_sd"], sort=False
    ):
        case = case.sort_values("lake_id")
        ids = case["lake_id"].astype(str).to_numpy()
        case_groups.append(
            {
                "scenario": str(key[0]),
                "lake_indices": np.asarray([lake_to_index[x] for x in ids]),
                "labels": case["is_anomaly"].to_numpy(dtype=int),
                "scores": {
                    method: case[method].to_numpy(dtype=float)
                    for method in ("LSTM 16/48", "LSTM oracle clean-input",
                                   "Seasonal baseline (2019-2022 ref)")
                },
            }
        )

    def weighted_auc(labels_array, scores_array, weights):
        positive = labels_array == 1
        negative = labels_array == 0
        positive_weight = float(weights[positive].sum())
        negative_weight = float(weights[negative].sum())
        if positive_weight == 0 or negative_weight == 0:
            return np.nan
        unique, inverse = np.unique(scores_array, return_inverse=True)
        positive_by_score = np.bincount(
            inverse, weights=weights * positive, minlength=len(unique)
        )
        negative_by_score = np.bincount(
            inverse, weights=weights * negative, minlength=len(unique)
        )
        negative_before = np.cumsum(negative_by_score) - negative_by_score
        numerator = np.sum(
            positive_by_score * (negative_before + 0.5 * negative_by_score)
        )
        return float(numerator / (positive_weight * negative_weight))

    # Check the weighted rank implementation against sklearn on the observed data.
    for case in case_groups:
        unit_weights = np.ones(len(case["labels"]), dtype=float)
        for left, right, _ in methods:
            test_value = weighted_auc(
                case["labels"], case["scores"][left], unit_weights
            )
            reference_value = roc_auc_score(
                case["labels"], case["scores"][left]
            )
            if not np.isclose(test_value, reference_value, atol=1e-12):
                raise AssertionError("Weighted bootstrap AUC differs from sklearn ROC-AUC.")

    point_differences = {name: [] for name in (
        "point_anomaly", "sudden_persistent_step", "gradual_growth"
    )}
    for case in case_groups:
        for left, right, contrast in methods:
            difference = (
                roc_auc_score(case["labels"], case["scores"][left])
                - roc_auc_score(case["labels"], case["scores"][right])
            )
            point_differences.setdefault((contrast, case["scenario"]), []).append(
                float(difference)
            )

    bootstrap_values = {
        (contrast, scope): []
        for _, _, contrast in methods
        for scope in ("point_anomaly", "sudden_persistent_step",
                      "gradual_growth", "composite")
    }
    for _ in range(BOOTSTRAP_REPEATS):
        sample_counts = np.bincount(
            rng.integers(0, len(all_lakes), size=len(all_lakes)),
            minlength=len(all_lakes),
        )
        differences_by_scenario = {
            contrast: {
                scenario: [] for scenario in (
                    "point_anomaly", "sudden_persistent_step", "gradual_growth"
                )
            }
            for _, _, contrast in methods
        }
        for case in case_groups:
            weights = sample_counts[case["lake_indices"]].astype(float)
            if not np.any(weights > 0):
                continue
            scenario = case["scenario"]
            for left, right, contrast in methods:
                auc_left = weighted_auc(
                    case["labels"], case["scores"][left], weights
                )
                auc_right = weighted_auc(
                    case["labels"], case["scores"][right], weights
                )
                if np.isfinite(auc_left) and np.isfinite(auc_right):
                    differences_by_scenario[contrast][scenario].append(
                        auc_left - auc_right
                    )
        for _, _, contrast in methods:
            scenario_means = {
                scenario: float(np.mean(values))
                for scenario, values in differences_by_scenario[contrast].items()
                if values
            }
            for scenario, value in scenario_means.items():
                bootstrap_values[(contrast, scenario)].append(value)
            if len(scenario_means) == 3:
                bootstrap_values[(contrast, "composite")].append(
                    0.25 * scenario_means["point_anomaly"]
                    + 0.25 * scenario_means["sudden_persistent_step"]
                    + 0.5 * scenario_means["gradual_growth"]
                )

    output = []
    for _, _, contrast in methods:
        for scope in ("point_anomaly", "sudden_persistent_step",
                      "gradual_growth", "composite"):
            samples = np.asarray(bootstrap_values[(contrast, scope)])
            if scope == "composite":
                point_estimate = (
                    0.25 * np.mean(point_differences[(contrast, "point_anomaly")])
                    + 0.25 * np.mean(point_differences[(contrast, "sudden_persistent_step")])
                    + 0.5 * np.mean(point_differences[(contrast, "gradual_growth")])
                )
            else:
                point_estimate = float(np.mean(point_differences[(contrast, scope)]))
            output.append(
                {
                    "scope": scope,
                    "anomaly_type": "all types/severities" if scope != "composite" else "weighted scenario composite",
                    "severity_sd": "all",
                    "contrast": contrast,
                    "paired_auc_difference": point_estimate,
                    "bootstrap_ci_2_5": float(np.quantile(samples, 0.025)),
                    "bootstrap_ci_97_5": float(np.quantile(samples, 0.975)),
                    "bootstrap_replicates": len(samples),
                    "resampling_unit": "lake ID; same lake resample shared across synthetic seeds",
                }
            )
    return pd.DataFrame(output)


def draw_h1(pass_df, trajectory_df, lake_ids):
    growth = pass_df.loc[
        pass_df["scenario"].eq("gradual_growth")
        & pass_df["severity_sd"].eq(1)
        & pass_df["feature"].eq("S2_water_area_km2")
    ]
    lake_rank = growth.groupby("lake_id")["pass_through"].mean().sort_values()
    chosen = list(lake_rank.head(5).index) + list(lake_rank.tail(5).index)
    chosen_df = trajectory_df.loc[
        trajectory_df["lake_id"].isin(chosen)
        & trajectory_df["severity_sd"].eq(1)
    ]
    chosen_df = chosen_df.sort_values(["lake_id", "seed"]).drop_duplicates(["lake_id", "month"])
    fig, axes = plt.subplots(5, 2, figsize=(15, 17), sharex=True)
    for ax, lake_id in zip(axes.flat, chosen):
        subset = chosen_df.loc[chosen_df["lake_id"].eq(lake_id)]
        if subset.empty:
            ax.text(0.5, 0.5, "No stored trajectory", ha="center", va="center")
            continue
        ax.plot(subset["month"], subset["clean_target"], "o-", label="Clean target", lw=1.2)
        ax.plot(subset["month"], subset["injected_target"], "o-", label="Injected target", lw=1.2)
        ax.plot(subset["month"], subset["clean_reconstruction"], "s--", label="Clean-input reconstruction", lw=1.0)
        ax.plot(subset["month"], subset["injected_reconstruction"], "s--", label="Injected-input reconstruction", lw=1.0)
        mean_ratio = float(growth.loc[growth["lake_id"].eq(lake_id), "pass_through"].mean())
        ax.set_title(f"{lake_id} — mean pass-through {mean_ratio:.2f}")
        ax.grid(alpha=0.25)
    for ax in axes[-1, :]:
        ax.set_xlabel("2023 month")
    for ax in axes[:, 0]:
        ax.set_ylabel("Standardized water-area feature")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncols=2)
    fig.suptitle(
        "H1: gradual-growth reconstruction pass-through examples (5 low, 5 high)",
        y=1.025,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(DIAGNOSTICS_DIR / "h1_pass_through_examples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_h2(summary):
    subset = summary.loc[
        summary["contrast"].eq("Oracle - LSTM")
        & summary["scope"].isin(["point_anomaly", "sudden_persistent_step", "gradual_growth"])
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    positions = np.arange(len(subset))
    values = subset["paired_auc_difference"].to_numpy()
    errors = np.vstack(
        [
            values - subset["bootstrap_ci_2_5"].to_numpy(),
            subset["bootstrap_ci_97_5"].to_numpy() - values,
        ]
    )
    ax.errorbar(positions, values, yerr=errors, fmt="o", capsize=4, color="#215a8e")
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set_xticks(positions, subset["scope"], rotation=15)
    ax.set_ylabel("Paired ROC-AUC gain (oracle − normal input)")
    ax.set_title("H2: oracle reconstruction scores against injected targets")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(DIAGNOSTICS_DIR / "h2_oracle_auc.png", dpi=180)
    plt.close(fig)


def main():
    ensure_new_outputs()
    reproduce_reference_table()
    (
        frame,
        windows,
        inputs,
        targets,
        masks,
        model,
        clean_prediction,
        seasonal,
        stds,
        lake_ids,
    ) = load_inputs_and_model()

    raw_rows: list[dict] = []
    pass_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    for replicate in range(REPEATS):
        point_scenario(
            replicate, inputs, targets, masks, model, clean_prediction, seasonal,
            stds, lake_ids, raw_rows, pass_rows, trajectory_rows
        )
        step_scenario(
            replicate, inputs, targets, masks, model, clean_prediction, seasonal,
            stds, lake_ids, raw_rows, pass_rows, trajectory_rows
        )
        growth_scenario(
            replicate, inputs, targets, masks, model, clean_prediction, seasonal,
            stds, lake_ids, raw_rows, pass_rows, trajectory_rows
        )
        print(f"Recomputed shared synthetic assignments, seed={SEED + replicate}.")

    paired = pd.DataFrame(raw_rows)
    paired.to_csv(DIAGNOSTICS_DIR / "paired_lake_scores.csv", index=False)
    passthrough = pd.DataFrame(pass_rows)
    passthrough.to_csv(DIAGNOSTICS_DIR / "pass_through.csv", index=False)
    trajectories = pd.DataFrame(trajectory_rows)
    trajectories.to_csv(DIAGNOSTICS_DIR / "h1_example_trajectories.csv", index=False)

    by_method = (
        paired.drop_duplicates(
            ["scenario", "replicate", "anomaly_type", "severity_sd", "method"]
        )
        .groupby(["scenario", "method"])["roc_auc_group"]
        .mean()
        .unstack("method")
    )
    reference = pd.read_csv(DIAGNOSTICS_DIR / "table_reproduction.csv")
    for method_name, method_col in (
        ("LSTM 16/48", "LSTM 16/48"),
        ("Seasonal baseline", "Seasonal baseline (2019-2022 ref)"),
    ):
        for scenario in ("point_anomaly", "sudden_persistent_step", "gradual_growth"):
            expected = float(
                reference.loc[reference["method"].eq(method_name), scenario].iloc[0]
            )
            actual = float(by_method.loc[scenario, method_col])
            if not np.isclose(actual, expected, atol=1e-6, rtol=0):
                raise ValueError(
                    f"Recreated {method_name}/{scenario}={actual:.8f}; "
                    f"saved table says {expected:.8f}. Stop before interpretation."
                )

    bootstrap = bootstrap_paired_differences(paired)
    summary = (
        paired.drop_duplicates(
            ["scenario", "replicate", "anomaly_type", "severity_sd", "method"]
        )
        .groupby(["scenario", "anomaly_type", "severity_sd", "method"], as_index=False)
        .agg(
            mean_auc=("roc_auc_group", "mean"),
            seed_sd=("roc_auc_group", "std"),
            replicates=("roc_auc_group", "count"),
        )
    )
    summary.to_csv(DIAGNOSTICS_DIR / "synthetic_auc_by_severity.csv", index=False)
    bootstrap.to_csv(DIAGNOSTICS_DIR / "paired_auc_summary.csv", index=False)
    passthrough.to_csv(DIAGNOSTICS_DIR / "pass_through.csv", index=False)
    draw_h1(passthrough, trajectories, lake_ids)
    draw_h2(bootstrap)

    h1_summary = (
        passthrough.groupby(["scenario", "anomaly_type", "severity_sd", "feature"])
        ["pass_through"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
    )
    h1_summary.to_csv(DIAGNOSTICS_DIR / "pass_through_summary.csv", index=False)
    print("Finished base-checkpoint diagnostics and paired bootstrap.")


if __name__ == "__main__":
    main()
