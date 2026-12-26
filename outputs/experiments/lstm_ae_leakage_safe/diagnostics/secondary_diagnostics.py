"""Evaluate seasonal reference, residual scaling, clean errors, gaps, and hiding.

This script uses only the selected checkpoint, 2019-2022 training data, and
2023 validation/synthetic scenarios. It writes only into this directory.
"""

from __future__ import annotations

from pathlib import Path
import sys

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

import diagnose_gap as diagnostic
import run_experiment as experiment
import synthetic_anomaly_test as point_protocol
import synthetic_growth_test as growth_protocol
from seasonal_score import calculate_scores as seasonal_scores_from_frame


OUTPUT_NAMES = (
    "h3_reference_check.csv",
    "h4_score_scale.csv",
    "h4_month_scale_sample_counts.csv",
    "h5_clean_2023_errors.csv",
    "h5_month_diagnostics.csv",
    "h5_lake_diagnostics.csv",
    "h8_missingness_auc.csv",
    "h10_hide_month_auc.csv",
)


def load_context():
    frame, windows = experiment.load_frame_and_windows()
    train_inputs, _ = experiment.sanitize_inputs(windows["X_train"])
    val_inputs, _ = experiment.sanitize_inputs(windows["X_val"])
    masks = windows["mask_val"]
    val_targets = windows["y_val"].copy()
    val_targets[masks == 0] = 0.0
    lake_ids = sorted(frame["GL_ID"].astype(str).unique().tolist())
    checkpoint = torch.load(
        EXPERIMENT_DIR / "checkpoints" / "latent16_hidden48.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = experiment.LeakageSafeLSTMAutoencoder(hidden_size=48, latent_size=16)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    seasonal, _ = point_protocol.make_seasonal_baseline(frame, lake_ids)
    stds = point_protocol.observed_training_stds(frame)
    return frame, windows, train_inputs, val_inputs, val_targets, masks, lake_ids, model, seasonal, stds


def score_feature_rows(pred, target, mask):
    observed = mask[..., :4].astype(bool)
    squared = np.where(observed, (pred[..., :4] - target[..., :4]) ** 2, np.nan)
    count = observed.sum(axis=2)
    return np.divide(
        np.nansum(squared, axis=2),
        count,
        out=np.full(count.shape, np.nan, dtype=float),
        where=count > 0,
    )


def h3_reference_check(frame, lake_ids, seasonal):
    reference, fallback = point_protocol.make_seasonal_baseline(frame, lake_ids)
    difference = np.abs(reference - seasonal)
    rows = []
    for feature_index, feature in enumerate(experiment.SATELLITE_FEATURES):
        rows.append(
            {
                "feature": feature,
                "max_abs_difference_from_training_only_2023_reference": float(
                    difference[..., feature_index].max()
                ),
                "fallback_count": int(fallback[feature]),
                "reference_years": "2019-2022",
                "2024_2025_used": False,
            }
        )
    pd.DataFrame(rows).to_csv(DIAGNOSTICS_DIR / "h3_reference_check.csv", index=False)


def compute_training_scales(frame, lake_ids, model):
    inputs, targets, masks, metadata = experiment.build_yearly_score_arrays(frame, lake_ids)
    train_selector = metadata["year"].between(2019, 2022).to_numpy()
    window_selector = np.repeat(train_selector.reshape(-1, 12).all(axis=1), 12)
    # The metadata rows are month-major within each window; reduce to window IDs.
    window_years = np.asarray(
        [int(metadata.iloc[i]["year"]) for i in range(0, len(metadata), 12)]
    )
    keep_windows = np.isin(window_years, (2019, 2020, 2021, 2022))
    train_inputs = inputs[keep_windows]
    train_targets = targets[keep_windows]
    train_masks = masks[keep_windows]
    train_meta = metadata.loc[keep_windows.repeat(12)].reset_index(drop=True)
    pred = experiment.predict(model, train_inputs)
    residual = pred[..., :4] - train_targets[..., :4]
    valid = train_masks[..., :4].astype(bool)
    lake_index = {lake_id: i for i, lake_id in enumerate(lake_ids)}
    overall = np.ones((len(lake_ids), 12, 4), dtype=float)
    monthly = np.ones_like(overall)
    counts = np.zeros_like(overall, dtype=int)

    per_lake_sum = np.zeros((len(lake_ids), 4), dtype=float)
    per_lake_count = np.zeros((len(lake_ids), 4), dtype=int)
    per_month_sum = np.zeros((len(lake_ids), 12, 4), dtype=float)
    for window_index in range(len(train_inputs)):
        for month_index in range(12):
            meta_row = train_meta.iloc[window_index * 12 + month_index]
            li = lake_index[str(meta_row["GL_ID"])]
            calendar_month = int(meta_row["month"]) - 1
            observed = valid[window_index, month_index]
            squared = residual[window_index, month_index] ** 2
            per_lake_sum[li] += np.where(observed, squared, 0.0)
            per_lake_count[li] += observed
            per_month_sum[li, calendar_month] += np.where(observed, squared, 0.0)
            counts[li, calendar_month] += observed

    if np.any(per_lake_count == 0):
        raise ValueError("A lake-feature has no training residual for scaling.")
    overall_scale = np.sqrt(per_lake_sum / per_lake_count)
    if np.any(overall_scale <= 0):
        raise ValueError("A lake-feature training residual scale is zero.")
    overall[:] = overall_scale[:, None, :]
    monthly_scale = np.sqrt(
        per_month_sum / np.maximum(counts, 1)
    )
    enough = counts >= 2
    monthly[:] = np.where(enough, monthly_scale, overall)
    return overall, monthly, counts, overall_scale


def scaled_scores(pred, targets, masks, scales, months):
    scores = np.full(len(targets), np.nan, dtype=float)
    for lake_index, month_index in enumerate(months):
        valid = masks[lake_index, month_index, :4].astype(bool)
        if not valid.any():
            raise ValueError("Scoring month has no observed satellite features.")
        residual = (
            pred[lake_index, month_index, :4]
            - targets[lake_index, month_index, :4]
        )
        scores[lake_index] = np.mean(
            (residual[valid] / scales[lake_index, month_index, valid]) ** 2
        )
    return scores


def scaled_period_scores(pred, targets, masks, scales):
    scores = np.full(len(targets), np.nan, dtype=float)
    for lake_index in range(len(targets)):
        valid = masks[lake_index, 6:12, :4].astype(bool)
        residual = pred[lake_index, 6:12, :4] - targets[lake_index, 6:12, :4]
        scale = scales[lake_index, 6:12]
        if valid.sum() == 0:
            raise ValueError("No observed satellite targets in scored period.")
        scores[lake_index] = np.square(
            np.where(valid, residual / scale, 0.0)
        ).sum() / valid.sum()
    return scores


def run_h4(frame, val_inputs, targets, masks, lake_ids, model, stds):
    all_scale, monthly_scale, sample_counts, _ = compute_training_scales(
        frame, lake_ids, model
    )
    saved = pd.read_csv(DIAGNOSTICS_DIR / "paired_lake_scores.csv")
    score_rows = []
    for replicate in range(diagnostic.REPEATS):
        seed = diagnostic.SEED + replicate

        rng = np.random.default_rng(point_protocol.SEED + replicate)
        assignments = point_protocol.choose_cases(rng, masks)
        months = point_protocol.select_scoring_months(rng, assignments, masks)
        modified_inputs, modified_targets = point_protocol.inject_anomalies(
            val_inputs, targets, assignments, stds
        )
        pred = experiment.predict(model, modified_inputs)
        for name, scales in (
            ("LSTM residual RMS", all_scale),
            ("LSTM residual month-RMS", monthly_scale),
        ):
            scores = scaled_scores(pred, modified_targets, masks, scales, months)
            _save_case_scores(
                score_rows, saved, "point_anomaly", replicate, name, scores
            )

        seed_growth = growth_protocol.SEED + replicate
        growth_rng = np.random.default_rng(seed_growth)
        growth_assignments = growth_protocol.choose_cases(growth_rng, masks)
        growth_inputs, growth_targets = growth_protocol.inject_growth(
            val_inputs, targets, masks, growth_assignments, stds
        )
        growth_prediction = experiment.predict(model, growth_inputs)
        for name, scales in (
            ("LSTM residual RMS", all_scale),
            ("LSTM residual month-RMS", monthly_scale),
        ):
            scores = scaled_period_scores(
                growth_prediction, growth_targets, masks, scales
            )
            _save_case_scores(
                score_rows, saved, "gradual_growth", replicate, name, scores
            )

        step_scores = _step_scaled_scores(
            replicate, val_inputs, targets, masks, model, stds,
            all_scale, monthly_scale
        )
        for name, scores in step_scores.items():
            _save_case_scores(
                score_rows, saved, "sudden_persistent_step", replicate, name, scores
            )

    scored = pd.DataFrame(score_rows)
    rows = []
    for (scenario, anomaly_type, severity, method), group in scored.groupby(
        ["scenario", "anomaly_type", "severity_sd", "method"]
    ):
        base = saved.loc[
            saved["scenario"].eq(scenario)
            & saved["anomaly_type"].eq(anomaly_type)
            & saved["severity_sd"].eq(severity)
            & saved["method"].eq("LSTM 16/48")
        ].drop_duplicates(["replicate", "roc_auc_group"])
        base_auc_by_seed = base.set_index("replicate")["roc_auc_group"]
        candidate_auc_by_seed = group.groupby("replicate")["roc_auc"].first()
        common_seeds = candidate_auc_by_seed.index.intersection(base_auc_by_seed.index)
        paired_delta = (
            candidate_auc_by_seed.loc[common_seeds]
            - base_auc_by_seed.loc[common_seeds]
        )
        rows.append(
            {
                "scenario": scenario,
                "anomaly_type": anomaly_type,
                "severity_sd": severity,
                "method": method,
                "mean_auc": float(group["roc_auc"].mean()),
                "seed_sd": float(group["roc_auc"].std(ddof=1)),
                "paired_delta_vs_raw_lstm": float(paired_delta.mean()),
            }
        )
    pd.DataFrame(rows).to_csv(DIAGNOSTICS_DIR / "h4_score_scale.csv", index=False)
    pd.DataFrame(
        [
            {
                "feature": feature,
                "median_monthly_sample_count": int(np.median(sample_counts[:, :, i])),
                "min_monthly_sample_count": int(sample_counts[:, :, i].min()),
                "fraction_calendar_month_cells_fallback_to_all_months": float(
                    (sample_counts[:, :, i] < 2).mean()
                ),
            }
            for i, feature in enumerate(experiment.SATELLITE_FEATURES)
        ]
    ).to_csv(DIAGNOSTICS_DIR / "h4_month_scale_sample_counts.csv", index=False)


def _save_case_scores(out_rows, saved, scenario, replicate, method, scores):
    lake_ids_index = {
        str(lake_id): index
        for index, lake_id in enumerate(sorted(saved["lake_id"].astype(str).unique()))
    }
    base = saved.loc[
        saved["scenario"].eq(scenario)
        & saved["replicate"].eq(replicate + 1)
        & saved["method"].eq("LSTM 16/48")
    ]
    for (anomaly_type, severity), case in base.groupby(
        ["anomaly_type", "severity_sd"]
    ):
        out_rows.extend(
            {
                "scenario": scenario,
                "replicate": replicate + 1,
                "seed": diagnostic.SEED + replicate,
                "anomaly_type": anomaly_type,
                "severity_sd": int(severity),
                "method": method,
                "lake_id": row.lake_id,
                "is_anomaly": int(row.is_anomaly),
                "score": float(scores[lake_ids_index[row.lake_id]]),
                "roc_auc": np.nan,
            }
            for row in case.itertuples()
        )
        selected = case["lake_id"].map(
            lambda lake_id: scores[lake_ids_index[str(lake_id)]]
        ).to_numpy()
        auc = float(roc_auc_score(case["is_anomaly"], selected))
        for index in range(len(out_rows) - len(case), len(out_rows)):
            out_rows[index]["roc_auc"] = auc


def _step_scaled_scores(replicate, inputs, targets, masks, model, stds, overall, monthly):
    seed = experiment.SYNTHETIC_SEED + replicate
    rng = np.random.default_rng(seed)
    cases = list(point_protocol.product(point_protocol.ANOMALY_TYPES, point_protocol.SIZES_SD))
    counts = np.full(len(cases), 5, dtype=int)
    counts[rng.choice(len(cases), size=4, replace=False)] += 1
    order = rng.permutation(len(cases))
    chosen, assignments = set(), []
    pairs = {"water_jump": (0, 1), "water_drop": (0, 1), "vv_vh_shift": (2, 3)}
    for ci in order:
        kind, severity = cases[ci]
        pair = pairs[kind]
        eligible = ((masks[:, 6:12, pair[0]] == 1) & (masks[:, 6:12, pair[1]] == 1)).any(axis=1)
        available = np.asarray([i for i in np.flatnonzero(eligible) if i not in chosen])
        for li in rng.choice(available, size=int(counts[ci]), replace=False):
            direction = -1 if kind == "water_drop" else 1
            if kind == "vv_vh_shift":
                direction = int(rng.choice((-1, 1)))
            assignments.append({"lake_index": int(li), "anomaly_type": kind,
                                "size_sd": int(severity), "direction": direction})
            chosen.add(int(li))
    changed_x, changed_y = inputs.copy(), targets.copy()
    for a in assignments:
        li, kind = int(a["lake_index"]), str(a["anomaly_type"])
        for month in range(6, 12):
            if masks[li, month, pairs[kind][0]] != 1:
                continue
            for feature in pairs[kind]:
                delta = int(a["direction"]) * int(a["size_sd"]) * stds[experiment.FEATURES[feature]]
                changed_x[li, month, feature] += delta
                changed_y[li, month, feature] += delta
    pred = experiment.predict(model, changed_x)
    return {
        "LSTM residual RMS": scaled_period_scores(pred, changed_y, masks, overall),
        "LSTM residual month-RMS": scaled_period_scores(pred, changed_y, masks, monthly),
    }


def run_h5(frame, val_inputs, targets, masks, lake_ids, model, seasonal):
    val_prediction = experiment.predict(model, val_inputs)
    lstm_error = score_feature_rows(val_prediction, targets, masks)
    seasonal_error = score_feature_rows(seasonal, targets[..., :4], masks[..., :4])

    full_inputs, full_targets, full_masks, metadata = experiment.build_yearly_score_arrays(
        frame, lake_ids
    )
    full_prediction = experiment.predict(model, full_inputs)
    all_scores = score_feature_rows(full_prediction, full_targets, full_masks)
    meta = metadata.copy().reset_index(drop=True)
    meta["lstm_error"] = all_scores.reshape(-1)
    selected_year = meta["year"].between(2019, 2025)
    meta = meta.loc[selected_year].copy()
    # Add the seasonal method's exact scored-year output (including leave-one-year-out
    # references in training years) without writing to its pre-existing outputs.
    scoring_frame = frame.copy()
    scoring_frame["_year"] = pd.to_datetime(scoring_frame["_parsed_date"]).dt.year
    scoring_frame["_month"] = pd.to_datetime(scoring_frame["_parsed_date"]).dt.month
    seasonal_rows, _ = seasonal_scores_from_frame(scoring_frame)
    seasonal_rows["_month_key"] = pd.to_datetime(
        seasonal_rows["date"], errors="raise"
    ).dt.to_period("M").astype(str)
    season_lookup = seasonal_rows.set_index(["GL_ID", "_month_key"])["score"]
    meta["_month_key"] = pd.to_datetime(meta["date"], errors="raise").dt.to_period("M").astype(str)
    meta["seasonal_error"] = [
        season_lookup.get((lake_id, date), np.nan)
        for lake_id, date in zip(meta["GL_ID"].astype(str), meta["_month_key"])
    ]
    meta["lstm_threshold"] = meta.loc[meta["year"].between(2019, 2022), "lstm_error"].quantile(0.95)
    seasonal_train = meta.loc[meta["year"].between(2019, 2022), "seasonal_error"]
    seasonal_threshold = seasonal_train.quantile(0.95)
    meta["lstm_alarm"] = meta["lstm_error"] > float(meta["lstm_threshold"].iloc[0])
    meta["seasonal_alarm"] = meta["seasonal_error"] > float(seasonal_threshold)
    meta["seasonal_threshold"] = seasonal_threshold
    meta["method"] = "LSTM 16/48"
    clean2023 = meta.loc[meta["year"].eq(2023)].copy()
    seasonal_2023 = clean2023.copy()
    seasonal_2023["method"] = "Seasonal baseline"
    seasonal_2023["lstm_error"] = seasonal_2023["seasonal_error"]
    seasonal_2023["lstm_alarm"] = seasonal_2023["seasonal_alarm"]
    clean2023 = pd.concat([clean2023, seasonal_2023], ignore_index=True)
    clean2023["false_alarm"] = clean2023["lstm_alarm"].astype(bool)

    model_table = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "model_table.csv",
        dtype={"GL_ID": "string"},
    )
    area = (
        model_table.loc[model_table["year"].between(2019, 2022)]
        .groupby("GL_ID")["S2_water_area_km2"]
        .mean()
    )
    median_area = float(area.median())
    clean2023["mean_training_water_area"] = clean2023["GL_ID"].map(area)
    clean2023["lake_size_group"] = np.where(
        clean2023["mean_training_water_area"] < median_area, "smaller half", "larger half"
    )
    observation_count = masks[..., :4].astype(bool).any(axis=2).sum(axis=1)
    clean2023["observed_satellite_months"] = clean2023["GL_ID"].map(
        dict(zip(lake_ids, observation_count))
    )

    clean2023.to_csv(DIAGNOSTICS_DIR / "h5_clean_2023_errors.csv", index=False)
    monthly_summary = (
        clean2023.groupby(["method", "month"])
        .agg(
            mean_clean_error=("lstm_error", "mean"),
            false_alarm_rate=("false_alarm", "mean"),
            lake_months=("GL_ID", "count"),
        )
        .reset_index()
    )
    monthly_summary.to_csv(DIAGNOSTICS_DIR / "h5_month_diagnostics.csv", index=False)
    lake_summary = (
        clean2023.groupby(["method", "GL_ID"])
        .agg(
            mean_clean_error=("lstm_error", "mean"),
            false_alarm_rate=("false_alarm", "mean"),
            observed_satellite_months=("observed_satellite_months", "first"),
            mean_training_water_area=("mean_training_water_area", "first"),
            lake_size_group=("lake_size_group", "first"),
        )
        .reset_index()
    )
    lake_summary.to_csv(DIAGNOSTICS_DIR / "h5_lake_diagnostics.csv", index=False)


def run_h8(lake_ids, masks):
    rows = pd.read_csv(DIAGNOSTICS_DIR / "paired_lake_scores.csv")
    counts = masks[..., :4].astype(bool).any(axis=2).sum(axis=1)
    count_map = dict(zip(lake_ids, counts))
    rows["observed_months_12"] = rows["lake_id"].map(count_map)
    rows["missingness_bin"] = pd.cut(
        rows["observed_months_12"],
        bins=[-1, 5, 8, 12],
        labels=["0-5 observed months", "6-8 observed months", "9-12 observed months"],
    )
    out = []
    for (scenario, anomaly_type, severity, replicate, missing_bin), case in rows.groupby(
        ["scenario", "anomaly_type", "severity_sd", "replicate", "missingness_bin"],
        observed=True,
    ):
        if case["is_anomaly"].nunique() < 2:
            continue
        for method, method_rows in case.groupby("method"):
            out.append(
                {
                    "scenario": scenario,
                    "anomaly_type": anomaly_type,
                    "severity_sd": severity,
                    "replicate": replicate,
                    "method": method,
                    "missingness_bin": str(missing_bin),
                    "observed_months_mean": float(method_rows["observed_months_12"].mean()),
                    "lake_count": len(method_rows),
                    "positive_lakes": int(method_rows["is_anomaly"].sum()),
                    "roc_auc": float(roc_auc_score(method_rows["is_anomaly"], method_rows["score"])),
                }
            )
    pd.DataFrame(out).to_csv(DIAGNOSTICS_DIR / "h8_missingness_auc.csv", index=False)


def run_h10(val_inputs, targets, masks, lake_ids, model, seasonal, stds):
    saved = pd.read_csv(DIAGNOSTICS_DIR / "paired_lake_scores.csv")
    out = []
    for replicate in range(diagnostic.REPEATS):
        rng = np.random.default_rng(point_protocol.SEED + replicate)
        assignments = point_protocol.choose_cases(rng, masks)
        months = point_protocol.select_scoring_months(rng, assignments, masks)
        x, y = point_protocol.inject_anomalies(val_inputs, targets, assignments, stds)
        hidden = x.copy()
        for li, month in enumerate(months):
            hidden[li, month, :4] = 0.0
            hidden[li, month, 7:9] = 0.0
        pred = experiment.predict(model, hidden)
        scores = diagnostic.selected_month_scores(pred, y, masks, months)
        _record_h10(out, saved, "point_anomaly", replicate, "LSTM 16/48 hide scored month", scores)

        for scenario in ("sudden_persistent_step", "gradual_growth"):
            if scenario == "sudden_persistent_step":
                assignments, changed_x, changed_y = _step_inputs(
                    replicate, val_inputs, targets, masks, stds
                )
            else:
                rng = np.random.default_rng(growth_protocol.SEED + replicate)
                assignments = growth_protocol.choose_cases(rng, masks)
                changed_x, changed_y = growth_protocol.inject_growth(
                    val_inputs, targets, masks, assignments, stds
                )
            errors = np.zeros(len(lake_ids), dtype=float)
            denominators = np.zeros(len(lake_ids), dtype=int)
            for month in range(6, 12):
                hidden = changed_x.copy()
                hidden[:, month, :4] = 0.0
                hidden[:, month, 7:9] = 0.0
                pred = experiment.predict(model, hidden)
                valid = masks[:, month, :4].astype(bool)
                square = np.where(
                    valid,
                    (pred[:, month, :4] - changed_y[:, month, :4]) ** 2,
                    0.0,
                )
                errors += square.sum(axis=1)
                denominators += valid.sum(axis=1)
            if np.any(denominators == 0):
                raise ValueError("A lake has no observed features in masked-month scoring.")
            scores = errors / denominators
            _record_h10(out, saved, scenario, replicate, "LSTM 16/48 hide scored month", scores)

    result = pd.DataFrame(out)
    result.to_csv(DIAGNOSTICS_DIR / "h10_hide_month_auc.csv", index=False)


def _step_inputs(replicate, inputs, targets, masks, stds):
    seed = experiment.SYNTHETIC_SEED + replicate
    rng = np.random.default_rng(seed)
    cases = list(point_protocol.product(point_protocol.ANOMALY_TYPES, point_protocol.SIZES_SD))
    counts = np.full(len(cases), 5, dtype=int)
    counts[rng.choice(len(cases), size=4, replace=False)] += 1
    order = rng.permutation(len(cases))
    chosen, assignments = set(), []
    pairs = {"water_jump": (0, 1), "water_drop": (0, 1), "vv_vh_shift": (2, 3)}
    for ci in order:
        kind, severity = cases[ci]
        pair = pairs[kind]
        eligible = ((masks[:, 6:12, pair[0]] == 1) & (masks[:, 6:12, pair[1]] == 1)).any(axis=1)
        available = np.asarray([i for i in np.flatnonzero(eligible) if i not in chosen])
        for li in rng.choice(available, size=int(counts[ci]), replace=False):
            direction = -1 if kind == "water_drop" else 1
            if kind == "vv_vh_shift":
                direction = int(rng.choice((-1, 1)))
            assignments.append({"lake_index": int(li), "anomaly_type": kind,
                                "size_sd": int(severity), "direction": direction})
            chosen.add(int(li))
    x, y = inputs.copy(), targets.copy()
    for a in assignments:
        li, kind = int(a["lake_index"]), str(a["anomaly_type"])
        for month in range(6, 12):
            if masks[li, month, pairs[kind][0]] != 1:
                continue
            for feature in pairs[kind]:
                delta = int(a["direction"]) * int(a["size_sd"]) * stds[experiment.FEATURES[feature]]
                x[li, month, feature] += delta
                y[li, month, feature] += delta
    return assignments, x, y


def _record_h10(out, saved, scenario, replicate, method, scores):
    base = saved.loc[
        saved["scenario"].eq(scenario)
        & saved["replicate"].eq(replicate + 1)
        & saved["method"].eq("LSTM 16/48")
    ]
    for (anomaly_type, severity), case in base.groupby(["anomaly_type", "severity_sd"]):
        lake_index = {lake_id: i for i, lake_id in enumerate(sorted(saved["lake_id"].unique()))}
        case_scores = np.asarray([scores[lake_index[lake_id]] for lake_id in case["lake_id"]])
        auc = float(roc_auc_score(case["is_anomaly"], case_scores))
        for row, score in zip(case.itertuples(), case_scores):
            out.append(
                {
                    "scenario": scenario,
                    "replicate": replicate + 1,
                    "seed": diagnostic.SEED + replicate,
                    "anomaly_type": anomaly_type,
                    "severity_sd": int(severity),
                    "method": method,
                    "lake_id": row.lake_id,
                    "is_anomaly": int(row.is_anomaly),
                    "score": float(score),
                    "roc_auc": auc,
                }
            )


def main():
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    existing = [name for name in OUTPUT_NAMES if (DIAGNOSTICS_DIR / name).exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite: " + ", ".join(existing))
    (
        frame, windows, train_inputs, val_inputs, targets, masks, lake_ids,
        model, seasonal, stds,
    ) = load_context()
    h3_reference_check(frame, lake_ids, seasonal)
    run_h4(frame, val_inputs, targets, masks, lake_ids, model, stds)
    run_h5(frame, val_inputs, targets, masks, lake_ids, model, seasonal)
    run_h8(lake_ids, masks)
    run_h10(val_inputs, targets, masks, lake_ids, model, seasonal, stds)
    print("Completed H3, H4, H5, H8, and no-retraining H10 diagnostics.")


if __name__ == "__main__":
    main()
