"""Re-evaluate trained diagnostic variants and bootstrap paired lake differences."""

from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


DIAGNOSTICS_DIR = Path(__file__).resolve().parent
RUN_DIR = DIAGNOSTICS_DIR / "procedure_matched"
EXPERIMENT_DIR = DIAGNOSTICS_DIR.parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
SOURCE_DIR = PROJECT_ROOT / "src" / "anomaly_detection"
for directory in (DIAGNOSTICS_DIR, EXPERIMENT_DIR, SOURCE_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import run_experiment as experiment
import train_variants as variants


BOOTSTRAP_REPEATS = 1000
SCENARIOS = (
    "point_anomaly",
    "sudden_persistent_step",
    "gradual_growth",
)


def evaluate_checkpoints() -> pd.DataFrame:
    scores_path = RUN_DIR / "variant_scores.csv"
    if scores_path.exists():
        return pd.read_csv(scores_path)
    existing = [
        name
        for name in ("variant_paired_bootstrap.csv", "h10_hide_month_paired_bootstrap.csv")
        if (RUN_DIR / name).exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite variant score outputs: " + ", ".join(existing)
        )

    frame, windows = experiment.load_frame_and_windows()
    val_inputs, _ = experiment.sanitize_inputs(windows["X_val"])
    masks = windows["mask_val"]
    targets = windows["y_val"].copy()
    targets[masks == 0] = 0.0
    lake_ids = sorted(frame["GL_ID"].astype(str).unique().tolist())
    stds = variants.point_protocol.observed_training_stds(frame)
    config_path = RUN_DIR / "variant_configs.json"
    config_rows = json.loads(config_path.read_text(encoding="utf-8"))["configs"]

    records = []
    for config in config_rows:
        checkpoint_path = (
            RUN_DIR
            / "variant_checkpoints"
            / f"{config['hypothesis']}_{config['name']}_seed{config['seed']}.pt"
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["metadata"]["best_epoch"] != config["best_epoch"]:
            raise ValueError(f"Checkpoint metadata mismatch: {checkpoint_path}")
        model_inputs = variants.adapt_inputs(val_inputs, config)
        model = variants.DiagnosticAutoencoder(
            input_size=model_inputs.shape[-1],
            output_size=int(config["output_size"]),
            latent_size=int(config["latent"]),
            hidden_size=int(config["hidden"]),
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        candidate_rows, _ = variants.evaluate_synthetic(
            model, config, windows, val_inputs, targets, masks, stds, lake_ids
        )
        records.extend(candidate_rows)
        print(
            f"Re-evaluated {config['hypothesis']} {config['name']} "
            f"seed={config['seed']}.",
            flush=True,
        )

    scores = pd.DataFrame(records)
    scores.to_csv(scores_path, index=False)
    return scores


def bootstrap_hide_month_difference() -> pd.DataFrame:
    hidden = pd.read_csv(DIAGNOSTICS_DIR / "h10_hide_month_auc.csv")
    hidden = hidden.loc[
        hidden["method"].eq("LSTM 16/48 hide scored month")
    ].copy()
    baseline = pd.read_csv(DIAGNOSTICS_DIR / "paired_lake_scores.csv")
    baseline = baseline.loc[baseline["method"].eq("LSTM 16/48")].copy()
    keys = [
        "scenario",
        "replicate",
        "anomaly_type",
        "severity_sd",
        "lake_id",
    ]
    paired = hidden.merge(
        baseline[keys + ["is_anomaly", "score"]].rename(
            columns={"is_anomaly": "baseline_label", "score": "baseline_score"}
        ),
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    if len(paired) != len(hidden) or not np.array_equal(
        paired["is_anomaly"].to_numpy(), paired["baseline_label"].to_numpy()
    ):
        raise ValueError("Hide-month cases or labels do not match the raw LSTM cases.")
    all_lakes = np.asarray(
        sorted(paired["lake_id"].astype(str).unique().tolist()), dtype=object
    )
    lake_to_index = {lake_id: index for index, lake_id in enumerate(all_lakes)}
    cases = [
        {
            "scenario": group["scenario"].iloc[0],
            "y": group["is_anomaly"].to_numpy(dtype=int),
            "candidate": group["score"].to_numpy(dtype=float),
            "baseline": group["baseline_score"].to_numpy(dtype=float),
            "lake_indices": np.asarray(
                [lake_to_index[lake_id] for lake_id in group["lake_id"].astype(str)],
                dtype=int,
            ),
        }
        for _, group in paired.groupby(
            ["scenario", "replicate", "anomaly_type", "severity_sd"], sort=True
        )
    ]

    def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
        positive = labels == 1
        negative = labels == 0
        positive_weight = float(weights[positive].sum())
        negative_weight = float(weights[negative].sum())
        if positive_weight == 0 or negative_weight == 0:
            return float("nan")
        _, inverse = np.unique(scores, return_inverse=True)
        score_count = int(inverse.max()) + 1
        positive_by_score = np.bincount(
            inverse, weights=weights * positive, minlength=score_count
        )
        negative_by_score = np.bincount(
            inverse, weights=weights * negative, minlength=score_count
        )
        negative_before = np.cumsum(negative_by_score) - negative_by_score
        numerator = np.sum(
            positive_by_score * (negative_before + 0.5 * negative_by_score)
        )
        return float(numerator / (positive_weight * negative_weight))

    def scenario_differences(sample_counts: np.ndarray | None) -> dict[str, float]:
        values = {scenario: [] for scenario in SCENARIOS}
        for case in cases:
            weights = (
                np.ones(len(case["y"]), dtype=float)
                if sample_counts is None
                else sample_counts[case["lake_indices"]].astype(float)
            )
            hidden_auc = weighted_auc(case["y"], case["candidate"], weights)
            raw_auc = weighted_auc(case["y"], case["baseline"], weights)
            if not np.isfinite(hidden_auc) or not np.isfinite(raw_auc):
                continue
            if sample_counts is None and (
                not np.isclose(
                    hidden_auc, roc_auc_score(case["y"], case["candidate"]), atol=1e-12
                )
                or not np.isclose(
                    raw_auc, roc_auc_score(case["y"], case["baseline"]), atol=1e-12
                )
            ):
                raise AssertionError("Weighted AUC does not match sklearn ROC-AUC.")
            values[case["scenario"]].append(hidden_auc - raw_auc)
        return {
            scenario: float(np.mean(entries))
            for scenario, entries in values.items()
            if entries
        }

    point = scenario_differences(None)
    point["composite"] = (
        0.25 * point["point_anomaly"]
        + 0.25 * point["sudden_persistent_step"]
        + 0.5 * point["gradual_growth"]
    )
    samples = {scenario: [] for scenario in (*SCENARIOS, "composite")}
    rng = np.random.default_rng(92542)
    for _ in range(BOOTSTRAP_REPEATS):
        sample_counts = np.bincount(
            rng.integers(0, len(all_lakes), size=len(all_lakes)),
            minlength=len(all_lakes),
        )
        sampled = scenario_differences(sample_counts)
        for scenario, value in sampled.items():
            samples[scenario].append(value)
        if len(sampled) == len(SCENARIOS):
            samples["composite"].append(
                0.25 * sampled["point_anomaly"]
                + 0.25 * sampled["sudden_persistent_step"]
                + 0.5 * sampled["gradual_growth"]
            )

    result = pd.DataFrame(
        [
            {
                "contrast": "hide scored month - raw LSTM",
                "scope": scenario,
                "mean_auc_difference": value,
                "bootstrap_ci_2_5": float(np.quantile(samples[scenario], 0.025)),
                "bootstrap_ci_97_5": float(np.quantile(samples[scenario], 0.975)),
                "bootstrap_replicates": len(samples[scenario]),
                "resampling_unit": "lake ID",
            }
            for scenario, value in point.items()
        ]
    )
    result.to_csv(RUN_DIR / "h10_hide_month_paired_bootstrap.csv", index=False)
    return result


def main() -> None:
    evaluate_checkpoints()
    hide_summary = bootstrap_hide_month_difference()
    print(hide_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
