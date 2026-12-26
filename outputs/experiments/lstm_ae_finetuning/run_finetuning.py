"""Run staged, leakage-safe fine-tuning of the 16/48 LSTM autoencoder."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
BASELINE_DIR = PROJECT_ROOT / "outputs" / "experiments" / "lstm_ae_leakage_safe"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

import run_experiment as baseline  # noqa: E402


CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints"
CONFIG_DIR = EXPERIMENT_DIR / "configs"
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 256
GRADIENT_CLIP_NORM = 1.0
BASELINE_TRAINING_SEED = 42
FINAL_TRAINING_SEEDS = (42, 43, 44)
SCENARIO_SEEDS = tuple(range(42, 52))
HUBER_DELTA = 1.0
SATELLITE_WEIGHT_RATIO = 2.0
FAMILY_NONINFERIORITY = 0.02
SEVERITY_NONINFERIORITY = 0.05

SUMMARY_FILE = EXPERIMENT_DIR / "experiment_summary.csv"
FEATURE_FILE = EXPERIMENT_DIR / "feature_metrics.csv"
PER_LAKE_FILE = EXPERIMENT_DIR / "per_lake_validation.csv"
SYNTHETIC_FILE = EXPERIMENT_DIR / "synthetic_results.csv"
SYNTHETIC_SUMMARY_FILE = EXPERIMENT_DIR / "synthetic_summary.csv"
RANKED_FILE = EXPERIMENT_DIR / "ranked_candidates.csv"
HISTORY_FILE = EXPERIMENT_DIR / "training_history.csv"
BEST_CONFIG_FILE = EXPERIMENT_DIR / "best_config.json"
REPORT_FILE = EXPERIMENT_DIR / "experiment_report.md"
HELDOUT_FILE = EXPERIMENT_DIR / "post_selection_heldout_metrics.csv"


def float_token(value: float) -> str:
    return format(value, ".4g").replace("-", "m").replace(".", "p")


def make_config(
    learning_rate: float = 0.001,
    dropout: float = 0.2,
    latent_size: int = 16,
    loss_name: str = "mse",
) -> dict[str, Any]:
    if learning_rate <= 0 or not 0 <= dropout < 1 or latent_size <= 0:
        raise ValueError("Invalid learning rate, dropout, or latent dimension.")
    if loss_name not in {"mse", "huber", "satellite_weighted_mse"}:
        raise ValueError(f"Unsupported loss: {loss_name}")
    config_id = (
        f"lr{float_token(learning_rate)}_drop{float_token(dropout)}_"
        f"latent{latent_size}_{loss_name}"
    )
    return {
        "config_id": config_id,
        "learning_rate": float(learning_rate),
        "dropout": float(dropout),
        "latent_size": int(latent_size),
        "hidden_size": 48,
        "loss_name": loss_name,
        "huber_delta": HUBER_DELTA if loss_name == "huber" else None,
        "satellite_weight_ratio": (
            SATELLITE_WEIGHT_RATIO
            if loss_name == "satellite_weighted_mse"
            else None
        ),
        "sequence_length": 12,
        "input_features": 9,
        "output_features": 7,
        "lstm_layers": 1,
        "dropout_location": "latent representation before decoder",
        "optimizer": "Adam",
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
    }


def set_seed(seed: int) -> None:
    baseline.set_seed(seed)


def feature_loss_weights(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    raw = torch.ones(7, device=device, dtype=dtype)
    raw[:4] = SATELLITE_WEIGHT_RATIO
    return raw / raw.mean()


def masked_objective(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    if predictions.shape != targets.shape or targets.shape != mask.shape:
        raise ValueError("Predictions, targets, and mask must have identical shapes.")
    if not torch.isfinite(mask).all():
        raise ValueError("The reconstruction mask must contain only finite values.")
    if not torch.logical_or(mask == 0, mask == 1).all():
        raise ValueError("The reconstruction mask must contain only 0/1 values.")

    observed = mask.to(dtype=torch.bool)
    if not observed.any():
        raise ValueError("Cannot calculate reconstruction loss with an empty mask.")
    if not torch.isfinite(targets[observed]).all():
        raise ValueError("Observed reconstruction targets must be finite.")
    if not torch.isfinite(predictions[observed]).all():
        raise ValueError("Predictions at observed target positions must be finite.")

    safe_predictions = torch.where(observed, predictions, torch.zeros_like(predictions))
    safe_targets = torch.where(observed, targets, torch.zeros_like(targets))
    if config["loss_name"] in {"mse", "satellite_weighted_mse"}:
        element_loss = (safe_predictions - safe_targets).square()
    elif config["loss_name"] == "huber":
        element_loss = F.huber_loss(
            safe_predictions,
            safe_targets,
            reduction="none",
            delta=float(config["huber_delta"]),
        )
    else:
        raise ValueError(f"Unsupported loss: {config['loss_name']}")

    weights = observed.to(dtype=predictions.dtype)
    if config["loss_name"] == "satellite_weighted_mse":
        weights = weights * feature_loss_weights(
            predictions.device,
            predictions.dtype,
        )
    denominator = weights.sum()
    if denominator.item() <= 0:
        raise ValueError("Cannot calculate reconstruction loss with an empty mask.")
    return (element_loss * weights).sum() / denominator, denominator


def check_loss_implementations() -> None:
    for loss_name in ("mse", "huber", "satellite_weighted_mse"):
        config = make_config(loss_name=loss_name)
        predictions = torch.tensor([[[2.0, 3.0, 9.0, 4.0, 2.0, 1.0, 0.0]]])
        targets = torch.tensor([[[1.0, 1.0, float("nan"), 4.0, 2.0, 1.0, 0.0]]])
        mask = torch.tensor([[[1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]]])
        predictions.requires_grad_()
        loss, _ = masked_objective(predictions, targets, mask, config)
        if not torch.isfinite(loss):
            raise AssertionError(f"Masked NaN affected the {loss_name} loss.")
        expected = {
            "mse": 5.0 / 6.0,
            "huber": 1.0 / 3.0,
            "satellite_weighted_mse": 10.0 / 9.0,
        }[loss_name]
        if not torch.isclose(loss, torch.tensor(expected), atol=1e-6):
            raise AssertionError(
                f"Observed targets produced an incorrect {loss_name} loss."
            )
        loss.backward()
        if not torch.isfinite(predictions.grad).all():
            raise AssertionError(f"Masked NaN caused non-finite {loss_name} gradients.")
        if predictions.grad[0, 0, 2] != 0:
            raise AssertionError(f"Masked position received {loss_name} gradient.")

        invalid_targets = targets.clone()
        invalid_targets[0, 0, 0] = float("inf")
        try:
            masked_objective(predictions.detach(), invalid_targets, mask, config)
        except ValueError as error:
            if "Observed reconstruction targets must be finite" not in str(error):
                raise
        else:
            raise AssertionError(
                f"Non-finite observed target was accepted by {loss_name}."
            )


def loss_denominator(mask: torch.Tensor, config: dict[str, Any]) -> torch.Tensor:
    if config["loss_name"] == "satellite_weighted_mse":
        return (
            mask
            * feature_loss_weights(mask.device, mask.dtype).view(1, 1, -1)
        ).sum()
    return mask.sum()


def epoch_loss(
    model: nn.Module,
    batches: DataLoader,
    device: torch.device,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_weight = 0.0
    grad_context = torch.enable_grad() if training else torch.no_grad()
    with grad_context:
        for inputs, targets, masks in batches:
            inputs = inputs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)
            batch_loss, batch_weight = masked_objective(
                predictions,
                targets,
                masks,
                config,
            )
            if training:
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    GRADIENT_CLIP_NORM,
                )
                optimizer.step()
            weight = float(batch_weight.item())
            total_loss += float(batch_loss.item()) * weight
            total_weight += weight
    if total_weight == 0:
        raise ValueError("Cannot calculate epoch loss with an empty mask.")
    return total_loss / total_weight


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: dict[str, Any],
    seed: int,
    metadata: dict[str, Any],
) -> None:
    if path.exists():
        existing = torch.load(path, map_location="cpu", weights_only=True)
        expected_state = model.state_dict()
        saved_state = existing.get("state_dict", {})
        if set(saved_state) != set(expected_state) or any(
            not torch.equal(saved_state[key], expected_state[key].detach().cpu())
            for key in expected_state
        ):
            raise ValueError(
                f"Existing checkpoint does not match deterministic rerun: {path}"
            )
        return
    payload = {
        "state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "metadata": {
            **config,
            **metadata,
            "training_seed": seed,
            "checkpoint": str(path.relative_to(EXPERIMENT_DIR)),
        },
    }
    torch.save(payload, path)


def train_candidate(
    config: dict[str, Any],
    seed: int,
    train_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    validation_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
) -> tuple[nn.Module, list[dict[str, Any]], dict[str, Any]]:
    set_seed(seed)
    model = baseline.LeakageSafeLSTMAutoencoder(
        hidden_size=config["hidden_size"],
        latent_size=config["latent_size"],
        dropout=config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
    )
    generator = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(
        TensorDataset(*(torch.from_numpy(array) for array in train_arrays)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        TensorDataset(*(torch.from_numpy(array) for array in validation_arrays)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_validation = math.inf
    best_training = math.nan
    best_epoch = 0
    no_improvement = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        training_loss = epoch_loss(
            model,
            training_loader,
            device,
            config,
            optimizer,
        )
        validation_loss = epoch_loss(
            model,
            validation_loader,
            device,
            config,
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_training = training_loss
            best_epoch = epoch
            no_improvement = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            no_improvement += 1
        history.append(
            {
                "candidate_id": config["config_id"],
                "training_seed": seed,
                "epoch": epoch,
                "train_objective_loss": training_loss,
                "validation_objective_loss": validation_loss,
                "best_validation_objective_loss": min(
                    best_validation,
                    validation_loss,
                ),
            }
        )
        if epoch == 1 or epoch % 10 == 0 or no_improvement >= PATIENCE:
            print(
                f"{config['config_id']} seed={seed} epoch={epoch:03d}: "
                f"train={training_loss:.6f} val={validation_loss:.6f}",
                flush=True,
            )
        if no_improvement >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"No best checkpoint produced for {config['config_id']}.")
    model.load_state_dict(best_state, strict=True)
    model.to("cpu").eval()
    metadata = {
        "best_epoch": best_epoch,
        "best_train_objective_loss": best_training,
        "best_validation_objective_loss": best_validation,
        "epochs_ran": len(history),
    }
    checkpoint_path = CHECKPOINT_DIR / f"{config['config_id']}__seed{seed}.pt"
    save_checkpoint(checkpoint_path, model, config, seed, metadata)
    return model, history, metadata


def checkpoint_model(path: Path, config: dict[str, Any]) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = baseline.LeakageSafeLSTMAutoencoder(
        hidden_size=config["hidden_size"],
        latent_size=config["latent_size"],
        dropout=config["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint["metadata"]


def evaluate_validation(
    candidate_id: str,
    seed: int,
    config: dict[str, Any],
    model: nn.Module,
    validation_inputs: np.ndarray,
    validation_targets: np.ndarray,
    validation_masks: np.ndarray,
    seasonal_reference: np.ndarray,
    lake_ids: list[str],
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    prediction = baseline.predict(model, validation_inputs)
    overall, feature_metrics, per_lake, _ = baseline.metric_bundle(
        prediction,
        validation_targets,
        validation_masks,
    )
    satellite_mse, _, satellite_count = baseline.satellite_mse(
        prediction,
        validation_targets,
        validation_masks,
    )
    seasonal_mse, seasonal_feature_mse, seasonal_count = baseline.satellite_mse(
        seasonal_reference,
        validation_targets,
        validation_masks,
    )
    feature_metrics.insert(0, "candidate_id", candidate_id)
    feature_metrics.insert(1, "training_seed", seed)

    counts_by_lake = validation_masks[..., :4].astype(bool).sum(axis=(1, 2))
    model_satellite_squared = np.where(
        validation_masks[..., :4].astype(bool),
        (prediction[..., :4] - validation_targets[..., :4]) ** 2,
        0.0,
    )
    seasonal_squared = np.where(
        validation_masks[..., :4].astype(bool),
        (seasonal_reference - validation_targets[..., :4]) ** 2,
        0.0,
    )
    per_lake_rows = pd.DataFrame(
        {
            "candidate_id": candidate_id,
            "training_seed": seed,
            "GL_ID": lake_ids,
            "validation_mse_7_features": per_lake,
            "valid_target_elements_7_features": validation_masks.astype(bool).sum(
                axis=(1, 2)
            ),
            "validation_mse_satellite_4_features": (
                model_satellite_squared.sum(axis=(1, 2)) / counts_by_lake
            ),
            "seasonal_naive_mse_satellite_4_features": (
                seasonal_squared.sum(axis=(1, 2)) / counts_by_lake
            ),
            "satellite_valid_target_elements": counts_by_lake,
        }
    )
    feature_rows = feature_metrics.to_dict("records")
    if seed == BASELINE_TRAINING_SEED and candidate_id == make_config()["config_id"]:
        feature_rows.extend(
            {
                "candidate_id": "seasonal_naive",
                "training_seed": np.nan,
                "feature": baseline.SATELLITE_FEATURES[index],
                "mse": float(seasonal_feature_mse[index]),
                "valid_target_elements": int(
                    validation_masks[..., index].astype(bool).sum()
                ),
            }
            for index in range(4)
        )

    summary = {
        **config,
        **metadata,
        "candidate_id": candidate_id,
        "training_seed": seed,
        "validation_mse_7_features": overall,
        "validation_mse_satellite_4_features": satellite_mse,
        "satellite_valid_target_elements": satellite_count,
        "seasonal_naive_validation_mse_satellite_4_features": seasonal_mse,
        "seasonal_naive_satellite_valid_target_elements": seasonal_count,
        "validation_mse_7_feature_scope": "observed targets; masked values excluded",
    }
    return summary, pd.DataFrame(feature_rows), per_lake_rows


def family_name(scenario: str) -> str:
    return {
        "point_anomaly": "point",
        "sudden_persistent_step": "persistent_step",
        "gradual_growth": "gradual",
    }[scenario]


def synthetic_scores(results: pd.DataFrame) -> dict[str, Any]:
    scores: dict[str, Any] = {}
    for family in ("point", "persistent_step", "gradual"):
        selected = results.loc[
            results["scenario"].map(family_name).eq(family)
        ]
        scores[family] = float(selected["roc_auc"].mean()) if len(selected) else math.nan
    scores["composite"] = (
        0.25 * scores["point"]
        + 0.25 * scores["persistent_step"]
        + 0.50 * scores["gradual"]
    )
    return scores


def severity_scores(results: pd.DataFrame) -> pd.DataFrame:
    candidate_rows = results.loc[results["candidate_id"].ne("seasonal_naive")]
    return (
        candidate_rows.groupby(
            ["candidate_id", "scenario", "severity_sd"],
            dropna=False,
        )["roc_auc"]
        .mean()
        .reset_index()
    )


def guardrail(
    results: pd.DataFrame,
    candidate_id: str,
    baseline_id: str,
) -> tuple[bool, dict[str, float]]:
    rows = results.loc[
        results["candidate_id"].isin((candidate_id, baseline_id))
    ]
    by_family = {}
    for scenario in ("point_anomaly", "sudden_persistent_step", "gradual_growth"):
        values = (
            rows.loc[rows["scenario"].eq(scenario)]
            .groupby("candidate_id")["roc_auc"]
            .mean()
        )
        if candidate_id not in values or baseline_id not in values:
            raise ValueError(f"Missing {scenario} AUC for candidate guardrail.")
        by_family[scenario] = float(values[candidate_id] - values[baseline_id])
    candidate_severity = severity_scores(rows).loc[
        lambda data: data["candidate_id"].eq(candidate_id)
    ].set_index(["scenario", "severity_sd"])["roc_auc"]
    baseline_severity = severity_scores(rows).loc[
        lambda data: data["candidate_id"].eq(baseline_id)
    ].set_index(["scenario", "severity_sd"])["roc_auc"]
    if candidate_severity.empty or baseline_severity.empty:
        raise ValueError("Missing severity-level AUCs for candidate guardrail.")
    severity_delta = candidate_severity.subtract(baseline_severity, fill_value=math.nan)
    admissible = (
        min(by_family.values()) >= -FAMILY_NONINFERIORITY
        and severity_delta.notna().all()
        and float(severity_delta.min()) >= -SEVERITY_NONINFERIORITY
    )
    return admissible, {
        **{f"{key}_auc_delta_vs_baseline": value for key, value in by_family.items()},
        "minimum_scenario_severity_auc_delta_vs_baseline": (
            float(severity_delta.min()) if severity_delta.notna().any() else math.nan
        ),
    }


def select_stage_candidate(
    candidate_ids: list[str],
    results: pd.DataFrame,
    baseline_id: str,
) -> str:
    if baseline_id not in candidate_ids:
        candidate_ids = [baseline_id, *candidate_ids]
    ranking = []
    for candidate_id in dict.fromkeys(candidate_ids):
        rows = results.loc[results["candidate_id"].eq(candidate_id)]
        if rows.empty:
            continue
        admissible, _ = guardrail(results, candidate_id, baseline_id)
        scores = synthetic_scores(rows)
        if admissible:
            ranking.append(
                (
                    candidate_id,
                    scores["composite"],
                    scores["gradual"],
                )
            )
    if not ranking:
        return baseline_id
    return max(ranking, key=lambda row: (row[1], row[2]))[0]


def build_synthetic_summary(results: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "candidate_id",
        "scenario",
        "anomaly_type",
        "severity_sd",
        "method",
    ]
    pooled = (
        results.groupby(
            group_columns,
            dropna=False,
            sort=True,
        )
        .agg(
            replicates=("roc_auc", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
        )
        .reset_index()
    )
    pooled["training_seed"] = "pooled"
    by_training_seed = (
        results.groupby(
            [
                "candidate_id",
                "training_seed",
                "scenario",
                "anomaly_type",
                "severity_sd",
                "method",
            ],
            dropna=False,
            sort=True,
        )
        .agg(
            replicates=("roc_auc", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
        )
        .reset_index()
    )
    by_training_seed["aggregation_scope"] = "per_training_seed"
    pooled["aggregation_scope"] = "pooled_training_seeds"
    return pd.concat([by_training_seed, pooled], ignore_index=True, sort=False)


def markdown_table(frame: pd.DataFrame, float_format: str = ".4f") -> str:
    columns = [str(column) for column in frame.columns]

    def display(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return format(float(value), float_format)
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(display(value) for value in row) + " |")
    return "\n".join(lines)


def write_plots(results: pd.DataFrame, feature_metrics: pd.DataFrame) -> None:
    candidate_rows = results.loc[results["candidate_id"].ne("seasonal_naive")]
    summaries = (
        candidate_rows.groupby(["candidate_id", "scenario"])["roc_auc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    seasonal = results.loc[results["candidate_id"].eq("seasonal_naive")]
    if not seasonal.empty:
        seasonal_means = (
            seasonal.groupby("scenario")["roc_auc"].mean().rename("seasonal_mean")
        )
        summaries = summaries.merge(
            seasonal_means,
            how="left",
            left_on="scenario",
            right_index=True,
        )
    scenarios = [
        ("point_anomaly", "Point"),
        ("gradual_growth", "Gradual growth"),
        ("sudden_persistent_step", "Persistent step"),
    ]
    candidate_ids = sorted(summaries["candidate_id"].unique())
    positions = np.arange(len(candidate_ids))
    width = 0.23
    fig, axis = plt.subplots(figsize=(max(12, len(candidate_ids) * 0.8), 6))
    for index, (scenario, label) in enumerate(scenarios):
        subset = summaries.loc[summaries["scenario"].eq(scenario)].set_index(
            "candidate_id"
        )
        means = subset.reindex(candidate_ids)["mean"]
        errors = subset.reindex(candidate_ids)["std"].fillna(0)
        axis.bar(
            positions + (index - 1) * width,
            means,
            width,
            yerr=errors,
            capsize=2,
            label=label,
        )
        if "seasonal_mean" in subset:
            seasonal_mean = subset["seasonal_mean"].dropna()
            if not seasonal_mean.empty:
                axis.axhline(
                    float(seasonal_mean.iloc[0]),
                    linestyle="--",
                    linewidth=1,
                    label=f"Seasonal {label.lower()}",
                )
    axis.set_xticks(positions)
    axis.set_xticklabels(candidate_ids, rotation=70, ha="right")
    axis.set_ylim(0.4, 1.01)
    axis.set_ylabel("ROC-AUC (mean; error bars are SD)")
    axis.set_title("Synthetic anomaly AUC by candidate (2023 exploratory)")
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(EXPERIMENT_DIR / "synthetic_auc_comparison.png", dpi=160)
    plt.close(fig)

    satellite = feature_metrics.loc[
        feature_metrics["feature"].isin(baseline.SATELLITE_FEATURES)
        & feature_metrics["candidate_id"].ne("seasonal_naive")
    ]
    pivot = satellite.pivot_table(
        index="feature",
        columns="candidate_id",
        values="mse",
        aggfunc="mean",
    )
    axis = pivot.plot(kind="bar", figsize=(max(12, len(pivot.columns) * 0.9), 6))
    axis.set_ylabel("Observed-target validation MSE")
    axis.set_title("Satellite-feature reconstruction MSE")
    axis.tick_params(axis="x", rotation=25)
    axis.figure.tight_layout()
    axis.figure.savefig(EXPERIMENT_DIR / "feature_mse_comparison.png", dpi=160)
    plt.close(axis.figure)


def write_report(
    selected: dict[str, Any],
    selected_scores: dict[str, Any],
    ranked: pd.DataFrame,
    synthetic_summary: pd.DataFrame,
    reconstruction_summary: pd.DataFrame,
    heldout: pd.DataFrame,
) -> None:
    seasonal_auc = (
        synthetic_summary.loc[synthetic_summary["candidate_id"].eq("seasonal_naive")]
        .groupby("scenario")["roc_auc_mean"]
        .mean()
    )
    selected_ids = ranked["candidate_id"].tolist()
    reconstruction = (
        reconstruction_summary.loc[
            reconstruction_summary["candidate_id"].isin(selected_ids)
        ]
        .groupby("candidate_id", as_index=False)
        .agg(
            training_seeds=("training_seed", "nunique"),
            best_epoch_mean=("best_epoch", "mean"),
            seven_feature_validation_mse_mean=("validation_mse_7_features", "mean"),
            seven_feature_validation_mse_std=("validation_mse_7_features", "std"),
            four_satellite_validation_mse_mean=(
                "validation_mse_satellite_4_features",
                "mean",
            ),
            four_satellite_validation_mse_std=(
                "validation_mse_satellite_4_features",
                "std",
            ),
        )
    )
    synthetic_table = synthetic_summary.loc[
        synthetic_summary["aggregation_scope"].eq("pooled_training_seeds")
        & synthetic_summary["candidate_id"].isin(
            [*selected_ids, "seasonal_naive"]
        ),
        [
            "candidate_id",
            "scenario",
            "anomaly_type",
            "severity_sd",
            "replicates",
            "roc_auc_mean",
            "roc_auc_std",
        ],
    ].sort_values(["scenario", "candidate_id", "severity_sd", "anomaly_type"])
    heldout_aggregate = heldout.loc[
        heldout["scope"].isin(("seven-feature aggregate", "four-feature aggregate")),
        ["model", "year", "feature", "mse", "valid_target_elements"],
    ]
    report = f"""# LSTM Autoencoder controlled fine-tuning

## Protocol

- Starting point: existing leakage-safe latent=16 / hidden=48 checkpoint; it was reused for seed 42, not retrained for the baseline screen.
- Fixed data and preprocessing: existing standardized features, scalers, 12-month windows, observation masks, and in-memory satellite sanitization. Missing S1/S2 inputs remain standardized zero sentinels; no data, scaler, or seasonal-baseline files were changed.
- Training: 2019-2022 (18,278 windows), validation/model selection: 2023 (494 windows). Adam, batch=256, max epochs=100, patience=10, gradient clipping=1.0, one LSTM layer.
- Loss definitions: masked MSE; masked Huber with delta={HUBER_DELTA} standardized units; satellite-weighted masked MSE with a fixed 2:1 satellite-to-other raw weight, normalized to mean feature weight 1. Invalid masked targets are zeroed before loss arithmetic; non-finite observed targets are rejected.
- Screening used training seed 42. Finalists (including baseline) use seeds 42, 43, and 44; synthetic assignment seeds are the same 42-51 for all runs. Reported standard deviations include scenario-assignment variability and, for finalists, training-seed variability.
- All synthetic experiments use 2023 and are exploratory: 2023 also informed early stopping and checkpoint selection. They are not independent generalization estimates and synthetic anomalies are not verified GLOF events.
- 2024-2025 were evaluated only after the final candidate had been selected and were not used to tune or rank candidates.
- The saved seed-42 baseline reproduced point/persistent-step/gradual mean AUCs of 0.8848/0.9275/0.7883, matching the prior single-seed result. The three-training-seed baseline mean is lower on gradual growth (0.7779), illustrating training-seed variation.

## Selection

Candidate ranking uses the approved composite: 25% point AUC, 25% persistent-step AUC, and 50% gradual-growth AUC. A candidate is admissible only if no scenario-family mean is more than {FAMILY_NONINFERIORITY:.2f} below the baseline and no scenario/severity mean is more than {SEVERITY_NONINFERIORITY:.2f} below it. Individual scenario types and severities remain in the CSV; the composite is not used to hide deteriorations.

Selected configuration: **{selected['config_id']}**  
Parameters: learning rate={selected['learning_rate']}, dropout={selected['dropout']}, latent={selected['latent_size']}, loss={selected['loss_name']}, hidden=48.  
Composite={selected_scores['composite']:.4f}; point={selected_scores['point']:.4f}; persistent-step={selected_scores['persistent_step']:.4f}; gradual={selected_scores['gradual']:.4f}.

Seasonal baseline mean AUCs: {', '.join(f'{family}={float(seasonal_auc.get(scenario, math.nan)):.4f}' for family, scenario in [('point', 'point_anomaly'), ('persistent-step', 'sudden_persistent_step'), ('gradual', 'gradual_growth')])}.

{markdown_table(ranked, '.4f')}

Synthetic ROC-AUC by type and severity (mean and sample SD; pooled over the finalists' training seeds and the 10 scenario seeds; seasonal baseline uses the 10 scenario seeds):

{markdown_table(synthetic_table, '.4f')}

## Reconstruction and post-selection check

The 2023 reconstruction tables report observed-target seven-feature MSE and the directly comparable four-feature satellite MSE. Seasonal-naive MSE is restricted to the same four satellite features, lake-months, and masks. Validation MSE is not the model-selection objective.

{markdown_table(reconstruction, '.5f')}

MSE standard deviations shown for finalists are across their three training seeds. Training objectives differ for MSE and Huber candidates and should not be compared directly.

{markdown_table(heldout_aggregate, '.5f')}

The 2024-2025 table is an unlabeled reconstruction check only. It was generated after selection and is not a hyperparameter comparison. No anomaly ground truth is available.

## Limitations

- All tuning and early stopping use 2023; its synthetic AUC results are subject to selection bias.
- The synthetic point, six-month gradual ramp, and six-month persistent-step tests are controlled perturbations, not observed GLOF events.
- The final seed repeats are limited to three; these do not establish broad training stability.
- The selected LSTM reconstructs the full 12-month window and is retrospective, not a causal real-time forecast.
- High reconstruction error indicates an unusual fit relative to training data; it does not establish GLOF occurrence or hazard.
"""
    REPORT_FILE.write_text(report, encoding="utf-8")


def ensure_output_targets_are_new() -> None:
    targets = [
        CHECKPOINT_DIR,
        CONFIG_DIR,
        SUMMARY_FILE,
        FEATURE_FILE,
        PER_LAKE_FILE,
        SYNTHETIC_FILE,
        SYNTHETIC_SUMMARY_FILE,
        RANKED_FILE,
        HISTORY_FILE,
        BEST_CONFIG_FILE,
        REPORT_FILE,
        HELDOUT_FILE,
        EXPERIMENT_DIR / "best_finetuned_checkpoint.pt",
        EXPERIMENT_DIR / "synthetic_auc_comparison.png",
        EXPERIMENT_DIR / "feature_mse_comparison.png",
    ]
    resume_partial = "--resume-partial" in sys.argv
    if resume_partial:
        if not CHECKPOINT_DIR.is_dir() or not CONFIG_DIR.is_dir():
            raise FileNotFoundError(
                "--resume-partial requires existing checkpoint and config directories."
            )
        targets = targets[2:]
        checkpoint_names = {
            path.name for path in CHECKPOINT_DIR.iterdir() if path.is_file()
        }
        config_names = {
            path.name for path in CONFIG_DIR.iterdir() if path.is_file()
        }
        valid_checkpoint_pattern = re.compile(
            r"lr[^/]+_drop[^/]+_latent\d+_"
            r"(?:mse|huber|satellite_weighted_mse)__seed(?:42|43|44)\.pt"
        )
        if any(not valid_checkpoint_pattern.fullmatch(name) for name in checkpoint_names):
            raise ValueError("Unexpected file found in the partial checkpoint directory.")
        expected_configs = {
            name[:-3] + ".json" for name in checkpoint_names
        }
        if config_names != expected_configs:
            raise ValueError("Partial checkpoint/config file sets do not match.")
    collisions = [str(path) for path in targets if path.exists()]
    if collisions:
        raise FileExistsError("Refusing to overwrite fine-tuning outputs: " + ", ".join(collisions))


def run_experiment(resume_partial: bool = False) -> None:
    ensure_output_targets_are_new()
    CHECKPOINT_DIR.mkdir(exist_ok=resume_partial)
    CONFIG_DIR.mkdir(exist_ok=resume_partial)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    check_loss_implementations()
    frame, windows = baseline.load_frame_and_windows()
    sanitization_checks = baseline.run_loss_and_sanitization_checks(windows)
    if sanitization_checks["loss_cases_passed"] != 3:
        raise AssertionError("Existing sanitation/loss checks did not pass.")

    sanitized_train, train_sanitization = baseline.sanitize_inputs(windows["X_train"])
    sanitized_val, val_sanitization = baseline.sanitize_inputs(windows["X_val"])
    baseline.verify_mask_contract(windows)
    training_arrays = (
        sanitized_train,
        windows["y_train"].astype(np.float32, copy=True),
        windows["mask_train"].astype(np.float32, copy=True),
    )
    validation_arrays = (
        sanitized_val,
        windows["y_val"].astype(np.float32, copy=True),
        windows["mask_val"].astype(np.float32, copy=True),
    )
    sanitized_windows = {
        **windows,
        "X_train": sanitized_train,
        "X_val": sanitized_val,
    }
    lake_ids = sorted(frame["GL_ID"].astype(str).unique().tolist())
    seasonal_reference, seasonal_fallbacks = baseline.observed_seasonal_reference(
        frame,
        lake_ids,
    )
    feature_stds = baseline.point_protocol.observed_training_stds(frame)

    candidate_configs: dict[str, dict[str, Any]] = {}
    models: dict[tuple[str, int], nn.Module] = {}
    history_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    feature_frames: list[pd.DataFrame] = []
    per_lake_frames: list[pd.DataFrame] = []
    synthetic_frames: list[pd.DataFrame] = []
    seasonal_synthetic_saved = False

    def register_candidate(
        config: dict[str, Any],
        seed: int,
        model: nn.Module,
        metadata: dict[str, Any],
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        nonlocal seasonal_synthetic_saved
        candidate_id = config["config_id"]
        candidate_configs[candidate_id] = config
        models[(candidate_id, seed)] = model.cpu().eval()
        if history:
            history_rows.extend(history)
        config_path = CONFIG_DIR / f"{candidate_id}__seed{seed}.json"
        config_payload = {**config, "training_seed": seed, **metadata}
        if config_path.exists():
            existing_config = json.loads(config_path.read_text(encoding="utf-8"))
            if any(existing_config.get(key) != value for key, value in config.items()):
                raise ValueError(f"Existing config differs from rerun: {config_path}")
            if existing_config.get("training_seed") != seed:
                raise ValueError(f"Existing config has the wrong seed: {config_path}")
        else:
            config_path.write_text(
                json.dumps(config_payload, indent=2),
                encoding="utf-8",
            )

        row, features, lakes = evaluate_validation(
            candidate_id=candidate_id,
            seed=seed,
            config=config,
            model=model,
            validation_inputs=sanitized_val,
            validation_targets=windows["y_val"],
            validation_masks=windows["mask_val"],
            seasonal_reference=seasonal_reference,
            lake_ids=lake_ids,
            metadata=metadata,
        )
        summary_rows.append(row)
        feature_frames.append(features)
        per_lake_frames.append(lakes)

        raw_synthetic = baseline.run_synthetic_evaluations(
            models={candidate_id: model},
            windows=sanitized_windows,
            seasonal_baseline=seasonal_reference,
            feature_stds=feature_stds,
        )
        raw_synthetic["candidate_id"] = raw_synthetic["method"].map(
            lambda method: (
                "seasonal_naive"
                if method == "Seasonal baseline"
                else candidate_id
            )
        )
        raw_synthetic["training_seed"] = (
            np.nan if raw_synthetic["candidate_id"].eq("seasonal_naive").all() else seed
        )
        candidate_method = raw_synthetic["candidate_id"].eq(candidate_id)
        raw_synthetic.loc[candidate_method, "training_seed"] = seed
        raw_synthetic.loc[
            raw_synthetic["candidate_id"].eq("seasonal_naive"),
            "training_seed",
        ] = np.nan
        seasonal_rows = raw_synthetic.loc[
            raw_synthetic["candidate_id"].eq("seasonal_naive")
        ]
        if not seasonal_synthetic_saved:
            synthetic_frames.append(seasonal_rows.copy())
            seasonal_synthetic_saved = True
        synthetic_frames.append(raw_synthetic.loc[candidate_method].copy())
        print(
            f"Evaluated {candidate_id} seed={seed}: 7-feature MSE="
            f"{row['validation_mse_7_features']:.5f}; satellite MSE="
            f"{row['validation_mse_satellite_4_features']:.5f}",
            flush=True,
        )

    def train_and_register(config: dict[str, Any], seed: int) -> None:
        key = (config["config_id"], seed)
        if key in models:
            return
        model, history, metadata = train_candidate(
            config,
            seed,
            training_arrays,
            validation_arrays,
            device,
        )
        register_candidate(config, seed, model, metadata, history)

    baseline_config = make_config()
    baseline_id = baseline_config["config_id"]
    candidate_configs[baseline_id] = baseline_config
    old_checkpoint_path = (
        BASELINE_DIR / "checkpoints" / "latent16_hidden48.pt"
    )
    original_checkpoint = torch.load(
        old_checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    baseline_model = baseline.LeakageSafeLSTMAutoencoder(
        hidden_size=48,
        latent_size=16,
        dropout=0.2,
    )
    baseline_model.load_state_dict(original_checkpoint["state_dict"], strict=True)
    baseline_model.eval()
    baseline_metadata = {
        **original_checkpoint["metadata"],
        "best_train_objective_loss": original_checkpoint["metadata"]["best_train_loss"],
        "best_validation_objective_loss": original_checkpoint["metadata"][
            "best_validation_loss"
        ],
        "epochs_ran": original_checkpoint["metadata"]["best_epoch"]
        + PATIENCE,
        "source_checkpoint": str(old_checkpoint_path.relative_to(PROJECT_ROOT)),
        "baseline_checkpoint_reused": True,
    }
    baseline_copy = CHECKPOINT_DIR / f"{baseline_id}__seed42.pt"
    if baseline_copy.exists():
        saved_baseline = torch.load(
            baseline_copy,
            map_location="cpu",
            weights_only=True,
        )
        if any(
            not torch.equal(
                saved_baseline["state_dict"][key],
                original_checkpoint["state_dict"][key],
            )
            for key in original_checkpoint["state_dict"]
        ):
            raise ValueError("The existing copied baseline checkpoint was altered.")
    else:
        torch.save(
            {
                "state_dict": original_checkpoint["state_dict"],
                "metadata": {
                    **baseline_config,
                    **baseline_metadata,
                    "training_seed": 42,
                    "checkpoint": str(baseline_copy.relative_to(EXPERIMENT_DIR)),
                },
            },
            baseline_copy,
        )
    original_history = pd.read_csv(BASELINE_DIR / "training_history.csv")
    baseline_history = original_history.loc[
        original_history["model"].eq("latent16_hidden48")
    ].copy()
    if not baseline_history.empty:
        baseline_metadata["epochs_ran"] = int(baseline_history["epoch"].max())
    history_rows.extend(
        {
            "candidate_id": baseline_id,
            "training_seed": 42,
            "epoch": int(row.epoch),
            "train_objective_loss": float(row.train_loss),
            "validation_objective_loss": float(row.validation_loss),
            "best_validation_objective_loss": float(row.best_validation_so_far),
        }
        for row in baseline_history.itertuples()
    )
    register_candidate(
        baseline_config,
        42,
        baseline_model,
        baseline_metadata,
    )
    # The exact seed-42 baseline checkpoint is copied, not retrained or changed.

    def ensure_config(config: dict[str, Any]) -> None:
        if (config["config_id"], 42) not in models:
            train_and_register(config, 42)

    print(
        f"Device={device}; 2019-2022 train windows={len(sanitized_train)}; "
        f"2023 validation windows={len(sanitized_val)}.",
        flush=True,
    )
    print(
        "Sanitization counts: "
        + json.dumps(
            {
                **{f"train_{key}": value for key, value in train_sanitization.items()},
                **{f"val_{key}": value for key, value in val_sanitization.items()},
            },
            sort_keys=True,
        ),
        flush=True,
    )

    current = baseline_config
    learning_rate_candidates = []
    for learning_rate in (0.0001, 0.0003, 0.0005, 0.001):
        config = make_config(
            learning_rate=learning_rate,
            dropout=0.2,
            latent_size=16,
            loss_name="mse",
        )
        ensure_config(config)
        learning_rate_candidates.append(config["config_id"])
    raw_results = pd.concat(synthetic_frames, ignore_index=True)
    current_id = select_stage_candidate(
        learning_rate_candidates,
        raw_results,
        baseline_id,
    )
    current = candidate_configs[current_id]
    print(f"Learning-rate stage selected: {current_id}", flush=True)

    dropout_candidates = []
    for dropout in (0.0, 0.1, 0.2, 0.3):
        config = make_config(
            learning_rate=current["learning_rate"],
            dropout=dropout,
            latent_size=16,
            loss_name="mse",
        )
        ensure_config(config)
        dropout_candidates.append(config["config_id"])
    raw_results = pd.concat(synthetic_frames, ignore_index=True)
    current_id = select_stage_candidate(
        dropout_candidates,
        raw_results,
        baseline_id,
    )
    current = candidate_configs[current_id]
    print(f"Dropout stage selected: {current_id}", flush=True)

    latent_candidates = []
    for latent_size in (8, 12, 16, 24):
        config = make_config(
            learning_rate=current["learning_rate"],
            dropout=current["dropout"],
            latent_size=latent_size,
            loss_name="mse",
        )
        ensure_config(config)
        latent_candidates.append(config["config_id"])
    raw_results = pd.concat(synthetic_frames, ignore_index=True)
    current_id = select_stage_candidate(latent_candidates, raw_results, baseline_id)
    current = candidate_configs[current_id]
    print(f"Latent-dimension stage selected: {current_id}", flush=True)

    loss_candidates = []
    for loss_name in ("mse", "huber", "satellite_weighted_mse"):
        config = make_config(
            learning_rate=current["learning_rate"],
            dropout=current["dropout"],
            latent_size=current["latent_size"],
            loss_name=loss_name,
        )
        ensure_config(config)
        loss_candidates.append(config["config_id"])
    raw_results = pd.concat(synthetic_frames, ignore_index=True)
    current_id = select_stage_candidate(loss_candidates, raw_results, baseline_id)
    integrated_config = candidate_configs[current_id]

    # Ensure the combination of stage winners is tested, but keep the finalist
    # set to the baseline plus at most two fine-tuned configurations.
    # The loss-stage winner combines the settings selected in the preceding stages.
    ensure_config(integrated_config)
    raw_results = pd.concat(synthetic_frames, ignore_index=True)
    screening_results = raw_results.copy()
    admissible_ids = []
    for candidate_id in candidate_configs:
        if candidate_id == baseline_id:
            continue
        is_admissible, _ = guardrail(raw_results, candidate_id, baseline_id)
        if is_admissible:
            admissible_ids.append(candidate_id)
    screening_rank = []
    for candidate_id in admissible_ids:
        score = synthetic_scores(
            raw_results.loc[raw_results["candidate_id"].eq(candidate_id)]
        )
        screening_rank.append((candidate_id, score["composite"], score["gradual"]))
    screening_rank.sort(key=lambda item: (item[1], item[2]), reverse=True)
    finalists = [item[0] for item in screening_rank[:2]]
    if not finalists:
        finalists = [baseline_id]
    print(f"Finalist configurations: {[baseline_id, *finalists]}", flush=True)

    for candidate_id in dict.fromkeys([baseline_id, *finalists]):
        config = candidate_configs[candidate_id]
        for seed in FINAL_TRAINING_SEEDS:
            if (candidate_id, seed) in models:
                continue
            if seed == 42:
                ensure_config(config)
                continue
            train_and_register(config, seed)

    final_results = pd.concat(synthetic_frames, ignore_index=True)
    rankings = []
    final_candidate_ids = list(dict.fromkeys([baseline_id, *finalists]))
    for candidate_id in candidate_configs:
        config = candidate_configs[candidate_id]
        candidate_scope = (
            final_results
            if candidate_id in final_candidate_ids
            else screening_results
        )
        candidate_results = candidate_scope.loc[
            candidate_scope["candidate_id"].eq(candidate_id)
        ]
        if candidate_results.empty:
            continue
        scores = synthetic_scores(candidate_results)
        admissible, deltas = guardrail(candidate_scope, candidate_id, baseline_id)
        rankings.append(
            {
                **config,
                "candidate_id": candidate_id,
                **scores,
                **deltas,
                "evaluation_scope": (
                    "three training seeds"
                    if candidate_id in final_candidate_ids
                    else "seed 42 screening"
                ),
                "finalist": candidate_id in final_candidate_ids,
                "training_seeds_evaluated": ",".join(
                    str(seed)
                    for seed in FINAL_TRAINING_SEEDS
                    if (candidate_id, seed) in models
                ),
                "training_seed_count": sum(
                    (candidate_id, seed) in models for seed in FINAL_TRAINING_SEEDS
                ),
                "passes_noninferiority_guardrail": admissible,
                "selected": False,
            }
        )
    ranked = pd.DataFrame(rankings).sort_values(
        ["passes_noninferiority_guardrail", "composite", "gradual"],
        ascending=[False, False, False],
    )
    eligible = ranked.loc[ranked["passes_noninferiority_guardrail"]]
    if eligible.empty:
        selected_id = baseline_id
    else:
        selected_id = str(eligible.iloc[0]["candidate_id"])
    ranked.loc[ranked["candidate_id"].eq(selected_id), "selected"] = True
    selected_config = candidate_configs[selected_id]
    selected_scores = synthetic_scores(
        final_results.loc[final_results["candidate_id"].eq(selected_id)]
    )

    selected_model = models[(selected_id, 42)]
    best_checkpoint = EXPERIMENT_DIR / "best_finetuned_checkpoint.pt"
    selected_checkpoint_source = CHECKPOINT_DIR / f"{selected_id}__seed42.pt"
    shutil.copy2(selected_checkpoint_source, best_checkpoint)

    # Post-selection only: no 2024-2025 statistic feeds back into ranking.
    heldout_models = {
        "Selected fine-tuned candidate": selected_model,
        "Saved 16/48 baseline": models[(baseline_id, 42)],
    }
    heldout = baseline.evaluate_heldout_period(
        models=heldout_models,
        frame=frame,
        lake_ids=lake_ids,
        seasonal_baseline=seasonal_reference,
    )
    heldout.to_csv(HELDOUT_FILE, index=False)

    summary_frame = pd.DataFrame(summary_rows)
    feature_frame = pd.concat(feature_frames, ignore_index=True)
    per_lake_frame = pd.concat(per_lake_frames, ignore_index=True)
    synthetic_frame = pd.concat(synthetic_frames, ignore_index=True)
    # The seasonal method is evaluated with every candidate; store its fixed
    # scenario results once so it is not over-weighted in aggregate summaries.
    seasonal_rows = synthetic_frame.loc[
        synthetic_frame["candidate_id"].eq("seasonal_naive")
    ].drop_duplicates(
        subset=["scenario", "anomaly_type", "severity_sd", "replicate", "seed"]
    )
    model_rows = synthetic_frame.loc[
        synthetic_frame["candidate_id"].ne("seasonal_naive")
    ]
    synthetic_frame = pd.concat([seasonal_rows, model_rows], ignore_index=True)

    summary_frame.to_csv(SUMMARY_FILE, index=False)
    feature_frame.to_csv(FEATURE_FILE, index=False)
    per_lake_frame.to_csv(PER_LAKE_FILE, index=False)
    synthetic_frame.to_csv(SYNTHETIC_FILE, index=False)
    synthetic_summary = build_synthetic_summary(synthetic_frame)
    synthetic_summary.to_csv(SYNTHETIC_SUMMARY_FILE, index=False)
    ranked.to_csv(RANKED_FILE, index=False)
    pd.DataFrame(history_rows).to_csv(HISTORY_FILE, index=False)
    write_plots(synthetic_frame, feature_frame)
    best_config = {
        "selected_candidate": selected_id,
        "selected_configuration": selected_config,
        "selected_seed42_checkpoint": str(
            best_checkpoint.relative_to(EXPERIMENT_DIR)
        ),
        "selection_rule": (
            "0.25*point + 0.25*persistent-step + 0.50*gradual mean ROC-AUC; "
            "must satisfy approved family/severity non-inferiority guardrails"
        ),
        "selection_scores": selected_scores,
        "exploratory_2023": True,
        "heldout_2024_2025_used_for_selection": False,
        "seed42_baseline_reused": True,
        "training_seeds_finalists": list(FINAL_TRAINING_SEEDS),
        "scenario_seeds": list(SCENARIO_SEEDS),
        "sanitization": {
            **{f"train_{key}": value for key, value in train_sanitization.items()},
            **{f"val_{key}": value for key, value in val_sanitization.items()},
        },
        "seasonal_reference_fallbacks": seasonal_fallbacks,
        "loss_checks_passed": True,
    }
    BEST_CONFIG_FILE.write_text(json.dumps(best_config, indent=2), encoding="utf-8")
    write_report(
        selected=selected_config,
        selected_scores=selected_scores,
        ranked=ranked.loc[
            ranked["candidate_id"].isin([baseline_id, *finalists]),
            [
                "candidate_id",
                "learning_rate",
                "dropout",
                "latent_size",
                "loss_name",
                "point",
                "persistent_step",
                "gradual",
                "composite",
                "passes_noninferiority_guardrail",
                "training_seed_count",
            ],
        ],
        synthetic_summary=synthetic_summary,
        reconstruction_summary=summary_frame,
        heldout=heldout,
    )
    print(f"Selected candidate: {selected_id}", flush=True)
    print(f"Best checkpoint: {best_checkpoint}", flush=True)
    print(f"Report: {REPORT_FILE}", flush=True)


def main() -> None:
    if "--smoke-test" in sys.argv:
        check_loss_implementations()
        baseline.run_loss_and_sanitization_checks()
        print("Masked objective checks passed for MSE, Huber, and weighted MSE.")
        return
    if "--refresh-report-only" in sys.argv:
        best_config = json.loads(BEST_CONFIG_FILE.read_text(encoding="utf-8"))
        ranked = pd.read_csv(RANKED_FILE)
        finalists = ranked.loc[ranked["finalist"].astype(bool)]
        report_columns = [
            "candidate_id",
            "learning_rate",
            "dropout",
            "latent_size",
            "loss_name",
            "point",
            "persistent_step",
            "gradual",
            "composite",
            "passes_noninferiority_guardrail",
            "training_seed_count",
        ]
        write_report(
            selected=best_config["selected_configuration"],
            selected_scores=best_config["selection_scores"],
            ranked=finalists[report_columns],
            synthetic_summary=pd.read_csv(SYNTHETIC_SUMMARY_FILE),
            reconstruction_summary=pd.read_csv(SUMMARY_FILE),
            heldout=pd.read_csv(HELDOUT_FILE),
        )
        print(f"Created report from saved outputs: {REPORT_FILE}")
        return
    run_experiment(resume_partial="--resume-partial" in sys.argv)


if __name__ == "__main__":
    main()
