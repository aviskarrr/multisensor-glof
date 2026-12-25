"""Run a leakage-safe LSTM autoencoder experiment without modifying source data."""

from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
SOURCE_DIR = PROJECT_ROOT / "src" / "anomaly_detection"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from lstm_autoencoder import LSTMAutoencoder
import synthetic_anomaly_test as point_protocol
import synthetic_growth_test as growth_protocol


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_READY_FILE = PROCESSED_DIR / "model_ready.csv"
WINDOWS_FILE = PROCESSED_DIR / "windows.npz"
SEASONAL_SCORES_FILE = PROJECT_ROOT / "outputs" / "predictions" / "seasonal_scores.csv"
OLD_MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints"
FIGURES_DIR = EXPERIMENT_DIR / "figures"

FEATURES = [
    "S2_NDWI_mean",
    "S2_water_area_km2",
    "VV_mean",
    "VH_mean",
    "GPM_Precipitation_mm",
    "ERA5_temp_C",
    "LST_mean_C",
]
SATELLITE_FEATURES = FEATURES[:4]
FEATURE_FLAGS = {
    "S2_NDWI_mean": "s2_observed",
    "S2_water_area_km2": "s2_observed",
    "VV_mean": "s1_observed",
    "VH_mean": "s1_observed",
}
CONFIGS = (
    {"name": "latent16_hidden48", "latent_size": 16, "hidden_size": 48},
    {"name": "latent16_hidden64", "latent_size": 16, "hidden_size": 64},
    {"name": "latent24_hidden64", "latent_size": 24, "hidden_size": 64},
)
SEED = 42
BATCH_SIZE = 256
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
PATIENCE = 10
GRADIENT_CLIP_NORM = 1.0
DROPOUT = 0.2
WINDOW_LENGTH = 12
TRAIN_YEARS = (2019, 2020, 2021, 2022)
VALIDATION_YEAR = 2023
SCORING_YEARS = tuple(range(2019, 2026))
SYNTHETIC_REPEATS = 10
SYNTHETIC_SEED = 42
SELECTED_LAKE_IDS = (
    "GL083791E28641N",
    "GL083789E28642N",
    "GL083787E28641N",
)

EXPECTED_ARRAYS = {
    "X_train",
    "y_train",
    "mask_train",
    "X_val",
    "y_val",
    "mask_val",
}
OUTPUT_FILES = (
    "experiment_summary.csv",
    "feature_metrics.csv",
    "synthetic_results.csv",
    "best_config.json",
    "training_history.csv",
    "lstm_anomaly_scores.csv",
    "experiment_report.md",
    "per_lake_validation.csv",
    "checkpoint_reference_metrics.csv",
    "score_comparison_metrics.csv",
    "heldout_2024_2025_metrics.csv",
)
FIGURE_FILES = (
    "score_distributions.png",
    "lake_month_heatmaps.png",
    "representative_lakes.png",
    "rank_agreement.png",
)


class LeakageSafeLSTMAutoencoder(nn.Module):
    """Original encoder/decoder with explicit dropout on its latent vector."""

    def __init__(
        self,
        hidden_size: int,
        latent_size: int,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=9,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_size, latent_size)
        self.latent_dropout = nn.Dropout(p=dropout)
        self.decoder = nn.LSTM(
            input_size=latent_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.to_features = nn.Linear(hidden_size, len(FEATURES))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(inputs)
        latent = self.latent_dropout(self.to_latent(hidden[-1]))
        repeated_latent = latent.unsqueeze(1).expand(-1, inputs.size(1), -1)
        decoded, _ = self.decoder(repeated_latent)
        return self.to_features(decoded)


def masked_mse_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked MSE without evaluating invalid target values."""
    if predictions.shape != targets.shape or targets.shape != mask.shape:
        raise ValueError("Predictions, targets, and mask must have identical shapes.")
    if not torch.isfinite(mask).all():
        raise ValueError("The reconstruction mask must contain only finite values.")
    if not torch.logical_or(mask == 0, mask == 1).all():
        raise ValueError("The reconstruction mask must contain only 0/1 values.")

    observed = mask.to(dtype=torch.bool)
    observed_count = int(observed.sum().item())
    if observed_count == 0:
        raise ValueError("Cannot calculate masked MSE with an empty mask.")
    if not torch.isfinite(targets[observed]).all():
        raise ValueError("Observed reconstruction targets must be finite.")
    if not torch.isfinite(predictions[observed]).all():
        raise ValueError("Predictions at observed target positions must be finite.")

    safe_predictions = torch.where(observed, predictions, torch.zeros_like(predictions))
    safe_targets = torch.where(observed, targets, torch.zeros_like(targets))
    return (safe_predictions - safe_targets).square().sum() / observed_count


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_frame_and_windows() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    for path in (MODEL_READY_FILE, WINDOWS_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required experiment input not found: {path}")

    frame = pd.read_csv(MODEL_READY_FILE, dtype={"GL_ID": "string"})
    required_columns = {
        "GL_ID",
        "date",
        "year",
        *FEATURES,
        "s1_observed",
        "s2_observed",
    }
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"model_ready.csv is missing columns: {sorted(missing_columns)}")

    frame["_parsed_date"] = pd.to_datetime(frame["date"], errors="raise")
    frame = frame.sort_values(["GL_ID", "_parsed_date"]).reset_index(drop=True)
    if frame.duplicated(["GL_ID", "_parsed_date"]).any():
        raise ValueError("model_ready.csv contains duplicate lake-month rows.")
    frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)
    if len(frame) != 41_496 or frame["GL_ID"].nunique() != 494:
        raise ValueError(
            "Expected 41,496 monthly rows for 494 lakes; "
            f"found {len(frame):,} rows for {frame['GL_ID'].nunique()} lakes."
        )
    if frame[FEATURES + ["s1_observed", "s2_observed"]].isna().any().any():
        raise ValueError("Model-ready features or observation flags contain NaNs.")
    if not frame[["s1_observed", "s2_observed"]].isin((0, 1)).all().all():
        raise ValueError("Satellite observation flags must contain only 0/1 values.")
    if not np.isfinite(frame[FEATURES].to_numpy(dtype=np.float64)).all():
        raise ValueError("Model-ready feature values must be finite.")

    with np.load(WINDOWS_FILE, allow_pickle=False) as archive:
        if set(archive.files) != EXPECTED_ARRAYS:
            raise ValueError(
                f"Unexpected arrays in windows.npz: {sorted(archive.files)}"
            )
        windows = {name: archive[name].copy() for name in archive.files}

    expected_shapes = {
        "X_train": (18_278, WINDOW_LENGTH, 9),
        "y_train": (18_278, WINDOW_LENGTH, 7),
        "mask_train": (18_278, WINDOW_LENGTH, 7),
        "X_val": (494, WINDOW_LENGTH, 9),
        "y_val": (494, WINDOW_LENGTH, 7),
        "mask_val": (494, WINDOW_LENGTH, 7),
    }
    for name, expected_shape in expected_shapes.items():
        if windows[name].shape != expected_shape:
            raise ValueError(
                f"{name} has shape {windows[name].shape}; expected {expected_shape}."
            )
        if not np.isfinite(windows[name]).all():
            raise ValueError(f"{name} contains non-finite values.")

    verify_windows_match_frame(frame, windows)
    return frame, windows


def build_mask(flags: np.ndarray) -> np.ndarray:
    mask = np.ones((*flags.shape[:-1], len(FEATURES)), dtype=np.float32)
    mask[..., 0:2] = flags[..., 1:2]
    mask[..., 2:4] = flags[..., 0:1]
    return mask


def verify_windows_match_frame(
    frame: pd.DataFrame,
    windows: dict[str, np.ndarray],
) -> None:
    """Prove the saved arrays correspond to current rows/order and masks."""
    train_offset = 0
    validation_offset = 0
    for _, lake_rows in frame.groupby("GL_ID", sort=False):
        ordered = lake_rows.reset_index(drop=True)
        features = ordered[FEATURES].to_numpy(dtype=np.float32)
        flags = ordered[["s1_observed", "s2_observed"]].to_numpy(dtype=np.float32)
        original_inputs = np.concatenate([features, flags], axis=1)
        train_rows = ordered.loc[ordered["year"].between(2019, 2022)]
        if len(train_rows) != 48:
            raise ValueError("Each lake must have 48 monthly training rows (2019-2022).")
        for start in range(48 - WINDOW_LENGTH + 1):
            end = start + WINDOW_LENGTH
            input_window = original_inputs[start:end]
            target_window = features[start:end]
            mask_window = build_mask(flags[start:end])
            if not np.array_equal(
                windows["X_train"][train_offset], input_window
            ):
                raise ValueError("Saved X_train ordering/content differs from model_ready.csv.")
            if not np.array_equal(windows["y_train"][train_offset], target_window):
                raise ValueError("Saved y_train differs from model_ready.csv.")
            if not np.array_equal(windows["mask_train"][train_offset], mask_window):
                raise ValueError("Saved mask_train differs from observation flags.")
            train_offset += 1

        validation = ordered.loc[ordered["year"].eq(VALIDATION_YEAR)]
        if len(validation) != WINDOW_LENGTH:
            raise ValueError("Every lake must have 12 monthly validation rows in 2023.")
        val_features = validation[FEATURES].to_numpy(dtype=np.float32)
        val_flags = validation[["s1_observed", "s2_observed"]].to_numpy(
            dtype=np.float32
        )
        val_inputs = np.concatenate([val_features, val_flags], axis=1)
        val_mask = build_mask(val_flags)
        if not np.array_equal(windows["X_val"][validation_offset], val_inputs):
            raise ValueError("Saved X_val ordering/content differs from model_ready.csv.")
        if not np.array_equal(windows["y_val"][validation_offset], val_features):
            raise ValueError("Saved y_val differs from model_ready.csv.")
        if not np.array_equal(windows["mask_val"][validation_offset], val_mask):
            raise ValueError("Saved mask_val differs from observation flags.")
        validation_offset += 1

    if train_offset != len(windows["X_train"]) or validation_offset != 494:
        raise ValueError("Unexpected saved-window counts.")


def sanitize_inputs(inputs: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Replace missing satellite inputs by the standardized zero sentinel."""
    if inputs.ndim != 3 or inputs.shape[-1] != 9:
        raise ValueError("Expected window inputs with shape (windows, months, 9).")
    if not np.isfinite(inputs).all():
        raise ValueError("Input windows must be finite before satellite sanitization.")

    sanitized = inputs.copy()
    s1_missing = sanitized[..., 7] == 0
    s2_missing = sanitized[..., 8] == 0
    stats = {
        "s1_missing_months": int(s1_missing.sum()),
        "s2_missing_months": int(s2_missing.sum()),
        "vv_values_replaced": int(s1_missing.sum()),
        "vh_values_replaced": int(s1_missing.sum()),
        "ndwi_values_replaced": int(s2_missing.sum()),
        "water_area_values_replaced": int(s2_missing.sum()),
    }
    sanitized[..., 0:2] = np.where(s2_missing[..., None], 0.0, sanitized[..., 0:2])
    sanitized[..., 2:4] = np.where(s1_missing[..., None], 0.0, sanitized[..., 2:4])

    if not np.array_equal(sanitized[..., 7:], inputs[..., 7:]):
        raise AssertionError("Satellite observation flags changed during sanitization.")
    if not np.array_equal(sanitized[..., 4:7], inputs[..., 4:7]):
        raise AssertionError("Climate or LST features changed during sanitization.")
    if not np.array_equal(sanitized[..., 0:2][~s2_missing], inputs[..., 0:2][~s2_missing]):
        raise AssertionError("Observed Sentinel-2 values changed during sanitization.")
    if not np.array_equal(sanitized[..., 2:4][~s1_missing], inputs[..., 2:4][~s1_missing]):
        raise AssertionError("Observed Sentinel-1 values changed during sanitization.")
    if np.any(sanitized[..., 0:2][s2_missing] != 0):
        raise AssertionError("Missing Sentinel-2 inputs were not reset to zero.")
    if np.any(sanitized[..., 2:4][s1_missing] != 0):
        raise AssertionError("Missing Sentinel-1 inputs were not reset to zero.")
    return sanitized.astype(np.float32, copy=False), stats


def verify_mask_contract(windows: dict[str, np.ndarray]) -> None:
    for split in ("train", "val"):
        inputs = windows[f"X_{split}"]
        masks = windows[f"mask_{split}"]
        if not np.isin(masks, (0, 1)).all():
            raise ValueError(f"{split} target masks must be binary.")
        if not np.array_equal(masks[..., 0:2], inputs[..., 8:9].repeat(2, axis=2)):
            raise ValueError(f"{split} S2 masks do not match s2_observed.")
        if not np.array_equal(masks[..., 2:4], inputs[..., 7:8].repeat(2, axis=2)):
            raise ValueError(f"{split} S1 masks do not match s1_observed.")
        if not np.all(masks[..., 4:7] == 1):
            raise ValueError(f"{split} climate/LST target masks unexpectedly changed.")


def run_loss_and_sanitization_checks(
    windows: dict[str, np.ndarray] | None = None,
) -> dict[str, int]:
    predictions = torch.tensor([[[2.0, 3.0, 9.0]]], requires_grad=True)
    finite_targets = torch.tensor([[[1.0, 1.0, 7.0]]])
    finite_mask = torch.tensor([[[1.0, 1.0, 0.0]]])
    finite_loss = masked_mse_loss(predictions, finite_targets, finite_mask)
    if not torch.isclose(finite_loss, torch.tensor(2.5)):
        raise AssertionError("Finite observed targets produced an unexpected masked MSE.")

    masked_nan_targets = torch.tensor([[[1.0, float("nan"), float("inf")]]])
    masked_nan_mask = torch.tensor([[[1.0, 0.0, 0.0]]])
    masked_predictions = torch.tensor([[[2.0, 100.0, -100.0]]], requires_grad=True)
    masked_nan_loss = masked_mse_loss(
        masked_predictions,
        masked_nan_targets,
        masked_nan_mask,
    )
    if not torch.isfinite(masked_nan_loss) or masked_nan_loss.item() != 1.0:
        raise AssertionError("Masked NaN/Inf targets affected the masked loss.")
    masked_nan_loss.backward()
    if not torch.isfinite(masked_predictions.grad).all():
        raise AssertionError("Masked NaN/Inf targets caused non-finite gradients.")
    if not torch.equal(masked_predictions.grad[..., 1:], torch.zeros_like(masked_predictions.grad[..., 1:])):
        raise AssertionError("Masked target positions received nonzero gradients.")

    try:
        masked_mse_loss(
            torch.tensor([[[0.0, 0.0]]]),
            torch.tensor([[[float("nan"), 1.0]]]),
            torch.tensor([[[1.0, 0.0]]]),
        )
    except ValueError as error:
        if "Observed reconstruction targets must be finite" not in str(error):
            raise
    else:
        raise AssertionError("A non-finite observed target was not rejected.")

    if windows is None:
        return {"loss_cases_passed": 3}

    verify_mask_contract(windows)
    sanitized_train, train_stats = sanitize_inputs(windows["X_train"])
    sanitized_val, val_stats = sanitize_inputs(windows["X_val"])
    for split_inputs, sanitized in (
        (windows["X_train"], sanitized_train),
        (windows["X_val"], sanitized_val),
    ):
        s1_missing = split_inputs[..., 7] == 0
        s2_missing = split_inputs[..., 8] == 0
        if np.any(sanitized[..., 0:2][s2_missing] != 0):
            raise AssertionError("Sanitized S2 inputs contain nonzero missing values.")
        if np.any(sanitized[..., 2:4][s1_missing] != 0):
            raise AssertionError("Sanitized S1 inputs contain nonzero missing values.")
    return {
        "loss_cases_passed": 3,
        "train_s1_missing_months": train_stats["s1_missing_months"],
        "train_s2_missing_months": train_stats["s2_missing_months"],
        "val_s1_missing_months": val_stats["s1_missing_months"],
        "val_s2_missing_months": val_stats["s2_missing_months"],
    }


def total_masked_loss(
    model: nn.Module,
    batches: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_squared_error = 0.0
    total_mask_count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets, masks in batches:
            inputs = inputs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)
            batch_loss = masked_mse_loss(predictions, targets, masks)
            if training:
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                optimizer.step()
            mask_count = int(masks.sum().item())
            total_squared_error += float(batch_loss.item()) * mask_count
            total_mask_count += mask_count

    if total_mask_count == 0:
        raise ValueError("Cannot calculate epoch loss with an empty mask.")
    return total_squared_error / total_mask_count


def train_model(
    config: dict[str, Any],
    train_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    val_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    save_checkpoint: bool = True,
) -> tuple[LeakageSafeLSTMAutoencoder, list[dict[str, Any]], dict[str, Any]]:
    set_seed(SEED)
    model = LeakageSafeLSTMAutoencoder(
        hidden_size=config["hidden_size"],
        latent_size=config["latent_size"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(*(torch.from_numpy(array) for array in train_arrays)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(*(torch.from_numpy(array) for array in val_arrays)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_validation_loss = math.inf
    best_epoch = 0
    best_training_loss = math.nan
    epochs_without_improvement = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = total_masked_loss(model, train_loader, device, optimizer)
        validation_loss = total_masked_loss(model, val_loader, device)
        history.append(
            {
                "model": config["name"],
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "best_validation_so_far": min(best_validation_loss, validation_loss),
            }
        )
        print(
            f"{config['name']} epoch {epoch:03d}: "
            f"train={train_loss:.6f} validation={validation_loss:.6f}",
            flush=True,
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_training_loss = train_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            print(f"{config['name']} early-stopped at epoch {epoch}.", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"{config['name']} did not produce a validation checkpoint.")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    metadata = {
        **config,
        "sequence_length": WINDOW_LENGTH,
        "input_features": 9,
        "output_features": 7,
        "lstm_layers": 1,
        "dropout": DROPOUT,
        "dropout_location": "latent representation before decoder",
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "seed": SEED,
        "best_epoch": best_epoch,
        "best_train_loss": best_training_loss,
        "best_validation_loss": best_validation_loss,
    }
    checkpoint_path = OUTPUT_CHECKPOINT_DIR / f"{config['name']}.pt"
    if save_checkpoint:
        torch.save(
            {
                "state_dict": best_state,
                "metadata": metadata,
            },
            checkpoint_path,
        )
        print(f"Saved new checkpoint: {checkpoint_path}", flush=True)
    return model, history, metadata


def predict(model: nn.Module, inputs: np.ndarray, batch_size: int = BATCH_SIZE) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size])
            chunks.append(model(batch).cpu().numpy())
    if not chunks:
        raise ValueError("Cannot predict an empty input array.")
    return np.concatenate(chunks, axis=0)


def metric_bundle(
    predictions: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
) -> tuple[float, pd.DataFrame, np.ndarray, np.ndarray]:
    if predictions.shape != targets.shape or targets.shape != masks.shape:
        raise ValueError("Prediction, target, and mask arrays must have identical shapes.")
    observed = masks.astype(bool)
    if not np.isfinite(predictions[observed]).all():
        raise ValueError("Model produced non-finite values at observed target positions.")
    if not np.isfinite(targets[observed]).all():
        raise ValueError("Validation targets are non-finite at observed positions.")
    differences = predictions - targets
    squared = np.where(observed, differences * differences, 0.0)
    feature_counts = observed.sum(axis=(0, 1))
    feature_mse = squared.sum(axis=(0, 1)) / feature_counts
    feature_metrics = pd.DataFrame(
        {
            "feature": FEATURES,
            "mse": feature_mse,
            "valid_target_elements": feature_counts,
        }
    )
    per_lake_counts = observed.sum(axis=(1, 2))
    per_lake_mse = squared.sum(axis=(1, 2)) / per_lake_counts
    overall_mse = float(squared.sum() / observed.sum())
    return overall_mse, feature_metrics, per_lake_mse, squared


def satellite_mse(
    predictions: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
) -> tuple[float, np.ndarray, int]:
    observed = masks[..., :4].astype(bool)
    if not np.isfinite(predictions[..., :4][observed]).all():
        raise ValueError("Non-finite satellite predictions at observed targets.")
    if not np.isfinite(targets[..., :4][observed]).all():
        raise ValueError("Non-finite satellite targets at observed positions.")
    squared = np.where(
        observed,
        (predictions[..., :4] - targets[..., :4]) ** 2,
        0.0,
    )
    counts_by_feature = observed.sum(axis=(0, 1))
    mse_by_feature = squared.sum(axis=(0, 1)) / counts_by_feature
    total_count = int(observed.sum())
    return float(squared.sum() / total_count), mse_by_feature, total_count


def evaluate_old_checkpoint_references(
    original_inputs: np.ndarray,
    sanitized_inputs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for model_name, filename, latent_size, hidden_size in point_protocol.MODEL_SPECS:
        checkpoint_path = OLD_MODEL_DIR / filename
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Expected existing checkpoint reference is missing: {checkpoint_path}"
            )
        old_model = LSTMAutoencoder(
            input_size=9,
            hidden_size=hidden_size,
            latent_size=latent_size,
            output_size=7,
        )
        old_model.load_state_dict(
            torch.load(checkpoint_path, map_location="cpu", weights_only=True),
            strict=True,
        )
        old_model.eval()
        for input_condition, inputs in (
            ("original_interpolated_inputs", original_inputs),
            ("sanitized_inputs", sanitized_inputs),
        ):
            outputs = predict(old_model, inputs)
            overall, _, _, _ = metric_bundle(outputs, targets, masks)
            satellite_overall, satellite_features, satellite_count = satellite_mse(
                outputs, targets, masks
            )
            rows.append(
                {
                    "checkpoint_label": model_name,
                    "checkpoint_file": filename,
                    "latent_size": latent_size,
                    "hidden_size": hidden_size,
                    "input_condition": input_condition,
                    "validation_mse_7_features": overall,
                    "validation_mse_satellite_4_features": satellite_overall,
                    "satellite_valid_target_elements": satellite_count,
                    **{
                        f"{feature}_mse": float(value)
                        for feature, value in zip(SATELLITE_FEATURES, satellite_features)
                    },
                    "interpretation": (
                        "Exploratory only: checkpoint was trained on unsanitized inputs."
                    ),
                }
            )
    return pd.DataFrame(rows)


def observed_seasonal_reference(
    frame: pd.DataFrame,
    lake_ids: list[str],
) -> tuple[np.ndarray, dict[str, int]]:
    """Recreate the 2019-2022 training-reference monthly means."""
    return point_protocol.make_seasonal_baseline(frame, lake_ids)


def evaluate_sudden_step(
    replicate: int,
    models: dict[str, nn.Module],
    inputs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    seasonal_baseline: np.ndarray,
    feature_stds: dict[str, float],
) -> list[dict[str, Any]]:
    """Test persistent step changes beginning in month 7 of 2023."""
    rng = np.random.default_rng(SYNTHETIC_SEED + replicate)
    cases = list(product(point_protocol.ANOMALY_TYPES, point_protocol.SIZES_SD))
    counts = np.full(len(cases), 5, dtype=int)
    counts[rng.choice(len(cases), size=4, replace=False)] += 1
    order = rng.permutation(len(cases))
    chosen: set[int] = set()
    assignments: list[dict[str, int | str]] = []
    for case_index in order:
        anomaly_type, size_sd = cases[case_index]
        features = (0, 1) if anomaly_type in ("water_jump", "water_drop") else (2, 3)
        eligible_observations = (
            (masks[:, 6:12, features[0]] == 1)
            & (masks[:, 6:12, features[1]] == 1)
        ).any(axis=1)
        available = np.asarray(
            [i for i in np.flatnonzero(eligible_observations) if i not in chosen],
            dtype=int,
        )
        case_count = int(counts[case_index])
        if len(available) < case_count:
            raise ValueError(
                f"Insufficient lakes for sudden-step {anomaly_type}/{size_sd} SD."
            )
        selected = rng.choice(available, size=case_count, replace=False)
        for lake_index in selected:
            direction = -1 if anomaly_type == "water_drop" else 1
            if anomaly_type == "vv_vh_shift":
                direction = int(rng.choice((-1, 1)))
            assignments.append(
                {
                    "lake_index": int(lake_index),
                    "anomaly_type": anomaly_type,
                    "size_sd": int(size_sd),
                    "direction": direction,
                }
            )
            chosen.add(int(lake_index))

    modified_inputs = inputs.copy()
    modified_targets = targets.copy()
    affected: set[int] = set()
    feature_pairs = {
        "water_jump": (0, 1),
        "water_drop": (0, 1),
        "vv_vh_shift": (2, 3),
    }
    assignment_cases: dict[tuple[str, int], list[int]] = {}
    for assignment in assignments:
        lake_index = int(assignment["lake_index"])
        anomaly_type = str(assignment["anomaly_type"])
        size_sd = int(assignment["size_sd"])
        delta_sign = int(assignment["direction"])
        pair = feature_pairs[anomaly_type]
        applied_months = 0
        for month_index in range(6, 12):
            if masks[lake_index, month_index, pair[0]] != 1:
                continue
            applied_months += 1
            for feature_index in pair:
                feature = FEATURES[feature_index]
                delta = delta_sign * size_sd * feature_stds[feature]
                modified_inputs[lake_index, month_index, feature_index] += delta
                modified_targets[lake_index, month_index, feature_index] += delta
        if applied_months == 0:
            raise AssertionError("A selected sudden-step lake had no affected month.")
        affected.add(lake_index)
        assignment_cases.setdefault((anomaly_type, size_sd), []).append(lake_index)

    scores_by_method = {
        name: growth_protocol.mean_last_six_month_satellite_error(
            predict(model, modified_inputs),
            modified_targets,
            masks,
        )
        for name, model in models.items()
    }
    scores_by_method["Seasonal baseline"] = (
        growth_protocol.mean_last_six_month_satellite_error(
            seasonal_baseline,
            modified_targets[..., :4],
            masks[..., :4],
        )
    )
    untouched = np.asarray([i for i in range(len(inputs)) if i not in affected], dtype=int)
    results = []
    for (anomaly_type, size_sd), positive_indices in assignment_cases.items():
        positive_indices = np.asarray(positive_indices, dtype=int)
        labels = np.concatenate(
            [np.ones(len(positive_indices), dtype=int), np.zeros(len(untouched), dtype=int)]
        )
        for method, scores in scores_by_method.items():
            auc = float(
                point_protocol.roc_auc_score(
                    labels,
                    np.concatenate([scores[positive_indices], scores[untouched]]),
                )
            )
            results.append(
                {
                    "scenario": "sudden_persistent_step",
                    "anomaly_type": anomaly_type,
                    "severity_sd": size_sd,
                    "replicate": replicate + 1,
                    "seed": SYNTHETIC_SEED + replicate,
                    "method": method,
                    "anomaly_lakes": int(len(positive_indices)),
                    "untouched_lakes": int(len(untouched)),
                    "roc_auc": auc,
                    "scoring_period": "last six months of 2023",
                    "exploratory_2023": True,
                }
            )
    return results


def run_synthetic_evaluations(
    models: dict[str, LeakageSafeLSTMAutoencoder],
    windows: dict[str, np.ndarray],
    seasonal_baseline: np.ndarray,
    feature_stds: dict[str, float],
) -> pd.DataFrame:
    synthetic_targets = windows["y_val"].copy()
    synthetic_inputs = windows["X_val"].copy()
    synthetic_masks = windows["mask_val"]
    # Targets at masked positions are not observations; align their sentinels to inputs.
    synthetic_targets[synthetic_masks == 0] = 0.0
    if not np.array_equal(synthetic_inputs[..., :7], synthetic_targets):
        raise AssertionError(
            "Sanitized validation inputs and masked synthetic targets do not align."
        )
    if not np.array_equal(
        synthetic_inputs[..., 7:],
        windows["X_val"][..., 7:],
    ):
        raise AssertionError("Sanitization changed validation observation flags.")

    named_models = {
        f"Corrected {name.replace('latent', '').replace('_hidden', '/')}": model
        for name, model in models.items()
    }
    rows: list[dict[str, Any]] = []
    for replicate in range(SYNTHETIC_REPEATS):
        point_rows = point_protocol.evaluate_replicate(
            replicate=replicate,
            models=named_models,
            pca_models={},
            X_val=synthetic_inputs,
            y_val=synthetic_targets,
            masks=synthetic_masks,
            seasonal_baseline=seasonal_baseline,
            stds=feature_stds,
        )
        for row in point_rows:
            rows.append(
                {
                    "scenario": "point_anomaly",
                    "anomaly_type": row["anomaly_type"],
                    "severity_sd": row["size_sd"],
                    "replicate": row["replicate"],
                    "seed": row["seed"],
                    "method": row["model"],
                    "anomaly_lakes": row["anomaly_lakes"],
                    "untouched_lakes": row["untouched_lakes"],
                    "roc_auc": row["roc_auc"],
                    "scoring_period": "selected single month in 2023",
                    "exploratory_2023": True,
                }
            )

        rows.extend(
            evaluate_sudden_step(
                replicate=replicate,
                models=named_models,
                inputs=synthetic_inputs,
                targets=synthetic_targets,
                masks=synthetic_masks,
                seasonal_baseline=seasonal_baseline,
                feature_stds=feature_stds,
            )
        )

        growth_windows = {
            "X_val": synthetic_inputs,
            "y_val": synthetic_targets,
            "mask_val": synthetic_masks,
        }
        gradual_rows = growth_protocol.evaluate_seed(
            replicate=replicate,
            windows=growth_windows,
            models=named_models,
            pca_models={},
            seasonal_baseline=seasonal_baseline,
            feature_stds=feature_stds,
        )
        for row in gradual_rows:
            rows.append(
                {
                    "scenario": "gradual_growth",
                    "anomaly_type": "water_growth",
                    "severity_sd": row["size_sd"],
                    "replicate": row["replicate"],
                    "seed": row["seed"],
                    "method": row["method"],
                    "anomaly_lakes": row["anomaly_lakes"],
                    "untouched_lakes": row["untouched_lakes"],
                    "roc_auc": row["roc_auc"],
                    "scoring_period": "linear ramp over last six months of 2023",
                    "exploratory_2023": True,
                }
            )
        print(f"Completed synthetic replicate {replicate + 1}/{SYNTHETIC_REPEATS}.", flush=True)

    results = pd.DataFrame(rows)
    if results.empty or results["roc_auc"].isna().any():
        raise ValueError("Synthetic evaluation returned empty or non-finite AUC results.")
    return results


def summarize_synthetic(results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results.groupby(
            ["scenario", "method", "anomaly_type", "severity_sd"],
            sort=True,
            dropna=False,
        )
        .agg(
            replicates=("roc_auc", "count"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            anomaly_lakes_mean=("anomaly_lakes", "mean"),
            untouched_lakes_mean=("untouched_lakes", "mean"),
        )
        .reset_index()
    )
    return summary


def select_best_config(
    configs: list[dict[str, Any]],
    summary: pd.DataFrame,
) -> tuple[str, dict[str, Any]]:
    scores = {}
    for config in configs:
        method = f"Corrected {config['name'].replace('latent', '').replace('_hidden', '/')}"
        method_rows = summary.loc[summary["method"].eq(method)]
        def scenario_mean(name: str) -> float:
            values = method_rows.loc[
                method_rows["scenario"].eq(name), "roc_auc_mean"
            ]
            if values.empty:
                raise ValueError(f"No {name} synthetic results for {method}.")
            return float(values.mean())

        point_auc = scenario_mean("point_anomaly")
        sudden_auc = scenario_mean("sudden_persistent_step")
        gradual_auc = scenario_mean("gradual_growth")
        composite = 0.25 * point_auc + 0.25 * sudden_auc + 0.50 * gradual_auc
        scores[config["name"]] = {
            "point_auc_mean": point_auc,
            "sudden_auc_mean": sudden_auc,
            "gradual_auc_mean": gradual_auc,
            "selection_composite": composite,
            "selection_rule": (
                "0.25*point + 0.25*sudden-persistent + 0.50*gradual mean ROC-AUC; "
                "2023 synthetic evidence is exploratory"
            ),
        }
    selected_name = max(
        scores,
        key=lambda name: (
            scores[name]["selection_composite"],
            scores[name]["gradual_auc_mean"],
            -next(c["validation_mse_7_features"] for c in configs if c["name"] == name),
        ),
    )
    return selected_name, scores


def build_validation_outputs(
    models: dict[str, LeakageSafeLSTMAutoencoder],
    configs: list[dict[str, Any]],
    validation_inputs: np.ndarray,
    validation_targets: np.ndarray,
    validation_masks: np.ndarray,
    seasonal_baseline: np.ndarray,
    lake_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    feature_frames = []
    per_lake_frames = []
    summary_rows = []
    predictions_by_model: dict[str, np.ndarray] = {}
    baseline_predictions = np.zeros_like(validation_targets[..., :4])
    for feature_index, _feature in enumerate(SATELLITE_FEATURES):
        baseline_predictions[..., feature_index] = seasonal_baseline[..., feature_index]
    baseline_four_mse, baseline_feature_mse, baseline_count = satellite_mse(
        baseline_predictions,
        validation_targets,
        validation_masks,
    )
    baseline_feature_counts = validation_masks[..., :4].astype(bool).sum(axis=(0, 1))

    baseline_satellite_per_lake = []
    baseline_satellite_counts = []
    baseline_sq = np.where(
        validation_masks[..., :4].astype(bool),
        (baseline_predictions - validation_targets[..., :4]) ** 2,
        0.0,
    )
    for lake_index in range(len(lake_ids)):
        count = int(validation_masks[lake_index, ..., :4].sum())
        baseline_satellite_counts.append(count)
        baseline_satellite_per_lake.append(
            float(baseline_sq[lake_index].sum() / count) if count else math.nan
        )

    for config in configs:
        name = config["name"]
        predictions = predict(models[name], validation_inputs)
        predictions_by_model[name] = predictions
        overall_mse, feature_metrics, per_lake_mse, squared = metric_bundle(
            predictions,
            validation_targets,
            validation_masks,
        )
        satellite_overall, satellite_feature_values, satellite_count = satellite_mse(
            predictions,
            validation_targets,
            validation_masks,
        )
        feature_metrics.insert(0, "model", name)
        feature_frames.append(feature_metrics)

        satellite_counts_by_lake = validation_masks[..., :4].astype(bool).sum(axis=(1, 2))
        model_satellite_sq = np.where(
            validation_masks[..., :4].astype(bool),
            (predictions[..., :4] - validation_targets[..., :4]) ** 2,
            0.0,
        )
        model_satellite_per_lake = model_satellite_sq.sum(axis=(1, 2)) / satellite_counts_by_lake
        per_lake_frames.append(
            pd.DataFrame(
                {
                    "model": name,
                    "GL_ID": lake_ids,
                    "validation_mse_7_features": per_lake_mse,
                    "valid_target_elements_7_features": validation_masks.astype(bool).sum(axis=(1, 2)),
                    "validation_mse_satellite_4_features": model_satellite_per_lake,
                    "satellite_valid_target_elements": satellite_counts_by_lake,
                    "seasonal_naive_mse_satellite_4_features": baseline_satellite_per_lake,
                    "seasonal_satellite_valid_target_elements": baseline_satellite_counts,
                    "satellite_improvement_percent": (
                        100.0
                        * (
                            np.asarray(baseline_satellite_per_lake)
                            - model_satellite_per_lake
                        )
                        / np.asarray(baseline_satellite_per_lake)
                    ),
                }
            )
        )
        summary_rows.append(
            {
                **config,
                "best_epoch": config["best_epoch"],
                "training_loss_at_best_epoch": config["best_train_loss"],
                "validation_mse_7_features": overall_mse,
                "validation_mse_satellite_4_features": satellite_overall,
                "satellite_valid_target_elements": satellite_count,
                "satellite_mse_difference_vs_seasonal": baseline_four_mse - satellite_overall,
                "satellite_improvement_percent_vs_seasonal": (
                    100.0 * (baseline_four_mse - satellite_overall) / baseline_four_mse
                ),
                "training_windows": 18_278,
                "validation_windows": 494,
            }
        )

    feature_frames.append(
        pd.DataFrame(
            [
                {
                    "model": "Seasonal naive (satellite, 4 features)",
                    "feature": feature,
                    "mse": float(baseline_feature_mse[i]),
                    "valid_target_elements": int(baseline_feature_counts[i]),
                }
                for i, feature in enumerate(SATELLITE_FEATURES)
            ]
        )
    )
    summary_rows.append(
        {
            "name": "seasonal_naive_satellite_only",
            "latent_size": np.nan,
            "hidden_size": np.nan,
            "best_epoch": np.nan,
            "best_train_loss": np.nan,
            "validation_mse_7_features": np.nan,
            "training_loss_at_best_epoch": np.nan,
            "validation_mse_satellite_4_features": baseline_four_mse,
            "satellite_valid_target_elements": baseline_count,
            "satellite_mse_difference_vs_seasonal": 0.0,
            "satellite_improvement_percent_vs_seasonal": 0.0,
            "training_windows": np.nan,
            "validation_windows": 494,
        }
    )
    return (
        pd.DataFrame(summary_rows),
        pd.concat(feature_frames, ignore_index=True),
        pd.concat(per_lake_frames, ignore_index=True),
        predictions_by_model,
    )


def build_yearly_score_arrays(
    frame: pd.DataFrame,
    lake_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Make exactly one non-overlapping 12-month window per lake-year."""
    input_windows = []
    target_windows = []
    mask_windows = []
    metadata = []
    for lake_id in lake_ids:
        lake_rows = frame.loc[frame["GL_ID"].eq(lake_id)].sort_values("_parsed_date")
        for year in SCORING_YEARS:
            year_rows = lake_rows.loc[lake_rows["year"].eq(year)]
            if len(year_rows) != WINDOW_LENGTH:
                raise ValueError(f"{lake_id} has {len(year_rows)} rows in {year}; expected 12.")
            features = year_rows[FEATURES].to_numpy(dtype=np.float32)
            flags = year_rows[["s1_observed", "s2_observed"]].to_numpy(dtype=np.float32)
            raw_input = np.concatenate([features, flags], axis=1)[None, ...]
            sanitized, _ = sanitize_inputs(raw_input)
            input_windows.append(sanitized[0])
            target_windows.append(features)
            mask_windows.append(build_mask(flags))
            metadata.extend(
                {
                    "GL_ID": str(lake_id),
                    "date": date.strftime("%Y-%m"),
                    "year": int(year),
                    "month": int(date.month),
                    "s1_observed": int(flag[0]),
                    "s2_observed": int(flag[1]),
                }
                for date, flag in zip(year_rows["_parsed_date"], flags)
            )
    return (
        np.stack(input_windows),
        np.stack(target_windows),
        np.stack(mask_windows),
        pd.DataFrame(metadata),
    )


def load_corrected_checkpoints() -> dict[str, LeakageSafeLSTMAutoencoder]:
    models = {}
    for config in CONFIGS:
        path = OUTPUT_CHECKPOINT_DIR / f"{config['name']}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Corrected checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        metadata = checkpoint["metadata"]
        if (
            metadata.get("latent_size") != config["latent_size"]
            or metadata.get("hidden_size") != config["hidden_size"]
            or metadata.get("dropout") != DROPOUT
            or metadata.get("seed") != SEED
        ):
            raise ValueError(f"Checkpoint configuration mismatch: {path}")
        model = LeakageSafeLSTMAutoencoder(
            hidden_size=config["hidden_size"],
            latent_size=config["latent_size"],
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        models[config["name"]] = model
    return models


def evaluate_heldout_period(
    models: dict[str, LeakageSafeLSTMAutoencoder],
    frame: pd.DataFrame,
    lake_ids: list[str],
    seasonal_baseline: np.ndarray,
) -> pd.DataFrame:
    """Evaluate 2024-2025 once after selection; never feed metrics back into selection."""
    all_inputs, all_targets, all_masks, _ = build_yearly_score_arrays(frame, lake_ids)
    window_years = np.tile(np.asarray(SCORING_YEARS), len(lake_ids))
    window_lakes = np.repeat(np.arange(len(lake_ids)), len(SCORING_YEARS))
    heldout_window_mask = np.isin(window_years, (2024, 2025))
    if int(heldout_window_mask.sum()) != len(lake_ids) * 2:
        raise AssertionError("Expected one 2024 and one 2025 window per lake.")
    inputs = all_inputs[heldout_window_mask]
    targets = all_targets[heldout_window_mask]
    masks = all_masks[heldout_window_mask]
    years = window_years[heldout_window_mask]
    test_lake_indices = window_lakes[heldout_window_mask]
    seasonal_by_window = seasonal_baseline[test_lake_indices]
    rows: list[dict[str, Any]] = []

    for year in (2024, 2025):
        year_mask = years == year
        year_targets = targets[year_mask]
        year_masks = masks[year_mask]
        year_baseline = seasonal_by_window[year_mask]
        if len(year_targets) != len(lake_ids):
            raise AssertionError(f"Expected {len(lake_ids)} heldout windows for {year}.")

        baseline_sat_mse, baseline_feature_mse, baseline_count = satellite_mse(
            year_baseline,
            year_targets,
            year_masks,
        )
        baseline_observed = year_masks[..., :4].astype(bool).sum(axis=(0, 1))
        for feature_index, feature in enumerate(SATELLITE_FEATURES):
            rows.append(
                {
                    "model": "Seasonal naive (satellite, 4 features)",
                    "year": year,
                    "feature": feature,
                    "mse": float(baseline_feature_mse[feature_index]),
                    "valid_target_elements": int(baseline_observed[feature_index]),
                    "scope": "feature",
                    "used_for_model_selection": False,
                }
            )
        rows.append(
            {
                "model": "Seasonal naive (satellite, 4 features)",
                "year": year,
                "feature": "ALL_4_SATELLITE_FEATURES",
                "mse": baseline_sat_mse,
                "valid_target_elements": baseline_count,
                "scope": "four-feature aggregate",
                "used_for_model_selection": False,
            }
        )

        for name, model in models.items():
            predictions = predict(model, inputs[year_mask])
            overall_mse, feature_metrics, _, _ = metric_bundle(
                predictions,
                year_targets,
                year_masks,
            )
            satellite_overall, _, satellite_count = satellite_mse(
                predictions,
                year_targets,
                year_masks,
            )
            rows.append(
                {
                    "model": name,
                    "year": year,
                    "feature": "ALL_7_FEATURES",
                    "mse": overall_mse,
                    "valid_target_elements": int(year_masks.sum()),
                    "scope": "seven-feature aggregate",
                    "used_for_model_selection": False,
                }
            )
            rows.append(
                {
                    "model": name,
                    "year": year,
                    "feature": "ALL_4_SATELLITE_FEATURES",
                    "mse": satellite_overall,
                    "valid_target_elements": satellite_count,
                    "scope": "four-feature aggregate",
                    "used_for_model_selection": False,
                }
            )
            for feature_row in feature_metrics.to_dict("records"):
                rows.append(
                    {
                        "model": name,
                        "year": year,
                        "feature": feature_row["feature"],
                        "mse": float(feature_row["mse"]),
                        "valid_target_elements": int(
                            feature_row["valid_target_elements"]
                        ),
                        "scope": "feature",
                        "used_for_model_selection": False,
                    }
                )
        print(f"Completed heldout reconstruction evaluation for {year}.", flush=True)
    return pd.DataFrame(rows)


def generate_anomaly_scores(
    selected_model: LeakageSafeLSTMAutoencoder,
    frame: pd.DataFrame,
    lake_ids: list[str],
) -> pd.DataFrame:
    all_inputs, all_targets, all_masks, metadata = build_yearly_score_arrays(frame, lake_ids)
    reconstructions = predict(selected_model, all_inputs)
    score_rows = []
    rows_per_window = WINDOW_LENGTH
    for window_index in range(len(all_inputs)):
        target = all_targets[window_index]
        prediction = reconstructions[window_index]
        mask = all_masks[window_index]
        meta_start = window_index * rows_per_window
        for month_index in range(WINDOW_LENGTH):
            valid = mask[month_index, :4].astype(bool)
            errors = np.full(4, np.nan, dtype=np.float64)
            errors[valid] = (
                prediction[month_index, :4][valid] - target[month_index, :4][valid]
            ) ** 2
            row_meta = metadata.iloc[meta_start + month_index]
            score_rows.append(
                {
                    "GL_ID": row_meta["GL_ID"],
                    "date": row_meta["date"],
                    "year": int(row_meta["year"]),
                    "month": int(row_meta["month"]),
                    "lstm_satellite_score": (
                        float(np.nanmean(errors)) if valid.any() else np.nan
                    ),
                    "n_valid_features": int(valid.sum()),
                    **{
                        f"{feature}_squared_error": float(errors[i]) if valid[i] else np.nan
                        for i, feature in enumerate(SATELLITE_FEATURES)
                    },
                    "s1_observed": int(row_meta["s1_observed"]),
                    "s2_observed": int(row_meta["s2_observed"]),
                }
            )
    scores = pd.DataFrame(score_rows)
    if scores.duplicated(["GL_ID", "date"]).any():
        raise AssertionError("Yearly windows produced duplicate lake-month anomaly scores.")
    expected_rows = len(lake_ids) * len(SCORING_YEARS) * WINDOW_LENGTH
    if len(scores) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} lake-month scores; got {len(scores)}.")
    return scores


def training_reference_percentile(
    values: pd.Series,
    reference_values: pd.Series,
) -> np.ndarray:
    reference = np.sort(reference_values.dropna().to_numpy(dtype=np.float64))
    selected = values.to_numpy(dtype=np.float64)
    result = np.full(len(selected), np.nan, dtype=np.float64)
    finite = np.isfinite(selected)
    left = np.searchsorted(reference, selected[finite], side="left")
    right = np.searchsorted(reference, selected[finite], side="right")
    result[finite] = 100.0 * (left + right) / (2.0 * len(reference))
    return result


def compare_score_methods(
    lstm_scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not SEASONAL_SCORES_FILE.is_file():
        raise FileNotFoundError(f"Existing seasonal scores not found: {SEASONAL_SCORES_FILE}")
    seasonal = pd.read_csv(SEASONAL_SCORES_FILE, dtype={"GL_ID": "string"})
    required = {"GL_ID", "date", "score", "s1_observed", "s2_observed"}
    missing = required - set(seasonal.columns)
    if missing:
        raise ValueError(f"seasonal_scores.csv is missing columns: {sorted(missing)}")
    if seasonal.duplicated(["GL_ID", "date"]).any():
        raise ValueError("seasonal_scores.csv contains duplicate lake-month keys.")
    seasonal["_month_key"] = pd.to_datetime(seasonal["date"], errors="raise").dt.to_period("M").astype(str)
    lstm = lstm_scores.copy()
    lstm["_month_key"] = pd.to_datetime(lstm["date"], errors="raise").dt.to_period("M").astype(str)
    seasonal["GL_ID"] = seasonal["GL_ID"].astype("string")
    common = lstm.merge(
        seasonal[
            [
                "GL_ID",
                "_month_key",
                "score",
                "s1_observed",
                "s2_observed",
            ]
        ],
        on=["GL_ID", "_month_key"],
        how="inner",
        validate="one_to_one",
        suffixes=("_lstm", "_seasonal"),
    )
    if common.empty:
        raise ValueError("No lake-month keys overlap between LSTM and seasonal scores.")
    if not np.array_equal(
        common["s1_observed_lstm"].to_numpy(dtype=int),
        common["s1_observed_seasonal"].to_numpy(dtype=int),
    ) or not np.array_equal(
        common["s2_observed_lstm"].to_numpy(dtype=int),
        common["s2_observed_seasonal"].to_numpy(dtype=int),
    ):
        raise ValueError("LSTM and seasonal score observation masks differ.")
    common = common.loc[
        common["lstm_satellite_score"].notna() & common["score"].notna()
    ].copy()
    if common.empty:
        raise ValueError("No common observed lake-month scores remain after masking.")
    common["year"] = pd.to_datetime(common["_month_key"]).dt.year
    reference = common.loc[common["year"].between(2019, 2022)]
    if reference.empty:
        raise ValueError("No 2019-2022 score reference period is available.")
    common["lstm_training_reference_percentile"] = training_reference_percentile(
        common["lstm_satellite_score"],
        reference["lstm_satellite_score"],
    )
    common["seasonal_training_reference_percentile"] = training_reference_percentile(
        common["score"],
        reference["score"],
    )

    rows = []
    subsets = [("all_common_months", common)]
    subsets.extend(
        (f"year_{year}", common.loc[common["year"].eq(year)])
        for year in sorted(common["year"].unique())
    )
    for name, subset in subsets:
        if len(subset) < 2:
            rho, p_value = math.nan, math.nan
        else:
            result = spearmanr(subset["lstm_satellite_score"], subset["score"])
            rho, p_value = float(result.statistic), float(result.pvalue)
        row = {
            "period": name,
            "common_lake_months": len(subset),
            "spearman_rho_raw_scores": rho,
            "spearman_p_value": p_value,
        }
        for fraction in (0.05, 0.10):
            count = max(1, int(math.ceil(len(subset) * fraction)))
            lstm_top = set(
                subset.nlargest(count, "lstm_satellite_score")["GL_ID"].astype(str)
                + "|"
                + subset.nlargest(count, "lstm_satellite_score")["_month_key"]
            )
            seasonal_top = set(
                subset.nlargest(count, "score")["GL_ID"].astype(str)
                + "|"
                + subset.nlargest(count, "score")["_month_key"]
            )
            row[f"top_{int(fraction * 100)}_percent_count"] = count
            row[f"top_{int(fraction * 100)}_percent_overlap"] = len(lstm_top & seasonal_top)
            row[f"top_{int(fraction * 100)}_percent_jaccard"] = (
                len(lstm_top & seasonal_top) / len(lstm_top | seasonal_top)
                if lstm_top | seasonal_top
                else math.nan
            )
        rows.append(row)
    return common, pd.DataFrame(rows)


def generate_figures(common: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 140})

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.hist(
        common["seasonal_training_reference_percentile"],
        bins=np.linspace(0, 100, 26),
        alpha=0.55,
        label="Seasonal baseline",
        density=True,
    )
    ax.hist(
        common["lstm_training_reference_percentile"],
        bins=np.linspace(0, 100, 26),
        alpha=0.55,
        label="Leakage-safe LSTM AE",
        density=True,
    )
    ax.set(
        title="Anomaly-score distributions on a training-reference percentile scale",
        xlabel="Percentile within each method's 2019-2022 score reference",
        ylabel="Density",
        xlim=(0, 100),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "score_distributions.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    for ax, column, title in (
        (
            axes[0],
            "seasonal_training_reference_percentile",
            "Seasonal baseline",
        ),
        (
            axes[1],
            "lstm_training_reference_percentile",
            "Leakage-safe LSTM AE",
        ),
    ):
        pivot = common.pivot(index="GL_ID", columns="_month_key", values=column)
        training_mean = (
            common.loc[common["year"].between(2019, 2022)]
            .groupby("GL_ID")[column]
            .mean()
        )
        pivot = pivot.loc[training_mean.sort_values(ascending=False).index]
        matrix = pivot.to_numpy(dtype=float)
        image = ax.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
            vmin=0,
            vmax=100,
        )
        ax.set_title(f"{title} lake-month ranks")
        ax.set_ylabel("Lakes (sorted by 2019-2022 mean rank)")
        tick_positions = np.arange(0, len(pivot.columns), 12)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([pivot.columns[i] for i in tick_positions], rotation=30, ha="right")
        fig.colorbar(image, ax=ax, label="Training-reference percentile (0-100)")
    axes[-1].set_xlabel("Lake-month")
    fig.suptitle("Lake-month anomaly heatmaps (common score rows)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lake_month_heatmaps.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    found = set(common["GL_ID"].astype(str))
    for ax, lake_id in zip(axes, SELECTED_LAKE_IDS):
        subset = common.loc[common["GL_ID"].astype(str).eq(lake_id)].sort_values("_month_key")
        if subset.empty:
            ax.text(0.5, 0.5, f"No common scores for {lake_id}", ha="center", va="center")
            ax.set_title(lake_id)
            continue
        dates = pd.to_datetime(subset["_month_key"])
        ax.plot(
            dates,
            subset["seasonal_training_reference_percentile"],
            label="Seasonal baseline",
            linewidth=1.2,
        )
        ax.plot(
            dates,
            subset["lstm_training_reference_percentile"],
            label="Leakage-safe LSTM AE",
            linewidth=1.2,
        )
        ax.set_title(lake_id)
        ax.set_ylabel("Reference percentile")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper left", ncol=2)
    axes[-1].set_xlabel("Month")
    fig.suptitle("Representative lake score profiles (IDs used by seasonal review)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "representative_lakes.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    scatter = ax.scatter(
        common["seasonal_training_reference_percentile"],
        common["lstm_training_reference_percentile"],
        c=common["year"],
        cmap="viridis",
        s=8,
        alpha=0.45,
    )
    ax.plot([0, 100], [0, 100], linestyle="--", color="black", linewidth=1)
    ax.set(
        title="Seasonal vs. LSTM anomaly-rank agreement",
        xlabel="Seasonal baseline reference percentile",
        ylabel="LSTM AE reference percentile",
        xlim=(0, 100),
        ylim=(0, 100),
    )
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Year (descriptive; no threshold calibration)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rank_agreement.png")
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, floatfmt: str = ".4f") -> str:
    columns = [str(column) for column in frame.columns]

    def render(value: Any) -> str:
        if pd.isna(value):
            return "-"
        if isinstance(value, (float, np.floating)):
            return format(float(value), floatfmt)
        return str(value).replace("|", "\\|").replace("\n", " ")

    rows = [[render(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    widths = [
        max(len(columns[index]), *(len(row[index]) for row in rows))
        for index in range(len(columns))
    ]
    header = "| " + " | ".join(
        column.ljust(widths[index]) for index, column in enumerate(columns)
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def make_report(
    summary: pd.DataFrame,
    feature_metrics: pd.DataFrame,
    per_lake_validation: pd.DataFrame,
    heldout_metrics: pd.DataFrame,
    synthetic_summary: pd.DataFrame,
    selected_name: str,
    selection_scores: dict[str, dict[str, Any]],
    sanitization_stats: dict[str, int],
    seasonal_fallbacks: dict[str, int],
    score_metrics: pd.DataFrame,
    common_scores: pd.DataFrame,
    old_reference_metrics: pd.DataFrame,
    lake_names_available: bool,
) -> str:
    corrected = summary.loc[summary["name"].isin([c["name"] for c in CONFIGS])]
    selected_row = corrected.loc[corrected["name"].eq(selected_name)].iloc[0]
    baseline = summary.loc[summary["name"].eq("seasonal_naive_satellite_only")].iloc[0]
    architecture_rows = corrected[
        [
            "name",
            "best_epoch",
            "training_loss_at_best_epoch",
            "validation_mse_7_features",
            "validation_mse_satellite_4_features",
            "satellite_improvement_percent_vs_seasonal",
        ]
    ]
    architecture_rows = architecture_rows.rename(
        columns={
            "name": "architecture",
            "training_loss_at_best_epoch": "best_epoch_train_loss",
            "validation_mse_7_features": "validation_mse_7_features",
            "validation_mse_satellite_4_features": "validation_mse_satellite_4_features",
            "satellite_improvement_percent_vs_seasonal": "satellite_improvement_percent",
        }
    )
    architecture_rows = markdown_table(architecture_rows, floatfmt=".5f")
    feature_table = feature_metrics.loc[
        feature_metrics["model"].isin([c["name"] for c in CONFIGS])
        | feature_metrics["model"].eq("Seasonal naive (satellite, 4 features)")
    ]
    feature_table = markdown_table(feature_table, floatfmt=".5f")
    synthetic_table = markdown_table(synthetic_summary, floatfmt=".4f")
    lake_summary_rows = []
    for config in CONFIGS:
        lake_rows = per_lake_validation.loc[
            per_lake_validation["model"].eq(config["name"])
        ]
        improvements = lake_rows["satellite_improvement_percent"].dropna()
        lake_summary_rows.append(
            {
                "model": config["name"],
                "lakes_better_than_seasonal": int((improvements > 0).sum()),
                "lakes_compared": int(len(improvements)),
                "percent_lakes_better": (
                    100.0 * float((improvements > 0).mean()) if len(improvements) else math.nan
                ),
                "mean_satellite_improvement_percent": float(improvements.mean()),
                "median_satellite_improvement_percent": float(improvements.median()),
            }
        )
    lake_summary_table = markdown_table(
        pd.DataFrame(lake_summary_rows),
        floatfmt=".2f",
    )
    heldout_table = markdown_table(
        heldout_metrics.loc[
            heldout_metrics["scope"].isin(
                ("seven-feature aggregate", "four-feature aggregate")
            ),
            ["model", "year", "feature", "mse", "valid_target_elements"],
        ],
        floatfmt=".5f",
    )
    legacy_growth_path = (
        PROJECT_ROOT / "outputs" / "tables" / "synthetic_growth_test_2023_per_seed.csv"
    )
    legacy_point_path = (
        PROJECT_ROOT / "outputs" / "tables" / "synthetic_anomaly_test_2023.csv"
    )
    legacy_comparison_text = (
        "Existing unsanitized 2023 synthetic results were not available for comparison."
    )
    if legacy_growth_path.is_file() and legacy_point_path.is_file():
        legacy_growth = pd.read_csv(legacy_growth_path)
        current_synthetic = pd.read_csv(EXPERIMENT_DIR / "synthetic_results.csv")
        old_growth = legacy_growth.loc[legacy_growth["method"].eq("LSTM 16/48")]
        old_growth_by_seed = old_growth.groupby("seed")["roc_auc"].mean()
        legacy_seasonal_growth = legacy_growth.loc[
            legacy_growth["method"].eq("Seasonal baseline")
        ]
        legacy_seasonal_by_seed = legacy_seasonal_growth.groupby("seed")["roc_auc"].mean()
        new_growth = current_synthetic.loc[
            current_synthetic["scenario"].eq("gradual_growth")
            & current_synthetic["method"].eq("Corrected 16/48")
        ]
        new_growth_by_seed = new_growth.groupby("seed")["roc_auc"].mean()
        old_point = pd.read_csv(legacy_point_path)
        old_point_rows = old_point.loc[old_point["model"].eq("LSTM 16/48")]
        current_point = synthetic_summary.loc[
            synthetic_summary["scenario"].eq("point_anomaly")
            & synthetic_summary["method"].eq("Corrected 16/48")
        ]
        legacy_comparison_text = (
            f"Exploratory legacy comparison (same 2023 synthetic period, but old "
            f"unsanitized training and different training settings): 16/48 gradual "
            f"mean across severities changed from "
            f"{old_growth_by_seed.mean():.4f} +/- {old_growth_by_seed.std(ddof=1):.4f} "
            f"to {new_growth_by_seed.mean():.4f} +/- "
            f"{new_growth_by_seed.std(ddof=1):.4f}, where the SD is across 10 "
            f"seed-level means. Existing seasonal baseline remains "
            f"{legacy_seasonal_by_seed.mean():.4f} "
            f"on gradual growth; corrected 16/48 is still lower. Mean point-AUC "
            f"across type/severity cells was {old_point_rows['roc_auc_mean'].mean():.4f} "
            f"for legacy 16/48 and {current_point['roc_auc_mean'].mean():.4f} "
            "for corrected 16/48. These small differences are not a causal estimate "
            "of leakage correction and are not independent because 2023 informed selection."
        )
    old_best = (
        old_reference_metrics.loc[
            old_reference_metrics["input_condition"].eq("sanitized_inputs")
        ]
        .sort_values("validation_mse_7_features")
        .head(1)
    )
    old_reference_text = (
        old_best[
            [
                "checkpoint_label",
                "validation_mse_7_features",
                "validation_mse_satellite_4_features",
            ]
        ]
        if not old_best.empty
        else "No old checkpoint reference metrics were available."
    )
    if not old_best.empty:
        old_reference_text = markdown_table(old_reference_text, floatfmt=".5f")
    old_24_64 = old_reference_metrics.loc[
        old_reference_metrics["checkpoint_label"].eq("LSTM 24/64")
    ]
    old_input_effect = ""
    if {"original_interpolated_inputs", "sanitized_inputs"}.issubset(
        set(old_24_64["input_condition"])
    ):
        old_original = float(
            old_24_64.loc[
                old_24_64["input_condition"].eq("original_interpolated_inputs"),
                "validation_mse_7_features",
            ].iloc[0]
        )
        old_sanitized = float(
            old_24_64.loc[
                old_24_64["input_condition"].eq("sanitized_inputs"),
                "validation_mse_7_features",
            ].iloc[0]
        )
        old_input_effect = (
            f"\nFor the old 24/64 checkpoint, changing only its 2023 inputs from "
            f"interpolated to sanitized changed 7-feature MSE from {old_original:.6f} "
            f"to {old_sanitized:.6f} (delta {old_sanitized - old_original:+.6f}). "
            "That small inference-only delta does not isolate what retraining on "
            "sanitized inputs does."
        )
    score_metrics_text = markdown_table(score_metrics, floatfmt=".4f")

    return f"""# Leakage-safe LSTM Autoencoder experiment

## Protocol and safeguards

- New experiments only; no original checkpoint, scaler, data file, or seasonal output was modified.
- Existing standardized features and fixed scaler parameters were used. No scaler was refit.
- Satellite inputs with `s1_observed == 0` had VV/VH set to the standardized zero sentinel; with `s2_observed == 0`, NDWI/water area were set to zero. Flags, observed satellite values, climate/LST inputs, and existing masks were preserved.
- Sanitization counts over saved windows: training S1 missing months={sanitization_stats['train_s1_missing_months']:,}, S2 missing months={sanitization_stats['train_s2_missing_months']:,}; validation S1 missing months={sanitization_stats['val_s1_missing_months']:,}, S2 missing months={sanitization_stats['val_s2_missing_months']:,}. Each missing satellite value in those channels was replaced in memory.
- The robust masked loss replaces masked targets before subtraction, rejects non-finite observed targets/predictions, and rejects empty or non-binary masks. Three checks passed: finite observed targets, masked NaN/Inf targets including finite gradients, and rejection of non-finite observed targets.
- Split: 18,278 rolling 12-month windows from 2019-2022 for training; 494 one-year 2023 windows for validation/model selection. No 2024-2025 observations were used for selection.
- Architecture: existing one-layer LSTM encoder/decoder (9 inputs, 7 outputs), with explicit dropout p={DROPOUT} on the latent representation before the decoder. Optimizer Adam, learning rate={LEARNING_RATE}, batch size={BATCH_SIZE}, max epochs={MAX_EPOCHS}, early-stop patience={PATIENCE}, gradient clip norm={GRADIENT_CLIP_NORM}, seed={SEED}. This explicit latent dropout is the only architecture change from the existing AE family.
- Checkpoints were saved as new files under `checkpoints/`. Existing checkpoints were inference-only exploratory references.

## Reconstruction comparison

Seasonal baseline validation MSE on the common four satellite features: **{baseline['validation_mse_satellite_4_features']:.6f}** across {int(baseline['satellite_valid_target_elements']):,} valid satellite target elements. Seasonal-reference fallback counts by feature: `{json.dumps(seasonal_fallbacks, sort_keys=True)}`.

{architecture_rows}

Per-feature MSE and valid target counts:

{feature_table}

Per-lake satellite comparison uses each lake's own identical observed targets and denominators:

{lake_summary_table}

The 4-feature comparison uses the same 2023 satellite observations, masks, and denominator for the LSTM and monthly 2019-2022 seasonal-mean baseline. It is a reconstruction/reference-error comparison, not a causal forecasting test. All seven-feature model losses are reported separately because the seasonal baseline does not model climate/LST features.

## Post-selection 2024-2025 reconstruction check

After model selection, each corrected checkpoint was evaluated on one non-overlapping annual window per lake in 2024 and 2025. These results were not used for selection. Seasonal baseline MSE is shown only for its four satellite features; the CSV also contains per-feature counts and MSE. This is an unlabeled reconstruction check, not an independent anomaly-detection benchmark.

{heldout_table}

## Synthetic anomaly detection

The point-anomaly protocol and gradual-growth protocol were reused from the existing evaluation scripts. A separate, explicitly defined persistent step-change test applies paired satellite-feature shifts from month 7 through month 12. Every condition was repeated with seeds 42-51. ROC-AUC is reported below as mean and sample standard deviation across replicates:

{synthetic_table}

All synthetic scenarios use 2023 validation data, which also informed early stopping/checkpoint selection. They are exploratory and not independent evidence. The persistent step-change scenario is a new in-memory extension; it is not an existing benchmark. The gradual-growth benchmark injects a six-month linear ramp into NDWI and water area. No real GLOF labels are present, and anomaly scores are not confirmed hazard labels.

{legacy_comparison_text}

## Selection and old checkpoint references

Selected corrected architecture: **{selected_name}**. The predeclared selection score was 25% point-AUC, 25% persistent-step AUC, and 50% gradual-growth AUC, averaged over anomaly types/severities; validation MSE was reported and used only as a final tie-breaker, not as the sole selector. Per-architecture synthetic means: `{json.dumps(selection_scores, sort_keys=True)}`.

The best original checkpoint when reevaluated on sanitized validation inputs is shown below. It was trained on unsanitized interpolated inputs, so this is only an exploratory reference and is not a directly equivalent experiment:

{old_reference_text}
{old_input_effect}

The selected corrected architecture has 7-feature validation MSE {selected_row['validation_mse_7_features']:.6f}; the best reconstruction-only architecture is {corrected.loc[corrected['validation_mse_7_features'].idxmin(), 'name']} at {corrected['validation_mse_7_features'].min():.6f}. The legacy 24/64 checkpoint scored {float(old_24_64.loc[old_24_64['input_condition'].eq('sanitized_inputs'), 'validation_mse_7_features'].iloc[0]):.6f} on sanitized inputs, versus {float(corrected.loc[corrected['name'].eq('latent24_hidden64'), 'validation_mse_7_features'].iloc[0]):.6f} for the corrected retrain. Because the legacy training settings differ (including dropout and learning rate), this gap cannot be attributed to leakage correction alone.

## Four-feature anomaly-score comparison

The selected model scores each lake-month using the four satellite features only. A single non-overlapping calendar-year 12-month window per lake-year yields at most one score per `GL_ID + date`; masked features are excluded from that month's mean. The AE encodes the full year before reconstruction, so scores are **retrospective**, not causal or real-time forecasts.

The seasonal and LSTM score rows were joined by lake and calendar month; satellite masks were checked equal. The score ranks shown in figures are empirical percentiles against each method's 2019-2022 reference-score distribution. No 2024-2025 threshold was calibrated. The LSTM reference values are in-sample training reconstructions, so their percentile scale may be optimistic and is descriptive only.

Common scored lake-months: **{len(common_scores):,}**. Rank agreement and top-tail overlap:

{score_metrics_text}

The outputs include separate score columns and availability flags. Raw score magnitudes are not compared as though their scales were equivalent.

## Limitations and defence-ready interpretation

- Correcting satellite input leakage changes the training input distribution; corrected checkpoints are new experiments, not direct substitutes for the old checkpoints.
- Only one training seed was used for model fitting as requested. Synthetic variability across seeds reflects scenario assignment, not training-seed stability.
- 2023 was used for early stopping and synthetic evaluation, so synthetic AUC has selection bias. A truly independent labelled anomaly benchmark is unavailable.
- Seasonal fallback rows use lake-level observed means where a month-specific training reference is absent. Counts are recorded above.
- The inventory has basin/sub-basin fields but no explicit lake-name field for the selected IDs; representative plots are labeled by `GL_ID`{'' if lake_names_available else ', not by unverified Imja/Tilicho/Thulagi aliases'}.
- Reconstruction errors can indicate unusual observations relative to model fit, but do not establish a GLOF event or hazard.

**Defensible conclusions:** (1) missing satellite inputs were reset to the standardized sentinel before model inference/training and masks remained unchanged; (2) the corrected architectures can be compared on identical observed 2023 targets, and the four-feature seasonal baseline is a matched reference; (3) synthetic comparisons are preliminary because 2023 informed model selection and no labelled independent event set was used.
"""


def ensure_no_target_collisions(reuse_checkpoints: bool) -> None:
    collisions = [
        str(EXPERIMENT_DIR / filename)
        for filename in OUTPUT_FILES
        if (EXPERIMENT_DIR / filename).exists()
    ]
    if OUTPUT_CHECKPOINT_DIR.exists() and not reuse_checkpoints:
        collisions.append(str(OUTPUT_CHECKPOINT_DIR))
    if reuse_checkpoints:
        expected_checkpoints = {
            f"{config['name']}.pt" for config in CONFIGS
        }
        if not OUTPUT_CHECKPOINT_DIR.is_dir():
            collisions.append(f"missing checkpoint directory {OUTPUT_CHECKPOINT_DIR}")
        else:
            existing_checkpoints = {
                path.name for path in OUTPUT_CHECKPOINT_DIR.glob("*.pt")
            }
            if existing_checkpoints != expected_checkpoints:
                collisions.append(
                    "checkpoint set differs from expected: "
                    f"{sorted(existing_checkpoints)}"
                )
    if FIGURES_DIR.exists():
        collisions.append(str(FIGURES_DIR))
    if collisions:
        raise FileExistsError(
            "Refusing to overwrite experiment outputs: " + ", ".join(collisions)
        )


def refresh_existing_report(
    frame: pd.DataFrame,
    windows: dict[str, np.ndarray],
) -> None:
    required = [
        EXPERIMENT_DIR / name
        for name in (
            "experiment_summary.csv",
            "feature_metrics.csv",
            "synthetic_results.csv",
            "best_config.json",
            "score_comparison_metrics.csv",
            "lstm_anomaly_scores.csv",
            "checkpoint_reference_metrics.csv",
            "heldout_2024_2025_metrics.csv",
        )
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot refresh report; required results are missing: "
            + ", ".join(str(path) for path in missing)
        )
    summary = pd.read_csv(EXPERIMENT_DIR / "experiment_summary.csv")
    feature_metrics = pd.read_csv(EXPERIMENT_DIR / "feature_metrics.csv")
    per_lake_validation = pd.read_csv(EXPERIMENT_DIR / "per_lake_validation.csv")
    synthetic_raw = pd.read_csv(EXPERIMENT_DIR / "synthetic_results.csv")
    synthetic_summary = summarize_synthetic(synthetic_raw)
    best_config = json.loads(
        (EXPERIMENT_DIR / "best_config.json").read_text(encoding="utf-8")
    )
    anomaly_scores = pd.read_csv(
        EXPERIMENT_DIR / "lstm_anomaly_scores.csv",
        dtype={"GL_ID": "string"},
    )
    common_scores, score_metrics = compare_score_methods(anomaly_scores)
    _, seasonal_fallbacks = observed_seasonal_reference(
        frame,
        sorted(frame["GL_ID"].astype(str).unique().tolist()),
    )
    _, train_stats = sanitize_inputs(windows["X_train"])
    _, validation_stats = sanitize_inputs(windows["X_val"])
    old_reference = pd.read_csv(
        EXPERIMENT_DIR / "checkpoint_reference_metrics.csv"
    )
    heldout_metrics = pd.read_csv(
        EXPERIMENT_DIR / "heldout_2024_2025_metrics.csv"
    )
    inventory_path = PROJECT_ROOT / "data" / "inventory" / "final_glaciers_master.csv"
    inventory_columns = (
        pd.read_csv(inventory_path, nrows=0).columns if inventory_path.is_file() else []
    )
    lake_names_available = any("name" in str(column).lower() for column in inventory_columns)
    report = make_report(
        summary=summary,
        feature_metrics=feature_metrics,
        per_lake_validation=per_lake_validation,
        heldout_metrics=heldout_metrics,
        synthetic_summary=synthetic_summary,
        selected_name=best_config["selected_model"],
        selection_scores=best_config["selection_scores"],
        sanitization_stats={
            **{f"train_{key}": value for key, value in train_stats.items()},
            **{f"val_{key}": value for key, value in validation_stats.items()},
        },
        seasonal_fallbacks=seasonal_fallbacks,
        score_metrics=score_metrics,
        common_scores=common_scores,
        old_reference_metrics=old_reference,
        lake_names_available=lake_names_available,
    )
    (EXPERIMENT_DIR / "experiment_report.md").write_text(report, encoding="utf-8")
    print("Refreshed experiment_report.md from saved results; no training or checkpoint writes.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run window-sanitization and masked-loss checks only; do not train or write outputs.",
    )
    parser.add_argument(
        "--reuse-trained-checkpoints",
        action="store_true",
        help=(
            "Reproduce the fixed-seed training history in memory and verify it matches "
            "existing checkpoint files without overwriting them."
        ),
    )
    parser.add_argument(
        "--refresh-report-only",
        action="store_true",
        help="Regenerate the report from saved experiment outputs without training.",
    )
    parser.add_argument(
        "--evaluate-heldout-only",
        action="store_true",
        help="Evaluate preserved checkpoints on 2024-2025 once, without model selection.",
    )
    args = parser.parse_args()
    frame, windows = load_frame_and_windows()
    check_results = run_loss_and_sanitization_checks(windows)
    if args.smoke_test:
        print("Sanitized-window and masked-loss checks passed.")
        print(json.dumps(check_results, indent=2))
        return
    if args.refresh_report_only:
        refresh_existing_report(frame, windows)
        return
    if args.evaluate_heldout_only:
        heldout_path = EXPERIMENT_DIR / "heldout_2024_2025_metrics.csv"
        if heldout_path.exists():
            raise FileExistsError(f"Refusing to overwrite heldout results: {heldout_path}")
        lake_ids = sorted(frame["GL_ID"].astype(str).unique().tolist())
        models = load_corrected_checkpoints()
        seasonal_baseline, _ = observed_seasonal_reference(frame, lake_ids)
        heldout_metrics = evaluate_heldout_period(
            models=models,
            frame=frame,
            lake_ids=lake_ids,
            seasonal_baseline=seasonal_baseline,
        )
        heldout_metrics.to_csv(heldout_path, index=False)
        print(f"Saved post-selection 2024-2025 metrics: {heldout_path}")
        return

    ensure_no_target_collisions(args.reuse_trained_checkpoints)
    if not args.reuse_trained_checkpoints:
        OUTPUT_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    set_seed(SEED)

    sanitized_train, train_sanitization = sanitize_inputs(windows["X_train"])
    sanitized_val, val_sanitization = sanitize_inputs(windows["X_val"])
    sanitized_windows = {
        **windows,
        "X_train": sanitized_train,
        "X_val": sanitized_val,
    }
    train_arrays = (
        sanitized_train,
        windows["y_train"].astype(np.float32, copy=True),
        windows["mask_train"].astype(np.float32, copy=True),
    )
    val_arrays = (
        sanitized_val,
        windows["y_val"].astype(np.float32, copy=True),
        windows["mask_val"].astype(np.float32, copy=True),
    )
    lake_ids = sorted(frame["GL_ID"].astype(str).unique().tolist())
    if len(lake_ids) != 494:
        raise ValueError("Expected exactly 494 lake IDs.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}; CPU threads: {torch.get_num_threads()}.", flush=True)
    print("Loss and sanitization checks passed before training.", flush=True)

    models: dict[str, LeakageSafeLSTMAutoencoder] = {}
    histories = []
    config_records = []
    for base_config in CONFIGS:
        model, history, metadata = train_model(
            base_config,
            train_arrays,
            val_arrays,
            device,
            save_checkpoint=not args.reuse_trained_checkpoints,
        )
        if args.reuse_trained_checkpoints:
            checkpoint_path = OUTPUT_CHECKPOINT_DIR / f"{base_config['name']}.pt"
            saved_checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            saved_state = saved_checkpoint["state_dict"]
            current_state = model.state_dict()
            if set(saved_state) != set(current_state) or any(
                not torch.equal(saved_state[name], current_state[name].cpu())
                for name in saved_state
            ):
                raise ValueError(
                    f"Reproduced weights differ from preserved checkpoint {checkpoint_path}."
                )
            if saved_checkpoint["metadata"]["best_epoch"] != metadata["best_epoch"]:
                raise ValueError(
                    f"Reproduced best epoch differs from preserved checkpoint {checkpoint_path}."
                )
            print(
                f"Verified deterministic reproduction; preserved checkpoint unchanged: "
                f"{checkpoint_path}",
                flush=True,
            )
        model.to("cpu")
        models[base_config["name"]] = model
        histories.extend(history)
        config_records.append(metadata)

    # Old checkpoints are measured with both input forms only as exploratory references.
    old_reference_metrics = evaluate_old_checkpoint_references(
        windows["X_val"],
        sanitized_val,
        windows["y_val"],
        windows["mask_val"],
    )

    seasonal_baseline, seasonal_fallbacks = observed_seasonal_reference(frame, lake_ids)
    feature_stds = point_protocol.observed_training_stds(frame)
    summary, feature_metrics, per_lake, validation_predictions = build_validation_outputs(
        models=models,
        configs=config_records,
        validation_inputs=sanitized_val,
        validation_targets=windows["y_val"],
        validation_masks=windows["mask_val"],
        seasonal_baseline=seasonal_baseline,
        lake_ids=lake_ids,
    )

    synthetic_raw = run_synthetic_evaluations(
        models=models,
        windows=sanitized_windows,
        seasonal_baseline=seasonal_baseline,
        feature_stds=feature_stds,
    )
    synthetic_summary = summarize_synthetic(synthetic_raw)
    corrected_configs = [
        row
        for row in config_records
    ]
    for record in corrected_configs:
        val_row = summary.loc[summary["name"].eq(record["name"])].iloc[0]
        record["validation_mse_7_features"] = float(val_row["validation_mse_7_features"])
        record["validation_mse_satellite_4_features"] = float(
            val_row["validation_mse_satellite_4_features"]
        )
    selected_name, selection_scores = select_best_config(
        corrected_configs,
        synthetic_summary,
    )

    heldout_metrics = evaluate_heldout_period(
        models=models,
        frame=frame,
        lake_ids=lake_ids,
        seasonal_baseline=seasonal_baseline,
    )
    selected_model = models[selected_name]
    anomaly_scores = generate_anomaly_scores(selected_model, frame, lake_ids)
    common_scores, score_metrics = compare_score_methods(anomaly_scores)

    inventory_path = PROJECT_ROOT / "data" / "inventory" / "final_glaciers_master.csv"
    lake_names_available = False
    if inventory_path.is_file():
        inventory_columns = pd.read_csv(inventory_path, nrows=0).columns
        lake_names_available = any(
            "name" in column.lower() for column in inventory_columns
        )

    summary.to_csv(EXPERIMENT_DIR / "experiment_summary.csv", index=False)
    feature_metrics.to_csv(EXPERIMENT_DIR / "feature_metrics.csv", index=False)
    synthetic_raw.to_csv(EXPERIMENT_DIR / "synthetic_results.csv", index=False)
    pd.DataFrame(histories).to_csv(EXPERIMENT_DIR / "training_history.csv", index=False)
    per_lake.to_csv(EXPERIMENT_DIR / "per_lake_validation.csv", index=False)
    old_reference_metrics.to_csv(
        EXPERIMENT_DIR / "checkpoint_reference_metrics.csv",
        index=False,
    )
    score_metrics.to_csv(EXPERIMENT_DIR / "score_comparison_metrics.csv", index=False)
    heldout_metrics.to_csv(
        EXPERIMENT_DIR / "heldout_2024_2025_metrics.csv",
        index=False,
    )
    anomaly_scores.to_csv(EXPERIMENT_DIR / "lstm_anomaly_scores.csv", index=False)

    selected_config = next(record for record in corrected_configs if record["name"] == selected_name)
    best_config_payload = {
        "selected_model": selected_name,
        "selection_rule": selection_scores[selected_name]["selection_rule"],
        "selection_scores": selection_scores,
        "selected_architecture": selected_config,
        "all_configurations": corrected_configs,
        "seasonal_baseline_validation_mse_satellite_4_features": float(
            summary.loc[
                summary["name"].eq("seasonal_naive_satellite_only"),
                "validation_mse_satellite_4_features",
            ].iloc[0]
        ),
        "synthetic_evaluation_is_exploratory": True,
        "synthetic_period": 2023,
        "model_selection_period": 2023,
        "test_period_used_for_selection": False,
        "seed": SEED,
        "checkpoint": f"checkpoints/{selected_name}.pt",
    }
    (EXPERIMENT_DIR / "best_config.json").write_text(
        json.dumps(best_config_payload, indent=2),
        encoding="utf-8",
    )
    (EXPERIMENT_DIR / "experiment_report.md").write_text(
        make_report(
            summary=summary,
            feature_metrics=feature_metrics,
            per_lake_validation=per_lake,
            heldout_metrics=heldout_metrics,
            synthetic_summary=synthetic_summary,
            selected_name=selected_name,
            selection_scores=selection_scores,
            sanitization_stats={
                **{f"train_{key}": value for key, value in train_sanitization.items()},
                **{f"val_{key}": value for key, value in val_sanitization.items()},
            },
            seasonal_fallbacks=seasonal_fallbacks,
            score_metrics=score_metrics,
            common_scores=common_scores,
            old_reference_metrics=old_reference_metrics,
            lake_names_available=lake_names_available,
        ),
        encoding="utf-8",
    )
    generate_figures(common_scores)

    print("\nValidation summary:", flush=True)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.5f}"), flush=True)
    print(f"\nSelected corrected model: {selected_name}", flush=True)
    print(f"Scored lake-months: {len(anomaly_scores):,}", flush=True)
    print(f"Common seasonal comparison rows: {len(common_scores):,}", flush=True)
    print(f"Experiment artifacts: {EXPERIMENT_DIR}", flush=True)


if __name__ == "__main__":
    main()
