"""Train and evaluate a seasonal-residual LSTM forecaster."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_READY_FILE = PROCESSED_DIR / "model_ready.csv"
MODEL_TABLE_FILE = PROCESSED_DIR / "model_table.csv"
CHECKPOINT_FILE = PROJECT_ROOT / "models" / "lstm_forecaster.pt"
HISTORY_FILE = PROJECT_ROOT / "outputs" / "tables" / "lstm_forecaster_history.csv"
PREDICTIONS_FILE = (
    PROJECT_ROOT / "outputs" / "predictions" / "lstm_forecast_validation.csv"
)

FEATURES = (
    "S2_NDWI_mean",
    "S2_water_area_km2",
    "VV_mean",
    "VH_mean",
    "GPM_Precipitation_mm",
    "ERA5_temp_C",
    "LST_mean_C",
)
FLAG_COLUMNS = ("s1_observed", "s2_observed")
FEATURE_FLAGS = {
    "S2_NDWI_mean": "s2_observed",
    "S2_water_area_km2": "s2_observed",
    "VV_mean": "s1_observed",
    "VH_mean": "s1_observed",
}

WINDOW_LENGTH = 12
EXPECTED_LAKES = 494
EXPECTED_TRAIN_WINDOWS = EXPECTED_LAKES * 36
EXPECTED_VALIDATION_WINDOWS = EXPECTED_LAKES * 12
SEED = 42
BATCH_SIZE = 512
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 100
PATIENCE = 12
GRADIENT_CLIP_NORM = 1.0
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
MLP_SIZE = 32


@dataclass
class ForecastData:
    inputs: np.ndarray
    targets: np.ndarray
    masks: np.ndarray
    target_observed: np.ndarray
    reference_available: np.ndarray
    metadata: pd.DataFrame


class SeasonalResidualLSTM(nn.Module):
    """Forecast one month using a 12-month history and same-month seasonal reference."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=9,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
            batch_first=True,
        )
        self.residual_head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, MLP_SIZE),
            nn.ReLU(),
            nn.Linear(MLP_SIZE, len(FEATURES)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[1:] != (WINDOW_LENGTH, 9):
            raise ValueError(
                f"Expected inputs shaped (batch, 12, 9); got {tuple(inputs.shape)}."
            )
        _, (hidden, _) = self.encoder(inputs)
        residual = self.residual_head(hidden[-1])
        # The first input row is exactly 12 months before the forecast target.
        seasonal_reference = inputs[:, 0, : len(FEATURES)]
        return seasonal_reference + residual


def masked_mse_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if predictions.shape != targets.shape or targets.shape != mask.shape:
        raise ValueError("Predictions, targets, and masks must have matching shapes.")
    mask_count = mask.sum()
    if mask_count.item() <= 0:
        raise ValueError("Cannot calculate masked MSE without observed targets.")
    if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
        raise ValueError("Predictions and targets must be finite.")
    return ((predictions - targets).square() * mask).sum() / mask_count


def make_target_mask(
    target_flags: np.ndarray,
    seasonal_reference_flags: np.ndarray,
) -> np.ndarray:
    """Mask a feature unless both its target and the seasonal reference are observed."""
    target_observed, reference_available = make_feature_observation_masks(
        target_flags, seasonal_reference_flags
    )
    return target_observed * reference_available


def make_feature_observation_masks(
    target_flags: np.ndarray,
    seasonal_reference_flags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if target_flags.ndim != 2 or target_flags.shape[1] != 2:
        raise ValueError("Target flags must have columns [s1_observed, s2_observed].")
    if seasonal_reference_flags.shape != target_flags.shape:
        raise ValueError("Seasonal-reference flags must match target flag shape.")

    target_observed = np.ones((len(target_flags), len(FEATURES)), dtype=np.float32)
    reference_observed = np.ones_like(target_observed)
    target_observed[:, 0:2] = target_flags[:, 1:2]
    target_observed[:, 2:4] = target_flags[:, 0:1]
    reference_observed[:, 0:2] = seasonal_reference_flags[:, 1:2]
    reference_observed[:, 2:4] = seasonal_reference_flags[:, 0:1]
    return target_observed, reference_observed


def load_and_validate_rows() -> pd.DataFrame:
    for path in (MODEL_READY_FILE, MODEL_TABLE_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")

    ready = pd.read_csv(MODEL_READY_FILE, dtype={"GL_ID": "string"})
    source = pd.read_csv(MODEL_TABLE_FILE, dtype={"GL_ID": "string"})
    required = {"GL_ID", "date", "year", *FEATURES, *FLAG_COLUMNS}
    for name, frame in (("model_ready.csv", ready), ("model_table.csv", source)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        if frame[["GL_ID", "date", "year"]].isna().any().any():
            raise ValueError(f"{name} contains null lake/date/year keys.")
        frame["_period"] = pd.PeriodIndex(
            pd.to_datetime(frame["date"], format="%Y-%m", errors="raise"),
            freq="M",
        )
        parsed_year = frame["_period"].dt.year
        if not np.array_equal(parsed_year, pd.to_numeric(frame["year"]).to_numpy()):
            raise ValueError(f"{name} has dates inconsistent with its year column.")
        if frame.duplicated(["GL_ID", "date"]).any():
            raise ValueError(f"{name} contains duplicate GL_ID/date rows.")

    ready = ready.sort_values(["GL_ID", "_period"]).reset_index(drop=True)
    source = source.sort_values(["GL_ID", "_period"]).reset_index(drop=True)
    if not ready[["GL_ID", "date"]].equals(source[["GL_ID", "date"]]):
        raise ValueError("model_ready.csv and model_table.csv keys do not match.")
    if ready["GL_ID"].nunique() != EXPECTED_LAKES or len(ready) != EXPECTED_LAKES * 84:
        raise ValueError(
            f"Expected 494 lakes and 41,496 rows; found "
            f"{ready['GL_ID'].nunique()} lakes and {len(ready)} rows."
        )

    expected_periods = pd.period_range("2019-01", "2025-12", freq="M")
    for lake_id, lake_rows in ready.groupby("GL_ID", sort=False):
        if not lake_rows["_period"].reset_index(drop=True).equals(
            pd.Series(expected_periods)
        ):
            raise ValueError(
                f"{lake_id} must have exactly one row per month from 2019-01 "
                "through 2025-12."
            )

    if ready[list(FEATURES + FLAG_COLUMNS)].isna().any().any():
        raise ValueError("model_ready features and flags must not contain NaNs.")
    ready_values = ready[list(FEATURES)].to_numpy(dtype=np.float64)
    if not np.isfinite(ready_values).all():
        raise ValueError("model_ready contains infinite or non-finite feature values.")
    if not ready[list(FLAG_COLUMNS)].isin([0, 1]).all().all():
        raise ValueError("Observation flags must contain only 0 or 1.")

    for feature, flag in FEATURE_FLAGS.items():
        source_observed = source[feature].notna().to_numpy()
        flag_observed = ready[flag].eq(1).to_numpy()
        if not np.array_equal(source_observed, flag_observed):
            raise ValueError(f"{flag} does not match source availability for {feature}.")

    weather_features = FEATURES[4:]
    if source[list(weather_features)].isna().any().any():
        raise ValueError(
            "Precipitation, ERA5 temperature, and LST must be complete for this "
            "experiment's all-observed weather masks."
        )
    if not np.isfinite(
        source[list(weather_features)].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Source weather/LST features contain non-finite values.")

    ready["_period"] = ready["_period"].astype(str)
    return ready


def build_forecast_data(rows: pd.DataFrame) -> tuple[ForecastData, ForecastData]:
    train_inputs: list[np.ndarray] = []
    train_targets: list[np.ndarray] = []
    train_masks: list[np.ndarray] = []
    train_target_observed: list[np.ndarray] = []
    train_reference_available: list[np.ndarray] = []
    train_metadata: list[dict[str, str | int]] = []
    validation_inputs: list[np.ndarray] = []
    validation_targets: list[np.ndarray] = []
    validation_masks: list[np.ndarray] = []
    validation_target_observed: list[np.ndarray] = []
    validation_reference_available: list[np.ndarray] = []
    validation_metadata: list[dict[str, str | int]] = []

    for lake_id, lake_rows in rows.groupby("GL_ID", sort=False):
        lake_rows = lake_rows.reset_index(drop=True)
        features = lake_rows[list(FEATURES)].to_numpy(dtype=np.float32)
        flags = lake_rows[list(FLAG_COLUMNS)].to_numpy(dtype=np.float32)
        if not np.isfinite(features).all() or not np.isfinite(flags).all():
            raise ValueError(f"{lake_id} has non-finite input values.")
        input_features = features.copy()
        # model_ready interpolates short gaps bidirectionally over the full series.
        # Zero unobserved satellite inputs here so no future interpolation enters a window.
        for feature_index, flag in (
            (0, 1),
            (1, 1),
            (2, 0),
            (3, 0),
        ):
            input_features[flags[:, flag] == 0, feature_index] = 0.0
        inputs_for_lake = np.concatenate([input_features, flags], axis=1)

        for target_index in range(WINDOW_LENGTH, len(lake_rows)):
            target_year = int(lake_rows.loc[target_index, "year"])
            if target_year not in (2020, 2021, 2022, 2023):
                continue

            history_start = target_index - WINDOW_LENGTH
            history_end = target_index
            if history_end - history_start != WINDOW_LENGTH:
                raise AssertionError("Forecast input must contain exactly 12 months.")
            history = inputs_for_lake[history_start:history_end]
            target = features[target_index]
            target_observed, reference_available = make_feature_observation_masks(
                flags[target_index : target_index + 1],
                flags[history_start : history_start + 1],
            )
            target_observed = target_observed[0]
            reference_available = reference_available[0]
            mask = target_observed * reference_available
            metadata = {
                "GL_ID": str(lake_id),
                "date": str(lake_rows.loc[target_index, "_period"]),
                "target_year": target_year,
                "target_month": int(lake_rows.loc[target_index, "_period"][5:]),
            }
            if target_year <= 2022:
                train_inputs.append(history)
                train_targets.append(target)
                train_masks.append(mask)
                train_target_observed.append(target_observed)
                train_reference_available.append(reference_available)
                train_metadata.append(metadata)
            else:
                validation_inputs.append(history)
                validation_targets.append(target)
                validation_masks.append(mask)
                validation_target_observed.append(target_observed)
                validation_reference_available.append(reference_available)
                validation_metadata.append(metadata)

    train = ForecastData(
        np.stack(train_inputs),
        np.stack(train_targets),
        np.stack(train_masks),
        np.stack(train_target_observed),
        np.stack(train_reference_available),
        pd.DataFrame(train_metadata),
    )
    validation = ForecastData(
        np.stack(validation_inputs),
        np.stack(validation_targets),
        np.stack(validation_masks),
        np.stack(validation_target_observed),
        np.stack(validation_reference_available),
        pd.DataFrame(validation_metadata),
    )
    expected_shapes = (
        (train, (EXPECTED_TRAIN_WINDOWS, WINDOW_LENGTH, 9), (EXPECTED_TRAIN_WINDOWS, 7)),
        (
            validation,
            (EXPECTED_VALIDATION_WINDOWS, WINDOW_LENGTH, 9),
            (EXPECTED_VALIDATION_WINDOWS, 7),
        ),
    )
    for dataset, input_shape, target_shape in expected_shapes:
        if dataset.inputs.shape != input_shape or dataset.targets.shape != target_shape:
            raise ValueError(
                f"Unexpected data shapes: inputs={dataset.inputs.shape}, "
                f"targets={dataset.targets.shape}."
            )
        if dataset.masks.shape != target_shape:
            raise ValueError(f"Unexpected target mask shape: {dataset.masks.shape}.")
        if not all(
            np.isfinite(array).all()
            for array in (dataset.inputs, dataset.targets, dataset.masks)
        ):
            raise ValueError("Constructed data contains non-finite values.")
        if dataset.masks.sum() <= 0:
            raise ValueError("Constructed split has no observed target features.")
    if set(train.metadata["target_year"].unique()) != {2020, 2021, 2022}:
        raise ValueError("Training targets must be limited to 2020-2022.")
    if set(validation.metadata["target_year"].unique()) != {2023}:
        raise ValueError("Validation targets must be limited to 2023.")
    return train, validation


def aggregate_masked_loss(
    model: nn.Module,
    batches: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    squared_error_sum = 0.0
    observed_count = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets, masks in batches:
            inputs = inputs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)
            loss = masked_mse_loss(predictions, targets, masks)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRADIENT_CLIP_NORM
                )
                optimizer.step()
            count = float(masks.sum().item())
            squared_error_sum += float(loss.detach().item()) * count
            observed_count += count
    if observed_count <= 0:
        raise ValueError("Cannot aggregate loss without observed target elements.")
    return squared_error_sum / observed_count


def evaluate_predictions(
    model: nn.Module,
    validation: ForecastData,
    device: torch.device,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(validation.inputs)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    with torch.no_grad():
        for (inputs,) in validation_loader:
            batch_predictions = model(inputs.to(device))
            if not torch.isfinite(batch_predictions).all():
                raise ValueError("Validation predictions contain non-finite values.")
            predictions.append(batch_predictions.cpu().numpy())
    forecast_values = np.concatenate(predictions)
    targets = validation.targets
    masks = validation.masks
    denominator = float(masks.sum())
    forecast_loss = float((((forecast_values - targets) ** 2) * masks).sum() / denominator)
    seasonal_naive = validation.inputs[:, 0, : len(FEATURES)]
    seasonal_loss = float((((seasonal_naive - targets) ** 2) * masks).sum() / denominator)
    per_feature_counts = masks.sum(axis=0)
    per_feature_forecast = (
        ((forecast_values - targets) ** 2 * masks).sum(axis=0) / per_feature_counts
    )
    per_feature_naive = (
        ((seasonal_naive - targets) ** 2 * masks).sum(axis=0) / per_feature_counts
    )
    return (
        forecast_values,
        forecast_loss,
        seasonal_loss,
        per_feature_forecast,
        per_feature_naive,
    )


def write_prediction_table(
    validation: ForecastData,
    predictions: np.ndarray,
    best_epoch: int,
) -> pd.DataFrame:
    frame = validation.metadata.copy()
    masks = validation.masks
    targets = validation.targets
    seasonal_naive = validation.inputs[:, 0, : len(FEATURES)]
    frame["n_observed_features"] = masks.sum(axis=1).astype(int)
    frame["forecast_masked_mse"] = np.divide(
        ((predictions - targets) ** 2 * masks).sum(axis=1),
        masks.sum(axis=1),
        out=np.full(len(targets), np.nan),
        where=masks.sum(axis=1) > 0,
    )
    frame["seasonal_naive_masked_mse"] = np.divide(
        ((seasonal_naive - targets) ** 2 * masks).sum(axis=1),
        masks.sum(axis=1),
        out=np.full(len(targets), np.nan),
        where=masks.sum(axis=1) > 0,
    )
    frame["best_epoch"] = best_epoch
    frame["model"] = "Seasonal Residual LSTM Forecaster"

    for index, feature in enumerate(FEATURES):
        target_available = validation.target_observed[:, index] > 0
        reference_available = validation.reference_available[:, index] > 0
        valid = masks[:, index] > 0
        actual = np.where(target_available, targets[:, index], np.nan)
        forecast = np.where(valid, predictions[:, index], np.nan)
        error = np.where(valid, predictions[:, index] - targets[:, index], np.nan)
        naive = np.where(reference_available, seasonal_naive[:, index], np.nan)
        frame[f"actual_{feature}"] = actual
        frame[f"seasonal_reference_{feature}"] = naive
        frame[f"forecast_{feature}"] = forecast
        frame[f"forecast_error_{feature}"] = error
        frame[f"squared_error_{feature}"] = np.square(error)
        frame[f"feature_mask_{feature}"] = valid.astype(int)
        frame[f"seasonal_reference_available_{feature}"] = reference_available.astype(int)
    return frame


def run_smoke_test(train: ForecastData, validation: ForecastData) -> None:
    for dataset in (train, validation):
        s1_missing = dataset.inputs[:, :, 7] == 0
        s2_missing = dataset.inputs[:, :, 8] == 0
        if np.any(dataset.inputs[:, :, 2][s1_missing] != 0) or np.any(
            dataset.inputs[:, :, 3][s1_missing] != 0
        ):
            raise AssertionError("Unobserved Sentinel-1 input values were not zeroed.")
        if np.any(dataset.inputs[:, :, 0][s2_missing] != 0) or np.any(
            dataset.inputs[:, :, 1][s2_missing] != 0
        ):
            raise AssertionError("Unobserved Sentinel-2 input values were not zeroed.")

    model = SeasonalResidualLSTM()
    batch = torch.from_numpy(validation.inputs[:8])
    predictions = model(batch)
    mask = torch.from_numpy(validation.masks[:8])
    targets = torch.from_numpy(validation.targets[:8])
    loss = masked_mse_loss(predictions, targets, mask)
    loss.backward()
    if predictions.shape != (8, len(FEATURES)):
        raise AssertionError(f"Unexpected smoke-test output shape: {predictions.shape}.")
    if not torch.isfinite(predictions).all() or not torch.isfinite(loss):
        raise AssertionError("Smoke test produced non-finite predictions or loss.")

    example_flags = np.array([[0.0, 1.0]], dtype=np.float32)
    example_mask = make_target_mask(example_flags, example_flags)
    if not np.array_equal(example_mask, [[1, 1, 0, 0, 1, 1, 1]]):
        raise AssertionError(f"Observation flags map incorrectly: {example_mask}.")
    print(
        "Smoke test passed: "
        f"train={train.inputs.shape}/{train.targets.shape}/{train.masks.shape}, "
        f"validation={validation.inputs.shape}/{validation.targets.shape}/"
        f"{validation.masks.shape}, output={tuple(predictions.shape)}, "
        f"finite masked MSE={loss.item():.6f}."
    )


def configuration() -> dict[str, str | int | float]:
    return {
        "model": "Seasonal Residual LSTM Forecaster",
        "input_features": 9,
        "target_features": 7,
        "window_length_months": WINDOW_LENGTH,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "mlp_size": MLP_SIZE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "seed": SEED,
        "training_target_period": "2020-01 through 2022-12",
        "validation_target_period": "2023-01 through 2023-12",
        "reference_missing_policy": "exclude feature from masked loss and score",
        "unobserved_satellite_input_policy": "standardized zero with flag channel retained",
    }


def train_and_save(train: ForecastData, validation: ForecastData) -> None:
    for path in (CHECKPOINT_FILE, HISTORY_FILE, PREDICTIONS_FILE):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train.inputs),
            torch.from_numpy(train.targets),
            torch.from_numpy(train.masks),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_loader_generator,
    )
    validation_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(validation.inputs),
            torch.from_numpy(validation.targets),
            torch.from_numpy(validation.masks),
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = SeasonalResidualLSTM().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    best_validation_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = aggregate_masked_loss(model, train_loader, device, optimizer)
        validation_loss = aggregate_masked_loss(model, validation_loader, device)
        history.append({
            "epoch": epoch,
            "training_loss": train_loss,
            "validation_loss": validation_loss,
        })
        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS}: "
            f"train={train_loss:.6f}, validation={validation_loss:.6f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping after epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a best validation checkpoint.")

    seasonal_naive = validation.inputs[:, 0, : len(FEATURES)]
    seasonal_naive_loss = float(
        (((seasonal_naive - validation.targets) ** 2) * validation.masks).sum()
        / validation.masks.sum()
    )
    checkpoint_payload = {
        "state_dict": best_state,
        "configuration": configuration(),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "seasonal_naive_validation_loss": seasonal_naive_loss,
        "features": list(FEATURES),
        "flag_columns": list(FLAG_COLUMNS),
    }
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload, CHECKPOINT_FILE)

    saved = torch.load(CHECKPOINT_FILE, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    (
        validation_predictions,
        reloaded_validation_loss,
        reloaded_naive_loss,
        per_feature_forecast,
        per_feature_naive,
    ) = evaluate_predictions(model, validation, device)
    if not np.isclose(reloaded_validation_loss, best_validation_loss, rtol=1e-5, atol=1e-7):
        raise RuntimeError("Reloaded checkpoint validation loss differs from best loss.")

    config = configuration()
    history_frame = pd.DataFrame(history)
    for name, value in config.items():
        history_frame[f"config_{name}"] = value
    history_frame["best_epoch"] = best_epoch
    history_frame["best_validation_loss"] = best_validation_loss
    history_frame["seasonal_naive_validation_loss"] = reloaded_naive_loss
    for index, feature in enumerate(FEATURES):
        history_frame[f"validation_mse_{feature}"] = per_feature_forecast[index]
        history_frame[f"seasonal_naive_mse_{feature}"] = per_feature_naive[index]
    history_frame.to_csv(HISTORY_FILE, index=False)

    prediction_frame = write_prediction_table(
        validation, validation_predictions, best_epoch
    )
    prediction_frame.to_csv(PREDICTIONS_FILE, index=False)

    print(f"Device: {device}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation forecasting MSE: {reloaded_validation_loss:.6f}")
    print(f"Seasonal-naive validation forecasting MSE: {reloaded_naive_loss:.6f}")
    print(
        "Relative to seasonal naive: "
        f"{(reloaded_validation_loss / reloaded_naive_loss - 1) * 100:+.2f}% MSE"
    )
    print("Per-feature MSE (LSTM / seasonal naive):")
    for feature, forecast_mse, naive_mse in zip(
        FEATURES, per_feature_forecast, per_feature_naive
    ):
        print(f"  {feature}: {forecast_mse:.6f} / {naive_mse:.6f}")
    print(f"Saved checkpoint: {CHECKPOINT_FILE}")
    print(f"Saved history: {HISTORY_FILE}")
    print(f"Saved validation predictions: {PREDICTIONS_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Validate real data construction, masks, model shapes, and loss only.",
    )
    args = parser.parse_args()

    rows = load_and_validate_rows()
    train, validation = build_forecast_data(rows)
    print(
        "Observed target elements: "
        f"train={int(train.masks.sum()):,}, "
        f"validation={int(validation.masks.sum()):,}; "
        f"unavailable-reference satellite targets are masked."
    )
    if args.smoke_test:
        run_smoke_test(train, validation)
        return
    train_and_save(train, validation)


if __name__ == "__main__":
    main()
