"""Compare LSTM sizes and matched PCA baselines on 2023 validation data."""

from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch
from torch.utils.data import DataLoader, TensorDataset

from lstm_autoencoder import LSTMAutoencoder, masked_mse_loss


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WINDOWS_FILE = PROCESSED_DIR / "windows.npz"
MODEL_READY_FILE = PROCESSED_DIR / "model_ready.csv"
BASELINE_MODEL_FILE = PROJECT_ROOT / "models" / "lstm_ae.pt"
MODEL_DIR = PROJECT_ROOT / "models"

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
SEED = 42
BATCH_SIZE = 256
LEARNING_RATE = 0.003
MAX_EPOCHS = 100
PATIENCE = 8
LATENT_SIZES = (12, 16, 24)
HIDDEN_SIZES = (48, 64)


def build_mask(flags: np.ndarray) -> np.ndarray:
    mask = np.ones((12, len(FEATURES)), dtype=np.float32)
    mask[:, 0:2] = flags[:, 1:2]
    mask[:, 2:4] = flags[:, 0:1]
    return mask


def per_feature_masked_mse(
    predictions: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:
    counts = masks.sum(axis=(0, 1))
    if np.any(counts == 0):
        raise ValueError("A feature has no observed validation values.")
    squared_errors = (predictions - targets) ** 2
    return (squared_errors * masks).sum(axis=(0, 1)) / counts


def aggregate_masked_mse(
    model: torch.nn.Module,
    batches: DataLoader,
) -> float:
    model.eval()
    total_squared_error = 0.0
    total_mask_count = 0.0
    with torch.no_grad():
        for inputs, targets, masks in batches:
            predictions = model(inputs)
            total_squared_error += (
                (predictions - targets).square() * masks
            ).sum().item()
            total_mask_count += masks.sum().item()
    if total_mask_count == 0:
        raise ValueError("Cannot calculate masked MSE with an empty mask.")
    return total_squared_error / total_mask_count


def predict_in_batches(
    model: torch.nn.Module,
    inputs: np.ndarray,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(inputs), BATCH_SIZE):
            batch = torch.from_numpy(inputs[start : start + BATCH_SIZE])
            predictions.append(model(batch).numpy())
    return np.concatenate(predictions)


def print_period_rankings(model: LSTMAutoencoder) -> None:
    df = pd.read_csv(MODEL_READY_FILE, dtype={"GL_ID": "string"})
    required = {"GL_ID", "date", "year", *FEATURES, "s1_observed", "s2_observed"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"model_ready.csv is missing columns: {sorted(missing)}")

    df["_parsed_date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.sort_values(["GL_ID", "_parsed_date"]).reset_index(drop=True)
    lake_groups = [group for _, group in df.groupby("GL_ID", sort=False)]
    lake_ids = [str(group["GL_ID"].iloc[0]) for group in lake_groups]
    if len(df) != 41_496 or len(lake_groups) != 494:
        raise ValueError("Expected 41,496 rows across 494 lakes.")

    all_inputs = []
    all_targets = []
    all_masks = []
    all_lake_indices = []
    for lake_index, lake_rows in enumerate(lake_groups):
        for year in range(2019, 2026):
            year_rows = lake_rows.loc[lake_rows["year"].eq(year)]
            if len(year_rows) != 12:
                raise ValueError(f"{lake_ids[lake_index]} has an incomplete {year} window.")
            targets = year_rows[FEATURES].to_numpy(dtype=np.float32)
            flags = year_rows[["s1_observed", "s2_observed"]].to_numpy(
                dtype=np.float32
            )
            masks = build_mask(flags)
            all_inputs.append(np.concatenate([targets, flags], axis=1))
            all_targets.append(targets)
            all_masks.append(masks)
            all_lake_indices.append(lake_index)

    inputs = np.stack(all_inputs)
    targets = np.stack(all_targets)
    masks = np.stack(all_masks)
    lake_indices = np.asarray(all_lake_indices)
    predictions = predict_in_batches(model, inputs)
    weighted_errors = (predictions - targets) ** 2 * masks

    all_error_sums = np.zeros(len(lake_ids), dtype=np.float64)
    all_mask_counts = np.zeros(len(lake_ids), dtype=np.float64)
    satellite_error_sums = np.zeros(len(lake_ids), dtype=np.float64)
    satellite_mask_counts = np.zeros(len(lake_ids), dtype=np.float64)
    np.add.at(all_error_sums, lake_indices, weighted_errors.sum(axis=(1, 2)))
    np.add.at(all_mask_counts, lake_indices, masks.sum(axis=(1, 2)))
    np.add.at(
        satellite_error_sums,
        lake_indices,
        weighted_errors[:, :, :SATELLITE_FEATURE_COUNT].sum(axis=(1, 2)),
    )
    np.add.at(
        satellite_mask_counts,
        lake_indices,
        masks[:, :, :SATELLITE_FEATURE_COUNT].sum(axis=(1, 2)),
    )
    if np.any(all_mask_counts == 0) or np.any(satellite_mask_counts == 0):
        raise ValueError("A lake has no observed values in the ranking period.")

    all_scores = all_error_sums / all_mask_counts
    satellite_scores = satellite_error_sums / satellite_mask_counts
    all_order = np.argsort(all_scores)[::-1]
    satellite_order = np.argsort(satellite_scores)[::-1]
    top_all = all_order[:10]
    top_satellite = satellite_order[:10]

    print("\n2019–2025 descriptive rankings using the existing baseline checkpoint")
    print("Scores are aggregate masked MSE over seven non-overlapping annual windows.")
    print(
        pd.DataFrame(
            {
                "Rank": np.arange(1, 11),
                "GL_ID": [lake_ids[index] for index in top_all],
                "All-feature MSE": all_scores[top_all],
                "Observed values": all_mask_counts[top_all].astype(int),
            }
        ).to_string(index=False)
    )
    print(
        pd.DataFrame(
            {
                "Rank": np.arange(1, 11),
                "GL_ID": [lake_ids[index] for index in top_satellite],
                "Satellite-only MSE": satellite_scores[top_satellite],
                "Observed satellite values": satellite_mask_counts[
                    top_satellite
                ].astype(int),
            }
        ).to_string(index=False)
    )

    overlap = set(top_all).intersection(top_satellite)
    print(f"Top-10 overlap: {len(overlap)} lakes")
    if overlap:
        all_rank = {int(index): rank for rank, index in enumerate(all_order, start=1)}
        satellite_rank = {
            int(index): rank for rank, index in enumerate(satellite_order, start=1)
        }
        overlap_rows = sorted(overlap, key=lambda index: all_rank[int(index)])
        print(
            pd.DataFrame(
                {
                    "GL_ID": [lake_ids[index] for index in overlap_rows],
                    "All-feature rank": [all_rank[int(index)] for index in overlap_rows],
                    "Satellite rank": [
                        satellite_rank[int(index)] for index in overlap_rows
                    ],
                    "All-feature MSE": [all_scores[index] for index in overlap_rows],
                    "Satellite-only MSE": [
                        satellite_scores[index] for index in overlap_rows
                    ],
                }
            ).to_string(index=False)
        )


def run_experiment(windows: dict[str, np.ndarray]) -> pd.DataFrame:
    configs = [
        (latent_size, hidden_size)
        for hidden_size in HIDDEN_SIZES
        for latent_size in LATENT_SIZES
    ]
    checkpoint_paths = {
        config: MODEL_DIR
        / f"lstm_ae_latent{config[0]}_hidden{config[1]}.pt"
        for config in configs
    }
    existing = [path for path in checkpoint_paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite candidate models: {existing}")

    X_train = torch.from_numpy(windows["X_train"])
    y_train = torch.from_numpy(windows["y_train"])
    mask_train = torch.from_numpy(windows["mask_train"])
    X_val = windows["X_val"]
    y_val = windows["y_val"]
    mask_val = windows["mask_val"]
    validation_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val),
            torch.from_numpy(y_val),
            torch.from_numpy(mask_val),
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    results = []
    for latent_size, hidden_size in configs:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        train_generator = torch.Generator().manual_seed(SEED)
        train_loader = DataLoader(
            TensorDataset(X_train, y_train, mask_train),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=train_generator,
        )
        model = LSTMAutoencoder(
            input_size=9,
            hidden_size=hidden_size,
            latent_size=latent_size,
            output_size=7,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        best_validation_loss = float("inf")
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            for inputs, targets, masks in train_loader:
                optimizer.zero_grad(set_to_none=True)
                predictions = model(inputs)
                loss = masked_mse_loss(predictions, targets, masks)
                loss.backward()
                optimizer.step()

            validation_loss = aggregate_masked_mse(model, validation_loader)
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
                break

        if best_state is None:
            raise RuntimeError(
                f"No best checkpoint for latent={latent_size}, hidden={hidden_size}."
            )
        checkpoint_path = checkpoint_paths[(latent_size, hidden_size)]
        torch.save(best_state, checkpoint_path)
        model.load_state_dict(
            torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        )
        predictions = predict_in_batches(model, X_val)
        feature_scores = per_feature_masked_mse(predictions, y_val, mask_val)
        overall_score = (
            ((predictions - y_val) ** 2 * mask_val).sum() / mask_val.sum()
        )
        result = {
            "latent_size": latent_size,
            "hidden_size": hidden_size,
            "best_epoch": best_epoch,
            "overall_mse": overall_score,
            "checkpoint": checkpoint_path.name,
        }
        result.update(
            {
                f"{feature}_mse": score
                for feature, score in zip(FEATURES, feature_scores)
            }
        )
        results.append(result)
        print(
            f"Finished latent={latent_size}, hidden={hidden_size}; "
            f"best epoch={best_epoch}; 2023 masked MSE={overall_score:.6f}; "
            f"saved {checkpoint_path.name}"
        )

    return pd.DataFrame(results)


def compare_pca(
    windows: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[int, float]]:
    train_targets = windows["y_train"]
    val_targets = windows["y_val"]
    val_masks = windows["mask_val"]
    results = []
    overall_by_size = {}

    for component_count in LATENT_SIZES:
        pca = PCA(n_components=component_count, svd_solver="full")
        pca.fit(train_targets.reshape(len(train_targets), -1))
        predictions = pca.inverse_transform(
            pca.transform(val_targets.reshape(len(val_targets), -1))
        ).reshape(val_targets.shape)
        feature_scores = per_feature_masked_mse(
            predictions, val_targets, val_masks
        )
        overall_score = (
            ((predictions - val_targets) ** 2 * val_masks).sum()
            / val_masks.sum()
        )
        row = {
            "components": component_count,
            "overall_mse": overall_score,
            "explained_variance": pca.explained_variance_ratio_.sum(),
        }
        row.update(
            {
                f"{feature}_mse": score
                for feature, score in zip(FEATURES, feature_scores)
            }
        )
        results.append(row)
        overall_by_size[component_count] = overall_score

    return pd.DataFrame(results), overall_by_size


def main() -> None:
    for path in (WINDOWS_FILE, MODEL_READY_FILE, BASELINE_MODEL_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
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
    if windows["X_train"].shape != (18_278, 12, 9):
        raise ValueError(f"Unexpected X_train shape: {windows['X_train'].shape}")
    if windows["y_train"].shape != (18_278, 12, 7):
        raise ValueError(f"Unexpected y_train shape: {windows['y_train'].shape}")
    if windows["X_val"].shape != (494, 12, 9):
        raise ValueError(f"Unexpected X_val shape: {windows['X_val'].shape}")
    if windows["y_val"].shape != (494, 12, 7):
        raise ValueError(f"Unexpected y_val shape: {windows['y_val'].shape}")
    if windows["mask_train"].shape != windows["y_train"].shape:
        raise ValueError("Training masks do not match training targets.")
    if windows["mask_val"].shape != windows["y_val"].shape:
        raise ValueError("Validation masks do not match validation targets.")

    baseline_model = LSTMAutoencoder()
    baseline_model.load_state_dict(
        torch.load(BASELINE_MODEL_FILE, map_location="cpu", weights_only=True)
    )
    baseline_model.eval()
    print(
        "Existing top-10 tables used 2023 only. Corrected rankings below use "
        "mean masked MSE across 2019–2025; only 2023 is used for model selection."
    )
    print_period_rankings(baseline_model)

    experiment_results = run_experiment(windows)
    feature_columns = [f"{feature}_mse" for feature in FEATURES]
    print("\n2023 LSTM experiment: masked MSE overall and per feature")
    print(
        experiment_results[
            [
                "latent_size",
                "hidden_size",
                "best_epoch",
                "overall_mse",
                *feature_columns,
                "checkpoint",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )

    pca_results, pca_overall_by_size = compare_pca(windows)
    print("\n2023 PCA comparison: fit on 2019–2022 training windows only")
    print(
        pca_results.to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    matched = experiment_results[
        ["latent_size", "hidden_size", "overall_mse", "checkpoint"]
    ].copy()
    matched["matched_pca_components"] = matched["latent_size"]
    matched["matched_pca_mse"] = matched["latent_size"].map(
        pca_overall_by_size
    )
    matched["lstm_minus_pca_mse"] = (
        matched["overall_mse"] - matched["matched_pca_mse"]
    )
    print("\nLSTM vs PCA with matching latent/component size")
    print(
        matched.to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("\n2024–2025 were not used for training, early stopping, or model selection.")


if __name__ == "__main__":
    main()
