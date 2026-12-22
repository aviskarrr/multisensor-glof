"""Train the LSTM autoencoder with masked reconstruction loss."""

from copy import deepcopy
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from lstm_autoencoder import LSTMAutoencoder, masked_mse_loss


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

WINDOWS_FILE = PROCESSED_DIR / "windows.npz"
CHECKPOINT_FILE = PROJECT_ROOT / "models" / "lstm_ae.pt"
TRAINING_LOG_FILE = PROJECT_ROOT / "outputs" / "tables" / "training_log.csv"
LOSS_PLOT_FILE = (
    PROJECT_ROOT / "outputs" / "figures" / "lstm_ae_training_loss.png"
)

SEED = 42
BATCH_SIZE = 256
LEARNING_RATE = 0.003
MAX_EPOCHS = 100
PATIENCE = 8


def total_masked_loss(
    model: torch.nn.Module,
    batches: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)

    total_squared_error = 0.0
    total_mask_count = 0.0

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
                optimizer.step()

            mask_count = float(masks.sum().item())
            total_squared_error += float(batch_loss.item()) * mask_count
            total_mask_count += mask_count

    if total_mask_count == 0:
        raise ValueError("Cannot calculate epoch loss with an empty mask.")

    return total_squared_error / total_mask_count


def main() -> None:
    for path in [CHECKPOINT_FILE, TRAINING_LOG_FILE, LOSS_PLOT_FILE]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    if not WINDOWS_FILE.exists():
        raise FileNotFoundError(f"Window data not found: {WINDOWS_FILE}")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    with np.load(WINDOWS_FILE, allow_pickle=False) as windows:
        required_arrays = {
            "X_train",
            "y_train",
            "mask_train",
            "X_val",
            "y_val",
            "mask_val",
        }
        missing_arrays = required_arrays - set(windows.files)
        if missing_arrays:
            raise ValueError(
                f"Window file is missing arrays: {sorted(missing_arrays)}"
            )

        X_train = torch.from_numpy(windows["X_train"])
        y_train = torch.from_numpy(windows["y_train"])
        mask_train = torch.from_numpy(windows["mask_train"])
        X_val = torch.from_numpy(windows["X_val"])
        y_val = torch.from_numpy(windows["y_val"])
        mask_val = torch.from_numpy(windows["mask_val"])

    if X_train.shape[1:] != (12, 9) or y_train.shape[1:] != (12, 7):
        raise ValueError("Training arrays have unexpected time or feature dimensions.")
    if X_val.shape[1:] != (12, 9) or y_val.shape[1:] != (12, 7):
        raise ValueError("Validation arrays have unexpected dimensions.")
    if mask_train.shape != y_train.shape or mask_val.shape != y_val.shape:
        raise ValueError("Each mask must match its target shape.")

    train_loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train, mask_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_loader_generator,
    )
    validation_loader = DataLoader(
        TensorDataset(X_val, y_val, mask_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    validation_targets = y_val.to(device)
    validation_masks = mask_val.to(device)
    with torch.no_grad():
        baseline_loss = masked_mse_loss(
            torch.zeros_like(validation_targets),
            validation_targets,
            validation_masks,
        ).item()
    print(f"Zero-prediction baseline validation loss: {baseline_loss:.6f}")

    history = []
    best_validation_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = total_masked_loss(
            model,
            train_loader,
            device,
            optimizer,
        )
        validation_loss = total_masked_loss(
            model,
            validation_loader,
            device,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": validation_loss,
        })
        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS}: "
            f"train_loss={train_loss:.6f}, "
            f"val_loss={validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
            torch.save(best_state, CHECKPOINT_FILE)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping after epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training finished without producing a best checkpoint.")

    TRAINING_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOSS_PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    training_log = pd.DataFrame(history)
    training_log.to_csv(TRAINING_LOG_FILE, index=False)

    plt.figure(figsize=(10, 6))
    plt.plot(training_log["epoch"], training_log["train_loss"], label="Train")
    plt.plot(training_log["epoch"], training_log["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Masked MSE")
    plt.title("LSTM Autoencoder Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_FILE, dpi=200)
    plt.close()

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_validation_loss:.6f}")
    print(f"Baseline validation loss: {baseline_loss:.6f}")
    print(f"Epochs completed: {len(history)}")
    print(f"Saved checkpoint: {CHECKPOINT_FILE}")
    print(f"Saved training log: {TRAINING_LOG_FILE}")
    print(f"Saved loss plot: {LOSS_PLOT_FILE}")


if __name__ == "__main__":
    main()
