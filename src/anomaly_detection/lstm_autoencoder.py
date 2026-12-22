"""LSTM autoencoder and a one-batch shape/loss smoke test."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
WINDOWS_FILE = PROJECT_ROOT / "data" / "processed" / "windows.npz"


class LSTMAutoencoder(nn.Module):
    """Encode a 12-step, 9-feature sequence into 12 latent values and decode it."""

    def __init__(
        self,
        input_size: int = 9,
        hidden_size: int = 48,
        latent_size: int = 12,
        output_size: int = 7,
    ) -> None:
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_size, latent_size)
        self.decoder = nn.LSTM(
            input_size=latent_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.to_features = nn.Linear(hidden_size, output_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(inputs)
        latent = self.to_latent(hidden[-1])
        repeated_latent = latent.unsqueeze(1).expand(
            -1, inputs.size(1), -1
        )
        decoded, _ = self.decoder(repeated_latent)
        return self.to_features(decoded)


def masked_mse_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked squared error divided by the total mask weight."""

    if predictions.shape != targets.shape or targets.shape != mask.shape:
        raise ValueError(
            "Predictions, targets, and mask must have identical shapes."
        )

    mask_sum = mask.sum()
    if mask_sum.item() == 0:
        raise ValueError("Cannot calculate masked MSE with an empty mask.")

    return ((predictions - targets).square() * mask).sum() / mask_sum


def main() -> None:
    if not WINDOWS_FILE.exists():
        raise FileNotFoundError(f"Window data not found: {WINDOWS_FILE}")

    with np.load(WINDOWS_FILE, allow_pickle=False) as windows:
        required_arrays = {"X_train", "y_train", "mask_train"}
        missing_arrays = required_arrays - set(windows.files)
        if missing_arrays:
            raise ValueError(
                f"Window file is missing arrays: {sorted(missing_arrays)}"
            )
        inputs = torch.from_numpy(windows["X_train"][:256])
        targets = torch.from_numpy(windows["y_train"][:256])
        mask = torch.from_numpy(windows["mask_train"][:256])

    if inputs.shape != (256, 12, 9):
        raise ValueError(f"Unexpected test input shape: {tuple(inputs.shape)}")

    model = LSTMAutoencoder()
    model.eval()

    with torch.no_grad():
        predictions = model(inputs)
        loss = masked_mse_loss(predictions, targets, mask)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Input shape:      {tuple(inputs.shape)}")
    print(f"Target shape:     {tuple(targets.shape)}")
    print(f"Mask shape:       {tuple(mask.shape)}")
    print(f"Output shape:     {tuple(predictions.shape)}")
    print(f"Parameter count:  {parameter_count:,}")
    print(f"Masked MSE loss:  {loss.item():.6f}")


if __name__ == "__main__":
    main()
