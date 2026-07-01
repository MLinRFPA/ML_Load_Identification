from __future__ import annotations

import numpy as np
import torch

from cnn_model import CNNModel2c


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_model(
    *,
    checkpoint_path: str | Path,
    input_shape: tuple[int, int, int, int],
    output_dim: int,
    device: torch.device,
) -> torch.nn.Module:
    n_channels, n_pav, n_freq, _ = input_shape
    model = CNNModel2c(n_pav, n_freq, n_channels, output_dim, device).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def prepare_input_tensor(features: np.ndarray, device: torch.device) -> torch.Tensor:
    if features.ndim != 4:
        raise ValueError(
            f"Expected feature tensor with 4 dimensions, got shape {features.shape}."
        )

    tensor = torch.from_numpy(features).permute(3, 0, 1, 2).contiguous()
    return tensor.to(device=device, dtype=torch.float32)


def run_batched_inference(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, inputs.shape[0], batch_size):
            stop = start + batch_size
            batch = inputs[start:stop]
            outputs = model(batch)
            predictions.append(outputs.detach().cpu().numpy())
    return np.concatenate(predictions, axis=0)


def compute_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    if predictions.shape != targets.shape:
        raise ValueError(
            f"Prediction shape {predictions.shape} does not match target shape {targets.shape}."
        )

    error = predictions - targets
    mse = float(np.mean(np.square(error)))
    rmse = float(np.sqrt(mse))
    return {"mse": mse, "rmse": rmse}
