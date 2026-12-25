"""Autoregressive atmospheric forecast rollouts."""

from __future__ import annotations

import torch
from torch import nn

from .normalization import AtmosphericNormalization


@torch.no_grad()
def autoregressive_forecast(
    model: nn.Module,
    initial_state: torch.Tensor,
    normalization: AtmosphericNormalization,
    pressure_hpa: torch.Tensor,
    latitude_deg: torch.Tensor,
    longitude_deg: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Generate an autoregressive forecast in physical atmospheric units.

    Args:
        model:
            A six-hour forecasting model accepting normalized fields.
        initial_state:
            Initial physical atmospheric state [B, C, Z, H, W].
        normalization:
            Fitted training-set normalization.
        pressure_hpa:
            Pressure-level coordinates.
        latitude_deg:
            Latitude coordinates.
        longitude_deg:
            Longitude coordinates.
        steps:
            Number of autoregressive forecast steps.

    Returns:
        Physical forecasts with shape [B, steps, C, Z, H, W].

    Each prediction is converted back to physical units before being
    used as input to the next forecast step.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    if not isinstance(normalization, AtmosphericNormalization):
        raise TypeError(
            "normalization must be an AtmosphericNormalization instance"
        )

    if (
        not isinstance(steps, int)
        or isinstance(steps, bool)
        or steps <= 0
    ):
        raise ValueError("steps must be a positive integer")

    if not isinstance(initial_state, torch.Tensor):
        raise TypeError("initial_state must be a torch.Tensor")

    if initial_state.ndim != 5:
        raise ValueError(
            "initial_state must have shape [B, C, Z, H, W]"
        )

    if any(size == 0 for size in initial_state.shape):
        raise ValueError("initial_state dimensions must be non-zero")

    if not initial_state.is_floating_point():
        raise TypeError("initial_state must be floating-point")

    if not torch.isfinite(initial_state).all().item():
        raise ValueError("initial_state contains non-finite values")

    if not normalization.fitted.item():
        raise RuntimeError("Normalization statistics are not fitted")

    if (
        initial_state.shape[1] != normalization.num_channels
        or initial_state.shape[2] != normalization.num_levels
    ):
        raise ValueError(
            "initial_state channels or pressure levels do not match "
            "the normalization statistics"
        )

    if not hasattr(model, "in_channels") or not hasattr(
        model, "out_channels"
    ):
        raise TypeError(
            "model must expose in_channels and out_channels attributes"
        )

    if model.in_channels != model.out_channels:
        raise ValueError(
            "Autoregressive forecasting requires equal input and "
            "output channel counts"
        )

    if model.in_channels != normalization.num_channels:
        raise ValueError(
            "Model input channels do not match normalization channels"
        )

    if (
        hasattr(model, "forecast_horizon_hours")
        and (
            not isinstance(model.forecast_horizon_hours, int)
            or isinstance(model.forecast_horizon_hours, bool)
            or model.forecast_horizon_hours <= 0
        )
    ):
        raise ValueError("model forecast horizon is invalid")

    # Preserve individual module modes, including intentionally frozen
    # or evaluation-only submodules.
    module_modes = [
        (module, module.training)
        for module in model.modules()
    ]

    model.eval()

    forecasts = []
    current_state = initial_state

    try:
        for _ in range(steps):
            normalized_input = normalization(current_state)

            normalized_prediction = model(
                normalized_input,
                pressure_hpa=pressure_hpa,
                latitude_deg=latitude_deg,
                longitude_deg=longitude_deg,
            )

            if not isinstance(normalized_prediction, torch.Tensor):
                raise TypeError("model must return a torch.Tensor")

            expected_shape = (
                initial_state.shape[0],
                model.out_channels,
                *initial_state.shape[-3:],
            )

            if tuple(normalized_prediction.shape) != expected_shape:
                raise ValueError(
                    "Model returned an incompatible forecast shape: "
                    f"expected {expected_shape}, "
                    f"received {tuple(normalized_prediction.shape)}"
                )

            if not normalized_prediction.is_floating_point():
                raise TypeError("Model output must be floating-point")

            if not torch.isfinite(normalized_prediction).all().item():
                raise ValueError("Model output contains non-finite values")

            current_state = normalization.inverse(
                normalized_prediction
            )

            forecasts.append(current_state)

        return torch.stack(forecasts, dim=1)

    finally:
        for module, was_training in module_modes:
            module.training = was_training
