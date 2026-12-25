"""Geographically weighted losses for atmospheric forecasting."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def _make_weights(
    values: Sequence[float] | torch.Tensor | None,
    name: str,
) -> torch.Tensor | None:
    if values is None:
        return None

    weights = torch.as_tensor(values, dtype=torch.float32)

    if weights.ndim != 1 or weights.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence.")

    if not torch.isfinite(weights).all():
        raise ValueError(f"{name} must contain only finite values.")

    if (weights < 0).any():
        raise ValueError(f"{name} must contain non-negative values.")

    if weights.sum() <= 0:
        raise ValueError(f"{name} must contain at least one positive value.")

    return weights / weights.mean()


class LatitudeWeightedMSELoss(nn.Module):
    """Area-weighted MSE for regular latitude-longitude atmospheric grids.

    Inputs have shape [batch, channels, levels, latitude, longitude].
    Latitude weights are proportional to cos(latitude). Optional channel
    and pressure-level weights are independently normalized to mean one.
    """

    def __init__(
        self,
        latitude_deg: Sequence[float] | torch.Tensor,
        channel_weights: Sequence[float] | torch.Tensor | None = None,
        level_weights: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()

        latitude = torch.as_tensor(latitude_deg, dtype=torch.float32)

        if latitude.ndim != 1 or latitude.numel() == 0:
            raise ValueError("latitude_deg must be a non-empty one-dimensional sequence.")

        if not torch.isfinite(latitude).all():
            raise ValueError("latitude_deg must contain only finite values.")

        if ((latitude < -90.0) | (latitude > 90.0)).any():
            raise ValueError("latitude_deg values must lie between -90 and 90 degrees.")

        latitude_weights = torch.cos(torch.deg2rad(latitude)).clamp_min(0.0)

        if latitude_weights.sum() <= 0:
            raise ValueError("latitude_deg must include at least one non-polar latitude.")

        latitude_weights = latitude_weights / latitude_weights.mean()

        self.register_buffer("latitude_weights", latitude_weights)
        self.register_buffer(
            "channel_weights",
            _make_weights(channel_weights, "channel_weights"),
        )
        self.register_buffer(
            "level_weights",
            _make_weights(level_weights, "level_weights"),
        )

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if prediction.ndim != 5 or target.ndim != 5:
            raise ValueError("prediction and target must have shape [B, C, Z, H, W].")

        if prediction.shape != target.shape:
            raise ValueError("prediction and target must have identical shapes.")

        if any(size == 0 for size in prediction.shape):
            raise ValueError("prediction and target dimensions must be non-zero.")

        if not prediction.is_floating_point() or not target.is_floating_point():
            raise TypeError("prediction and target must have floating-point dtypes.")

        if prediction.dtype != target.dtype:
            raise TypeError("prediction and target must have the same dtype.")

        if prediction.device != target.device:
            raise ValueError("prediction and target must be on the same device.")

        batch, channels, levels, height, _ = prediction.shape

        if height != self.latitude_weights.numel():
            raise ValueError(
                f"Input latitude dimension ({height}) does not match "
                f"latitude weights ({self.latitude_weights.numel()})."
            )

        if self.channel_weights is not None:
            if channels != self.channel_weights.numel():
                raise ValueError("Input channel dimension does not match channel_weights.")

        if self.level_weights is not None:
            if levels != self.level_weights.numel():
                raise ValueError("Input level dimension does not match level_weights.")

        latitude_weights = self.latitude_weights.to(
            device=prediction.device,
            dtype=prediction.dtype,
        )

        weights = latitude_weights.view(1, 1, 1, height, 1)

        if self.channel_weights is not None:
            channel_weights = self.channel_weights.to(
                device=prediction.device,
                dtype=prediction.dtype,
            )
            weights = weights * channel_weights.view(1, channels, 1, 1, 1)

        if self.level_weights is not None:
            level_weights = self.level_weights.to(
                device=prediction.device,
                dtype=prediction.dtype,
            )
            weights = weights * level_weights.view(1, 1, levels, 1, 1)

        return ((prediction - target).square() * weights).mean()
