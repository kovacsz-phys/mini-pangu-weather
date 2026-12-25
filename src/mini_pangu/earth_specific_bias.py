"""Earth-specific relative positional bias for 3D atmospheric tokens."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class EarthSpecificRelativePositionBias(nn.Module):
    """Learn attention biases from pressure-level and spherical geometry.

    The input coordinates describe the centres of atmospheric tokens.

    Args:
        num_heads: Number of attention heads.
        hidden_dim: Hidden dimension of the bias-generating MLP.

    Inputs:
        pressure_hpa: 1D tensor of pressure levels in hPa.
        latitude_deg: 1D tensor of token-centre latitudes in degrees.
        longitude_deg: 1D tensor of token-centre longitudes in degrees.

    Returns:
        Tensor with shape [num_heads, N, N], where
        N = len(pressure_hpa) * len(latitude_deg) * len(longitude_deg).
    """

    def __init__(
        self,
        num_heads: int = 4,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()

        if num_heads <= 0:
            raise ValueError("num_heads must be positive")

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        self.num_heads = num_heads

        self.bias_mlp = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_heads),
        )

        # Start with zero positional bias. The model learns the
        # appropriate geometric corrections during training.
        nn.init.zeros_(self.bias_mlp[-1].weight)
        nn.init.zeros_(self.bias_mlp[-1].bias)

    @staticmethod
    def _validate_coordinates(
        pressure_hpa: torch.Tensor,
        latitude_deg: torch.Tensor,
        longitude_deg: torch.Tensor,
    ) -> None:

        for name, value in (
            ("pressure_hpa", pressure_hpa),
            ("latitude_deg", latitude_deg),
            ("longitude_deg", longitude_deg),
        ):
            if value.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional tensor")

            if value.numel() == 0:
                raise ValueError(f"{name} cannot be empty")

            if not value.is_floating_point():
                raise TypeError(f"{name} must have a floating-point dtype")

            if not torch.isfinite(value).all().item():
                raise ValueError(f"{name} must contain finite values")

        if torch.any(pressure_hpa <= 0).item():
            raise ValueError("Pressure levels must be positive")

        if torch.any(latitude_deg < -90).item() or \
                torch.any(latitude_deg > 90).item():
            raise ValueError("Latitudes must lie between -90 and 90 degrees")

    def forward_windowed(
        self,
        pressure_windows: torch.Tensor,
        latitude_windows: torch.Tensor,
        longitude_windows: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate Earth-specific bias independently for each window.

        Each coordinate tensor has shape [number_of_windows, tokens].

        Returns:
            [number_of_windows, num_heads, tokens, tokens]
        """

        coordinates = (
            ("pressure_windows", pressure_windows),
            ("latitude_windows", latitude_windows),
            ("longitude_windows", longitude_windows),
        )

        for name, value in coordinates:
            if value.ndim != 2:
                raise ValueError(
                    f"{name} must have shape [windows, tokens]"
                )
            if value.shape[0] == 0 or value.shape[1] == 0:
                raise ValueError(f"{name} cannot have empty dimensions")
            if not value.is_floating_point():
                raise TypeError(f"{name} must be floating-point")
            if not torch.isfinite(value).all().item():
                raise ValueError(f"{name} must contain finite values")

        if not (
            pressure_windows.shape
            == latitude_windows.shape
            == longitude_windows.shape
        ):
            raise ValueError("All coordinate windows must have identical shapes")

        if not (
            pressure_windows.device
            == latitude_windows.device
            == longitude_windows.device
        ):
            raise ValueError("Coordinate windows must use the same device")

        if not (
            pressure_windows.dtype
            == latitude_windows.dtype
            == longitude_windows.dtype
        ):
            raise ValueError("Coordinate windows must use the same dtype")

        if torch.any(pressure_windows <= 0).item():
            raise ValueError("Pressure levels must be positive")

        if (
            torch.any(latitude_windows < -90).item()
            or torch.any(latitude_windows > 90).item()
        ):
            raise ValueError("Latitudes must lie between -90 and 90 degrees")

        pressure = pressure_windows
        latitude = latitude_windows
        longitude = longitude_windows

        log_pressure = torch.log(pressure)

        delta_log_pressure = (
            log_pressure[:, :, None] - log_pressure[:, None, :]
        )

        delta_latitude = (
            latitude[:, :, None] - latitude[:, None, :]
        )

        delta_longitude = (
            longitude[:, :, None] - longitude[:, None, :]
        )

        delta_longitude = torch.remainder(
            delta_longitude + 180.0,
            360.0,
        ) - 180.0

        latitude_rad = torch.deg2rad(latitude)
        delta_latitude_rad = torch.deg2rad(delta_latitude)
        delta_longitude_rad = torch.deg2rad(delta_longitude)

        mean_latitude_rad = (
            latitude_rad[:, :, None] + latitude_rad[:, None, :]
        ) / 2.0

        east_west = (
            delta_longitude_rad * torch.cos(mean_latitude_rad)
        )

        haversine = (
            torch.sin(delta_latitude_rad / 2.0).square()
            + torch.cos(latitude_rad[:, :, None])
            * torch.cos(latitude_rad[:, None, :])
            * torch.sin(delta_longitude_rad / 2.0).square()
        )

        # A small lower bound avoids singular derivatives at zero
        # separation when calculating the central angle.
        epsilon = 1e-12
        haversine = haversine.clamp(
            min=epsilon,
            max=1.0 - epsilon,
        )

        central_angle = 2.0 * torch.atan2(
            torch.sqrt(haversine),
            torch.sqrt(1.0 - haversine),
        )

        features = torch.stack(
            (
                delta_log_pressure / math.log(1000.0),
                delta_latitude_rad / math.pi,
                east_west / math.pi,
                central_angle / math.pi,
            ),
            dim=-1,
        )

        # [windows, tokens, tokens, heads]
        bias = self.bias_mlp(features)

        # [windows, heads, tokens, tokens]
        return bias.permute(0, 3, 1, 2).contiguous()

    def forward(
        self,
        pressure_hpa: torch.Tensor,
        latitude_deg: torch.Tensor,
        longitude_deg: torch.Tensor,
    ) -> torch.Tensor:

        self._validate_coordinates(
            pressure_hpa,
            latitude_deg,
            longitude_deg,
        )

        if not (
            pressure_hpa.device
            == latitude_deg.device
            == longitude_deg.device
        ):
            raise ValueError("All coordinate tensors must use the same device")

        if not (
            pressure_hpa.dtype
            == latitude_deg.dtype
            == longitude_deg.dtype
        ):
            raise ValueError("All coordinate tensors must use the same dtype")

        # Generate the complete 3D atmospheric token grid.
        pressure, latitude, longitude = torch.meshgrid(
            pressure_hpa,
            latitude_deg,
            longitude_deg,
            indexing="ij",
        )

        # Flatten in vertical, latitude, longitude order.
        pressure = pressure.reshape(-1)
        latitude = latitude.reshape(-1)
        longitude = longitude.reshape(-1)

        # Pairwise coordinate differences.
        log_pressure = torch.log(pressure)

        delta_log_pressure = (
            log_pressure[:, None] - log_pressure[None, :]
        )

        delta_latitude = (
            latitude[:, None] - latitude[None, :]
        )

        delta_longitude = (
            longitude[:, None] - longitude[None, :]
        )

        # Shortest signed longitudinal separation.
        # This makes the longitude coordinate periodic.
        delta_longitude = torch.remainder(
            delta_longitude + 180.0,
            360.0,
        ) - 180.0

        latitude_rad = torch.deg2rad(latitude)
        delta_latitude_rad = torch.deg2rad(delta_latitude)
        delta_longitude_rad = torch.deg2rad(delta_longitude)

        mean_latitude_rad = (
            latitude_rad[:, None] + latitude_rad[None, :]
        ) / 2.0

        # East-west distance contracts towards the poles.
        east_west = (
            delta_longitude_rad * torch.cos(mean_latitude_rad)
        )

        # Haversine formula for great-circle angular separation.
        haversine = (
            torch.sin(delta_latitude_rad / 2.0).square()
            + torch.cos(latitude_rad[:, None])
            * torch.cos(latitude_rad[None, :])
            * torch.sin(delta_longitude_rad / 2.0).square()
        )

        haversine = haversine.clamp(0.0, 1.0)

        central_angle = 2.0 * torch.asin(
            torch.sqrt(haversine)
        )

        # Four dimensionless geometric features.
        features = torch.stack(
            (
                delta_log_pressure / math.log(1000.0),
                delta_latitude_rad / math.pi,
                east_west / math.pi,
                central_angle / math.pi,
            ),
            dim=-1,
        )

        # [N, N, num_heads] -> [num_heads, N, N]
        bias = self.bias_mlp(features)

        return bias.permute(2, 0, 1).contiguous()
