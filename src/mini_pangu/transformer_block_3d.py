"""Earth-specific 3D window Transformer block."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .attention_3d import WindowAttention3D
from .earth_specific_bias import EarthSpecificRelativePositionBias
from .window_3d import (
    window_partition_3d,
    window_reverse_3d,
    window_validity_to_attention_mask,
)
from .shifted_window_3d import (
    shifted_window_partition_3d,
    shifted_window_reverse_3d,
)


class TransformerBlock3D(nn.Module):
    """Pre-normalized 3D window Transformer block.

    Input:
        x: [B, D, H, W, C]

    Coordinates:
        pressure_hpa: [D]
        latitude_deg: [H]
        longitude_deg: [W]

    The block supports both regular and shifted 3D windows.
    Longitude remains periodic through the partitioning operations.
    """

    def __init__(
        self,
        embedding_dim: int = 48,
        num_heads: int = 4,
        window_size: tuple[int, int, int] = (2, 4, 4),
        shift_size: tuple[int, int, int] = (0, 0, 0),
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        use_relative_position_bias: bool = True,
    ) -> None:
        super().__init__()

        if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")

        if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")
        if embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")

        if not isinstance(window_size, (tuple, list)) or len(window_size) != 3 or any(
            not isinstance(v, int) or isinstance(v, bool) or v <= 0
            for v in window_size
        ):
            raise ValueError(
                "window_size must contain three positive integers"
            )

        if not isinstance(shift_size, (tuple, list)) or len(shift_size) != 3:
            raise ValueError("shift_size must contain three values")

        if any(
            not isinstance(v, int) or isinstance(v, bool) or v < 0
            for v in shift_size
        ):
            raise ValueError(
                "shift_size must contain three non-negative integers"
            )

        if any(s >= w for s, w in zip(shift_size, window_size)):
            raise ValueError("Every shift must be smaller than its window")

        if not math.isfinite(mlp_ratio) or mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive and finite")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        if not 0.0 <= attention_dropout < 1.0:
            raise ValueError("attention_dropout must be in [0, 1)")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.window_size = tuple(window_size)
        self.shift_size = tuple(shift_size)
        self.use_relative_position_bias = use_relative_position_bias

        self.norm1 = nn.LayerNorm(embedding_dim)

        self.attention = WindowAttention3D(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            attention_dropout=attention_dropout,
            projection_dropout=dropout,
        )

        self.position_bias = (
            EarthSpecificRelativePositionBias(num_heads=num_heads)
            if use_relative_position_bias
            else None
        )

        self.residual_dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embedding_dim)

        hidden_dim = int(embedding_dim * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def _coordinate_windows(
        self,
        x: torch.Tensor,
        pressure_hpa: torch.Tensor,
        latitude_deg: torch.Tensor,
        longitude_deg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        batch_size, depth, height, width, _ = x.shape

        expected = (
            ("pressure_hpa", pressure_hpa, depth),
            ("latitude_deg", latitude_deg, height),
            ("longitude_deg", longitude_deg, width),
        )

        for name, coordinate, length in expected:
            if coordinate.ndim != 1 or coordinate.numel() != length:
                raise ValueError(
                    f"{name} must be one-dimensional with length {length}"
                )
            if not coordinate.is_floating_point():
                raise TypeError(f"{name} must be floating-point")
            if not torch.isfinite(coordinate).all().item():
                raise ValueError(f"{name} must contain finite values")

        if not (
            pressure_hpa.device
            == latitude_deg.device
            == longitude_deg.device
            == x.device
        ):
            raise ValueError("Coordinates and input must share a device")

        if not (
            pressure_hpa.dtype
            == latitude_deg.dtype
            == longitude_deg.dtype
        ):
            raise ValueError("Coordinate tensors must share a dtype")

        p, lat, lon = torch.meshgrid(
            pressure_hpa,
            latitude_deg,
            longitude_deg,
            indexing="ij",
        )

        coordinates = torch.stack((p, lat, lon), dim=-1)
        coordinates = coordinates.unsqueeze(0).expand(
            batch_size, -1, -1, -1, -1
        ).contiguous()

        if any(self.shift_size):
            coordinate_windows, _, _, _ = shifted_window_partition_3d(
                coordinates,
                window_size=self.window_size,
                shift_size=self.shift_size,
                mask_dtype=x.dtype,
            )
        else:
            coordinate_windows, _, _ = window_partition_3d(
                coordinates,
                window_size=self.window_size,
            )

        return (
            coordinate_windows[:, :, 0],
            coordinate_windows[:, :, 1],
            coordinate_windows[:, :, 2],
        )

    def forward(
        self,
        x: torch.Tensor,
        pressure_hpa: torch.Tensor | None = None,
        latitude_deg: torch.Tensor | None = None,
        longitude_deg: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if x.ndim != 5:
            raise ValueError("Expected input [B, D, H, W, C]")

        if any(size == 0 for size in x.shape):
            raise ValueError("Input dimensions must be non-zero")

        if x.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"received {x.shape[-1]}"
            )

        if not x.is_floating_point():
            raise TypeError("Input must be floating-point")

        if not torch.isfinite(x).all().item():
            raise ValueError("Input contains non-finite values")

        if self.use_relative_position_bias:
            if any(
                value is None
                for value in (
                    pressure_hpa,
                    latitude_deg,
                    longitude_deg,
                )
            ):
                raise ValueError(
                    "Pressure, latitude and longitude coordinates "
                    "are required when positional bias is enabled"
                )

            if x.dtype != self.position_bias.bias_mlp[0].weight.dtype:
                raise ValueError(
                    "Input and positional-bias module must use the same dtype"
                )

        shortcut = x
        normalized = self.norm1(x)

        if any(self.shift_size):
            windows, valid, attention_mask, info = (
                shifted_window_partition_3d(
                    normalized,
                    window_size=self.window_size,
                    shift_size=self.shift_size,
                    mask_dtype=x.dtype,
                )
            )
            reverse = shifted_window_reverse_3d
        else:
            windows, valid, info = window_partition_3d(
                normalized,
                window_size=self.window_size,
            )
            attention_mask = window_validity_to_attention_mask(
                valid,
                dtype=x.dtype,
            )
            reverse = window_reverse_3d

        relative_bias = None

        if self.use_relative_position_bias:
            p_windows, lat_windows, lon_windows = (
                self._coordinate_windows(
                    x,
                    pressure_hpa,
                    latitude_deg,
                    longitude_deg,
                )
            )

            relative_bias = self.position_bias.forward_windowed(
                p_windows,
                lat_windows,
                lon_windows,
            )

        attended = self.attention(
            windows,
            relative_position_bias=relative_bias,
            attention_mask=attention_mask,
        )

        attended_grid = reverse(attended, info)

        x = shortcut + self.residual_dropout(attended_grid)

        x = x + self.mlp(self.norm2(x))

        return x
