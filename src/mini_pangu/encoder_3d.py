"""Integrated miniature Pangu-Weather-inspired 3D encoder."""

from __future__ import annotations

import math

import torch
from torch import nn

from .patch_embedding import PatchEmbedding3D
from .transformer_stage_3d import TransformerStage3D


class MiniPanguEncoder3D(nn.Module):
    """Combine 3D patch embedding and an Earth-specific Transformer stage.

    Input:
        x: [batch, channels, pressure_levels, latitude, longitude]

    Output:
        [batch, output_levels, output_latitude, output_longitude,
         embedding_dim]

    Coordinates describe the centres of the input grid cells.
    """

    def __init__(
        self,
        in_channels: int = 4,
        embedding_dim: int = 48,
        patch_size: tuple[int, int, int] = (1, 4, 4),
        num_heads: int = 4,
        depth: int = 4,
        window_size: tuple[int, int, int] = (2, 4, 4),
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        use_relative_position_bias: bool = True,
        alternate_shift: bool = True,
    ) -> None:
        super().__init__()

        self.patch_embedding = PatchEmbedding3D(
            in_channels=in_channels,
            embedding_dim=embedding_dim,
            patch_size=patch_size,
        )

        self.patch_size = self.patch_embedding.patch_size
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim

        self.stage = TransformerStage3D(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            depth=depth,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout,
            use_relative_position_bias=use_relative_position_bias,
            alternate_shift=alternate_shift,
        )

        self.norm = nn.LayerNorm(embedding_dim)

    @staticmethod
    def _validate_input_coordinates(
        x: torch.Tensor,
        pressure_hpa: torch.Tensor,
        latitude_deg: torch.Tensor,
        longitude_deg: torch.Tensor,
    ) -> None:
        expected_lengths = (
            ("pressure_hpa", pressure_hpa, x.shape[2]),
            ("latitude_deg", latitude_deg, x.shape[3]),
            ("longitude_deg", longitude_deg, x.shape[4]),
        )

        for name, coordinates, expected_length in expected_lengths:
            if coordinates.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")

            if coordinates.numel() != expected_length:
                raise ValueError(
                    f"{name} must contain {expected_length} coordinates; "
                    f"received {coordinates.numel()}"
                )

            if not coordinates.is_floating_point():
                raise TypeError(f"{name} must be floating-point")

            if not torch.isfinite(coordinates).all().item():
                raise ValueError(f"{name} must contain finite values")

            if coordinates.device != x.device:
                raise ValueError(
                    f"{name} and input tensor must use the same device"
                )

            if coordinates.dtype != x.dtype:
                raise ValueError(
                    f"{name} and input tensor must use the same dtype"
                )

        if torch.any(pressure_hpa <= 0).item():
            raise ValueError("Pressure levels must be positive")

        if (
            torch.any(latitude_deg < -90).item()
            or torch.any(latitude_deg > 90).item()
        ):
            raise ValueError("Latitudes must lie between -90 and 90 degrees")

    @staticmethod
    def _patch_centres(
        coordinates: torch.Tensor,
        patch_size: int,
        padding_mode: str,
    ) -> torch.Tensor:
        """Calculate coordinate centres using the embedding padding rules."""

        remainder = (-coordinates.numel()) % patch_size

        if remainder:
            if padding_mode == "replicate":
                padding = coordinates[-1:].expand(remainder)
            elif padding_mode == "circular":
                repeats = math.ceil(remainder / coordinates.numel())
                padding = coordinates.repeat(repeats)[:remainder]
            else:
                raise ValueError(f"Unsupported padding mode: {padding_mode}")

            coordinates = torch.cat((coordinates, padding))

        patches = coordinates.reshape(-1, patch_size)

        if padding_mode == "circular":
            # Average longitude on the circle, not across the 0/360 seam.
            radians = torch.deg2rad(patches)
            sine = torch.sin(radians).mean(dim=1)
            cosine = torch.cos(radians).mean(dim=1)
            return torch.remainder(
                torch.rad2deg(torch.atan2(sine, cosine)),
                360.0,
            )

        if padding_mode == "log":
            # Pressure is represented logarithmically in the position bias.
            return torch.exp(torch.log(patches).mean(dim=1))

        return patches.mean(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        pressure_hpa: torch.Tensor,
        latitude_deg: torch.Tensor,
        longitude_deg: torch.Tensor,
    ) -> torch.Tensor:
        """Encode an atmospheric state into a contextual 3D token grid."""

        if x.ndim != 5:
            raise ValueError(
                "Expected [B, C, Z, H, W] input, "
                f"received a {x.ndim}-dimensional tensor"
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, received {x.shape[1]}"
            )

        if not x.is_floating_point():
            raise TypeError("Input tensor must be floating-point")

        if any(size == 0 for size in x.shape):
            raise ValueError("Input dimensions must be non-zero")

        self._validate_input_coordinates(
            x,
            pressure_hpa,
            latitude_deg,
            longitude_deg,
        )

        patch_z, patch_h, patch_w = self.patch_size

        patch_pressure = self._patch_centres(
            pressure_hpa, patch_z, "log"
        )
        patch_latitude = self._patch_centres(
            latitude_deg, patch_h, "replicate"
        )
        patch_longitude = self._patch_centres(
            longitude_deg, patch_w, "circular"
        )

        # [B, C, Z, H, W] -> [B, embedding_dim, Z', H', W']
        embedded = self.patch_embedding(x)

        # Transformer components use channels-last token grids.
        tokens = embedded.permute(0, 2, 3, 4, 1).contiguous()

        tokens = self.stage(
            tokens,
            pressure_hpa=patch_pressure,
            latitude_deg=patch_latitude,
            longitude_deg=patch_longitude,
        )

        return self.norm(tokens)
