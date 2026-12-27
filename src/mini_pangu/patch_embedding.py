"""Three-dimensional atmospheric patch embedding."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding3D(nn.Module):
    """Embed atmospheric fields into a 3D grid of patch tokens.

    Input:
        [batch, channels, pressure_levels, latitude, longitude]

    Output:
        [batch, embedding_dim, output_levels, output_latitude,
         output_longitude]

    Longitude padding is periodic. Latitude and vertical padding replicate
    their respective boundary values.
    """

    def __init__(
        self,
        in_channels: int = 4,
        embedding_dim: int = 48,
        patch_size: Sequence[int] = (1, 4, 4),
        bias: bool = True,
    ) -> None:
        super().__init__()

        for name, value in (
            ("in_channels", in_channels),
            ("embedding_dim", embedding_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        if (
            not isinstance(patch_size, Sequence)
            or isinstance(patch_size, (str, bytes))
        ):
            raise TypeError("patch_size must be a sequence of three integers")

        if len(patch_size) != 3:
            raise ValueError(
                "patch_size must contain (vertical, latitude, longitude)"
            )

        for value in patch_size:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("Every patch dimension must be an integer")
            if value <= 0:
                raise ValueError("All patch dimensions must be positive")

        patch_size = tuple(patch_size)

        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.patch_size = patch_size

        self.projection = nn.Conv3d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=bias,
        )

        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert an atmospheric tensor into patch embeddings."""

        if x.ndim != 5:
            raise ValueError(
                "Expected a 5D tensor [B, C, Z, H, W], "
                f"received a tensor with {x.ndim} dimensions"
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"received {x.shape[1]}"
            )

        if not x.is_floating_point():
            raise TypeError("Input tensor must have a floating-point dtype")

        if any(size == 0 for size in x.shape):
            raise ValueError("Input dimensions must be non-zero")

        patch_z, patch_h, patch_w = self.patch_size

        depth, height, width = x.shape[-3:]

        pad_z = (-depth) % patch_z
        pad_h = (-height) % patch_h
        pad_w = (-width) % patch_w

        # Longitude is periodic: the eastern boundary wraps to the west.
        if pad_w:
            x = F.pad(
                x,
                (0, pad_w, 0, 0, 0, 0),
                mode="circular",
            )

        # Replicate the boundary values at the latitude and vertical edges.
        if pad_h or pad_z:
            x = F.pad(
                x,
                (0, 0, 0, pad_h, 0, pad_z),
                mode="replicate",
            )

        x = self.projection(x)
        return self.activation(x)
