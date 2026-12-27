"""Stages composed of alternating regular and shifted 3D Transformer blocks."""

from __future__ import annotations

import math

import torch
from torch import nn

from .transformer_block_3d import TransformerBlock3D


class TransformerStage3D(nn.Module):
    """A sequence of regular and shifted 3D Transformer blocks.

    Input and output use channels-last layout:
        [batch, pressure_levels, latitude, longitude, embedding_dim]

    Blocks alternate by default:
        even indices: regular windows
        odd indices: shifted windows
    """

    def __init__(
        self,
        embedding_dim: int = 48,
        num_heads: int = 4,
        depth: int = 4,
        window_size: tuple[int, int, int] = (2, 4, 4),
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        use_relative_position_bias: bool = True,
        shift_size: tuple[int, int, int] | None = None,
        alternate_shift: bool = True,
    ) -> None:
        super().__init__()

        if not isinstance(depth, int) or isinstance(depth, bool) or depth <= 0:
            raise ValueError("depth must be a positive integer")

        if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")

        if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")

        if embedding_dim % num_heads:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        if not isinstance(window_size, (tuple, list)) or len(window_size) != 3 or any(
            not isinstance(v, int) or isinstance(v, bool) or v <= 0
            for v in window_size
        ):
            raise ValueError(
                "window_size must contain three positive integers"
            )

        window_size = tuple(window_size)

        if shift_size is None:
            shift_size = tuple(size // 2 for size in window_size)
        else:
            if not isinstance(shift_size, (tuple, list)) or len(shift_size) != 3:
                raise ValueError(
                    "shift_size must contain three values"
                )
            if any(
                not isinstance(v, int) or isinstance(v, bool) or v < 0
                for v in shift_size
            ):
                raise ValueError(
                    "shift_size must contain non-negative integers"
                )
            shift_size = tuple(shift_size)

        if any(
            shift >= window
            for shift, window in zip(shift_size, window_size)
        ):
            raise ValueError(
                "Every shift must be smaller than its window"
            )

        if not isinstance(alternate_shift, bool):
            raise TypeError("alternate_shift must be a boolean")

        if not math.isfinite(mlp_ratio) or mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive and finite")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.depth = depth
        self.window_size = window_size
        self.shift_size = shift_size
        self.alternate_shift = alternate_shift

        blocks = []

        for index in range(depth):
            use_shift = alternate_shift and index % 2 == 1

            block_shift = (
                shift_size if use_shift else (0, 0, 0)
            )

            blocks.append(
                TransformerBlock3D(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=block_shift,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    use_relative_position_bias=use_relative_position_bias,
                )
            )

        self.blocks = nn.ModuleList(blocks)

    def forward(
        self,
        x: torch.Tensor,
        pressure_hpa: torch.Tensor | None = None,
        latitude_deg: torch.Tensor | None = None,
        longitude_deg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply all Transformer blocks sequentially."""

        for block in self.blocks:
            x = block(
                x,
                pressure_hpa=pressure_hpa,
                latitude_deg=latitude_deg,
                longitude_deg=longitude_deg,
            )

        return x
