"""Learned 3D patch-expansion decoder for atmospheric fields."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class PatchExpansionDecoder3D(nn.Module):
    """Expand contextual 3D tokens into an atmospheric state.

    Input:
        tokens: [B, Z', H', W', embedding_dim]

    Output:
        [B, output_channels, Z, H, W]

    The output dimensions are supplied explicitly because the encoder
    may have padded the original grid before patch embedding.
    """

    def __init__(
        self,
        embedding_dim: int = 48,
        output_channels: int = 4,
        patch_size: Sequence[int] = (1, 4, 4),
        bias: bool = True,
    ) -> None:
        super().__init__()

        if (
            not isinstance(embedding_dim, int)
            or isinstance(embedding_dim, bool)
            or embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer")

        if (
            not isinstance(output_channels, int)
            or isinstance(output_channels, bool)
            or output_channels <= 0
        ):
            raise ValueError("output_channels must be a positive integer")

        if len(patch_size) != 3:
            raise ValueError(
                "patch_size must contain (vertical, latitude, longitude)"
            )

        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in patch_size
        ):
            raise ValueError("All patch dimensions must be positive integers")

        self.embedding_dim = embedding_dim
        self.output_channels = output_channels
        self.patch_size = tuple(patch_size)

        self.expansion = nn.ConvTranspose3d(
            in_channels=embedding_dim,
            out_channels=output_channels,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=bias,
        )

    def _validate_output_shape(
        self,
        output_shape: Sequence[int],
        expanded_shape: tuple[int, int, int],
    ) -> tuple[int, int, int]:
        if len(output_shape) != 3:
            raise ValueError(
                "output_shape must contain (vertical, latitude, longitude)"
            )

        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in output_shape
        ):
            raise ValueError(
                "All output dimensions must be positive integers"
            )

        requested = tuple(output_shape)

        for name, requested_size, expanded_size, patch_size in zip(
            ("vertical", "latitude", "longitude"),
            requested,
            expanded_shape,
            self.patch_size,
        ):
            minimum_size = expanded_size - patch_size + 1

            if not minimum_size <= requested_size <= expanded_size:
                raise ValueError(
                    f"Requested {name} size {requested_size} is "
                    f"incompatible with expanded size {expanded_size} "
                    f"and patch size {patch_size}"
                )

        return requested

    def forward(
        self,
        tokens: torch.Tensor,
        output_shape: Sequence[int],
    ) -> torch.Tensor:
        """Expand tokens and crop them to the original spatial dimensions."""

        if tokens.ndim != 5:
            raise ValueError(
                "Expected [B, Z', H', W', embedding_dim] input, "
                f"received a {tokens.ndim}-dimensional tensor"
            )

        if tokens.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"received {tokens.shape[-1]}"
            )

        if any(size == 0 for size in tokens.shape):
            raise ValueError("Input dimensions must be non-zero")

        if not tokens.is_floating_point():
            raise TypeError("Input tokens must be floating-point")

        # [B, Z', H', W', C] -> [B, C, Z', H', W']
        tokens = tokens.permute(0, 4, 1, 2, 3).contiguous()

        # Expand every token into its corresponding 3D patch.
        expanded = self.expansion(tokens)

        expanded_shape = tuple(expanded.shape[-3:])
        target_z, target_h, target_w = self._validate_output_shape(
            output_shape,
            expanded_shape,
        )

        # Remove the padding introduced before patch embedding.
        return expanded[:, :, :target_z, :target_h, :target_w]
