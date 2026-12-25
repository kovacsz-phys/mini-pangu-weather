"""Multi-head self-attention for 3D atmospheric windows."""

from __future__ import annotations

import torch
import torch.nn as nn


class WindowAttention3D(nn.Module):
    """Multi-head self-attention within individual 3D windows.

    Input:
        x: [number_of_windows, tokens_per_window, embedding_dim]

    Optional relative position bias:
        [num_heads, N, N]
        or [number_of_windows, num_heads, N, N]

    Optional additive attention mask:
        [N, N]
        or [number_of_windows, N, N]

    Output:
        [number_of_windows, tokens_per_window, embedding_dim]
    """

    def __init__(
        self,
        embedding_dim: int = 48,
        num_heads: int = 4,
        qkv_bias: bool = True,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")

        if num_heads <= 0:
            raise ValueError("num_heads must be positive")

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        if not 0.0 <= attention_dropout < 1.0:
            raise ValueError("attention_dropout must be in [0, 1)")

        if not 0.0 <= projection_dropout < 1.0:
            raise ValueError("projection_dropout must be in [0, 1)")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(
            embedding_dim,
            3 * embedding_dim,
            bias=qkv_bias,
        )

        self.attention_dropout = nn.Dropout(attention_dropout)

        self.projection = nn.Linear(
            embedding_dim,
            embedding_dim,
        )

        self.projection_dropout = nn.Dropout(projection_dropout)

    def forward(
        self,
        x: torch.Tensor,
        relative_position_bias: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                "Expected [number_of_windows, tokens, embedding_dim]"
            )

        batch_windows, num_tokens, channels = x.shape

        if batch_windows == 0 or num_tokens == 0:
            raise ValueError("Window and token dimensions must be non-zero")

        if channels != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"received {channels}"
            )

        if not x.is_floating_point():
            raise TypeError("Input must have a floating-point dtype")

        if not torch.isfinite(x).all().item():
            raise ValueError("Input contains non-finite values")

        # Q, K, V:
        # [B_windows, N, 3 * C]
        qkv = self.qkv(x)

        # [B_windows, N, 3, heads, head_dim]
        qkv = qkv.reshape(
            batch_windows,
            num_tokens,
            3,
            self.num_heads,
            self.head_dim,
        )

        # [3, B_windows, heads, N, head_dim]
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        # Scaled dot-product attention.
        # [B_windows, heads, N, N]
        attention = (q @ k.transpose(-2, -1)) * self.scale

        if relative_position_bias is not None:

            if relative_position_bias.shape == (
                self.num_heads,
                num_tokens,
                num_tokens,
            ):
                bias = relative_position_bias.unsqueeze(0)

            elif relative_position_bias.shape == (
                batch_windows,
                self.num_heads,
                num_tokens,
                num_tokens,
            ):
                bias = relative_position_bias

            else:
                raise ValueError(
                    "Relative position bias must have shape "
                    "[heads, N, N] or [windows, heads, N, N]"
                )

            if bias.device != x.device:
                raise ValueError("Position bias and input must share a device")

            if bias.dtype != x.dtype:
                raise ValueError("Position bias and input must share a dtype")

            if not torch.isfinite(bias).all().item():
                raise ValueError("Position bias contains non-finite values")

            attention = attention + bias

        if attention_mask is not None:

            if attention_mask.shape == (num_tokens, num_tokens):
                mask = attention_mask[None, None, :, :]

            elif attention_mask.shape == (
                batch_windows,
                num_tokens,
                num_tokens,
            ):
                mask = attention_mask[:, None, :, :]

            else:
                raise ValueError(
                    "Attention mask must have shape [N, N] "
                    "or [windows, N, N]"
                )

            if mask.device != x.device:
                raise ValueError("Attention mask and input must share a device")

            if mask.dtype != x.dtype:
                raise ValueError("Attention mask and input must share a dtype")

            if not torch.isfinite(mask).all().item():
                raise ValueError("Attention mask contains non-finite values")

            attention = attention + mask

        attention = torch.softmax(attention, dim=-1)

        attention = self.attention_dropout(attention)

        # [B_windows, heads, N, head_dim]
        output = attention @ v

        # [B_windows, N, embedding_dim]
        output = output.transpose(1, 2).reshape(
            batch_windows,
            num_tokens,
            self.embedding_dim,
        )

        output = self.projection(output)

        return self.projection_dropout(output)
