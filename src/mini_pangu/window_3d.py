"""Partition and reconstruct 3D atmospheric attention windows."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class WindowPartitionInfo:
    """Metadata required to reconstruct a partitioned tensor."""

    batch_size: int
    original_shape: tuple[int, int, int]
    padded_shape: tuple[int, int, int]
    window_size: tuple[int, int, int]


def _validate_window_size(
    window_size: Sequence[int],
) -> tuple[int, int, int]:

    if len(window_size) != 3:
        raise ValueError(
            "window_size must contain (vertical, latitude, longitude)"
        )

    result = tuple(int(value) for value in window_size)

    if any(value <= 0 for value in result):
        raise ValueError("All window dimensions must be positive")

    return result


def window_partition_3d(
    x: torch.Tensor,
    window_size: Sequence[int] = (2, 4, 4),
) -> tuple[torch.Tensor, torch.Tensor, WindowPartitionInfo]:
    """Partition a channels-last atmospheric grid into 3D windows.

    Args:
        x:
            [B, D, H, W, C]

        window_size:
            (window_depth, window_height, window_width)

    Returns:
        windows:
            [B * number_of_windows, window_tokens, C]

        valid_windows:
            Boolean tensor [B * number_of_windows, window_tokens].

            Invalid vertical and latitude padding is marked False.
            Periodic longitude copies remain True.

        info:
            Metadata required by window_reverse_3d.
    """

    if x.ndim != 5:
        raise ValueError(
            "Expected [B, D, H, W, C]"
        )

    if any(size == 0 for size in x.shape):
        raise ValueError("Input dimensions must be non-zero")

    if not x.is_floating_point():
        raise TypeError("Input must have a floating-point dtype")

    batch_size, depth, height, width, channels = x.shape

    wd, wh, ww = _validate_window_size(window_size)

    # Calculate padding required for complete windows.
    pad_d = (-depth) % wd
    pad_h = (-height) % wh
    pad_w = (-width) % ww

    padded_d = depth + pad_d
    padded_h = height + pad_h
    padded_w = width + pad_w

    # Replicate vertical and latitude boundaries.
    # Convert to channels-first for torch.nn.functional.pad.
    if pad_d or pad_h:
        x = x.permute(0, 4, 1, 2, 3)

        x = F.pad(
            x,
            (0, 0, 0, pad_h, 0, pad_d),
            mode="replicate",
        )

        x = x.permute(0, 2, 3, 4, 1).contiguous()

    # Periodically extend longitude.
    # The added positions correspond to actual locations
    # at the opposite side of the global longitude grid.
    if pad_w:
        longitude_indices = (
            torch.arange(padded_w, device=x.device) % width
        )

        x = x.index_select(3, longitude_indices)

    # Build a validity mask.
    # Vertical and latitude padding are invalid.
    # Periodic longitude copies are valid.
    valid = torch.zeros(
        (batch_size, padded_d, padded_h, padded_w),
        dtype=torch.bool,
        device=x.device,
    )

    valid[:, :depth, :height, :] = True

    # Number of windows along each dimension.
    num_d = padded_d // wd
    num_h = padded_h // wh
    num_w = padded_w // ww

    # Partition atmospheric values.
    windows = x.reshape(
        batch_size,
        num_d, wd,
        num_h, wh,
        num_w, ww,
        channels,
    )

    windows = windows.permute(
        0, 1, 3, 5, 2, 4, 6, 7
    ).contiguous()

    windows = windows.reshape(
        batch_size * num_d * num_h * num_w,
        wd * wh * ww,
        channels,
    )

    # Partition validity information in exactly the same order.
    valid_windows = valid.reshape(
        batch_size,
        num_d, wd,
        num_h, wh,
        num_w, ww,
    )

    valid_windows = valid_windows.permute(
        0, 1, 3, 5, 2, 4, 6
    ).contiguous()

    valid_windows = valid_windows.reshape(
        batch_size * num_d * num_h * num_w,
        wd * wh * ww,
    )

    info = WindowPartitionInfo(
        batch_size=batch_size,
        original_shape=(depth, height, width),
        padded_shape=(padded_d, padded_h, padded_w),
        window_size=(wd, wh, ww),
    )

    return windows, valid_windows, info


def window_reverse_3d(
    windows: torch.Tensor,
    info: WindowPartitionInfo,
) -> torch.Tensor:
    """Reconstruct the original atmospheric grid from 3D windows.

    Periodically duplicated longitude outputs are averaged
    back into their corresponding original grid positions.
    """

    if windows.ndim != 3:
        raise ValueError(
            "Expected [number_of_windows, window_tokens, channels]"
        )

    if not windows.is_floating_point():
        raise TypeError("Window tensor must have a floating-point dtype")

    batch_size = info.batch_size

    depth, height, width = info.original_shape
    padded_d, padded_h, padded_w = info.padded_shape

    wd, wh, ww = info.window_size

    if any(value <= 0 for value in info.original_shape):
        raise ValueError("Original dimensions must be positive")

    if (
        padded_d % wd != 0
        or padded_h % wh != 0
        or padded_w % ww != 0
    ):
        raise ValueError("Padded dimensions must be divisible by window size")

    num_d = padded_d // wd
    num_h = padded_h // wh
    num_w = padded_w // ww

    expected_windows = batch_size * num_d * num_h * num_w
    expected_tokens = wd * wh * ww

    if windows.shape[0] != expected_windows:
        raise ValueError(
            f"Expected {expected_windows} windows, "
            f"received {windows.shape[0]}"
        )

    if windows.shape[1] != expected_tokens:
        raise ValueError(
            f"Expected {expected_tokens} tokens per window, "
            f"received {windows.shape[1]}"
        )

    channels = windows.shape[2]

    # Reconstruct the padded grid.
    x = windows.reshape(
        batch_size,
        num_d, num_h, num_w,
        wd, wh, ww,
        channels,
    )

    x = x.permute(
        0, 1, 4, 2, 5, 3, 6, 7
    ).contiguous()

    x = x.reshape(
        batch_size,
        padded_d,
        padded_h,
        padded_w,
        channels,
    )

    # Remove vertical and latitude padding.
    x = x[:, :depth, :height, :, :]

    # Fold periodic longitude copies back into the original grid.
    longitude_indices = (
        torch.arange(padded_w, device=x.device) % width
    )

    result = x.new_zeros(
        batch_size,
        depth,
        height,
        width,
        channels,
    ).index_add(
        3,
        longitude_indices,
        x,
    )

    counts = torch.zeros(
        width,
        dtype=x.dtype,
        device=x.device,
    ).index_add(
        0,
        longitude_indices,
        torch.ones(
            padded_w,
            dtype=x.dtype,
            device=x.device,
        ),
    )

    result = result / counts.reshape(1, 1, 1, width, 1)

    return result


def window_validity_to_attention_mask(
    valid_windows: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert window validity into an additive attention mask.

    Invalid positions are masked as keys. Invalid query outputs
    are discarded during window reconstruction.

    Returns:
        [number_of_windows, tokens_per_window, tokens_per_window]
    """

    if valid_windows.ndim != 2:
        raise ValueError("Expected a two-dimensional validity tensor")

    if valid_windows.dtype != torch.bool:
        raise TypeError("valid_windows must have boolean dtype")

    if valid_windows.shape[0] == 0 or valid_windows.shape[1] == 0:
        raise ValueError("Validity tensor dimensions must be non-zero")

    if not valid_windows.any(dim=1).all().item():
        raise ValueError("Every window must contain at least one valid token")

    if not torch.empty((), dtype=dtype).is_floating_point():
        raise TypeError("Attention mask dtype must be floating-point")

    num_windows, num_tokens = valid_windows.shape

    mask = torch.zeros(
        num_windows,
        num_tokens,
        num_tokens,
        dtype=dtype,
        device=valid_windows.device,
    )

    # Mask invalid keys for every query.
    mask = mask.masked_fill(
        ~valid_windows[:, None, :],
        torch.finfo(dtype).min,
    )

    return mask
