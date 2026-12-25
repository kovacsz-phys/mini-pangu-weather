"""Shifted 3D atmospheric windows with spherical longitude periodicity."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from .window_3d import WindowPartitionInfo, _validate_window_size


@dataclass(frozen=True)
class ShiftedWindowPartitionInfo:
    """Metadata for reversing shifted-window partitioning."""

    window_info: WindowPartitionInfo
    shift_size: tuple[int, int, int]


def _validate_shift_size(
    shift_size: Sequence[int],
    window_size: tuple[int, int, int],
) -> tuple[int, int, int]:
    if len(shift_size) != 3:
        raise ValueError(
            "shift_size must contain (vertical, latitude, longitude)"
        )

    result = tuple(int(value) for value in shift_size)

    if any(value < 0 for value in result):
        raise ValueError("Shift dimensions cannot be negative")

    if any(shift >= window for shift, window in zip(result, window_size)):
        raise ValueError("Every shift must be smaller than its window dimension")

    return result


def _partition_grid(x: torch.Tensor, window_size: tuple[int, int, int]):
    """Partition a padded channels-last grid."""

    batch_size, depth, height, width, channels = x.shape
    wd, wh, ww = window_size

    num_d = depth // wd
    num_h = height // wh
    num_w = width // ww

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

    return windows.reshape(
        batch_size * num_d * num_h * num_w,
        wd * wh * ww,
        channels,
    )


def _partition_boolean_grid(
    x: torch.Tensor,
    window_size: tuple[int, int, int],
) -> torch.Tensor:
    """Partition a [B,D,H,W] boolean or integer grid."""

    batch_size, depth, height, width = x.shape
    wd, wh, ww = window_size

    num_d = depth // wd
    num_h = height // wh
    num_w = width // ww

    windows = x.reshape(
        batch_size,
        num_d, wd,
        num_h, wh,
        num_w, ww,
    )

    windows = windows.permute(
        0, 1, 3, 5, 2, 4, 6
    ).contiguous()

    return windows.reshape(
        batch_size * num_d * num_h * num_w,
        wd * wh * ww,
    )


def shifted_window_partition_3d(
    x: torch.Tensor,
    window_size: Sequence[int] = (2, 4, 4),
    shift_size: Sequence[int] | None = None,
    mask_dtype: torch.dtype = torch.float32,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    ShiftedWindowPartitionInfo,
]:
    """Shift and partition a channels-last atmospheric grid.

    Args:
        x:
            Atmospheric grid [B,D,H,W,C].

        window_size:
            Window dimensions (vertical, latitude, longitude).

        shift_size:
            Shift dimensions. Defaults to half the window size.

        mask_dtype:
            Floating-point dtype for the additive boundary mask.

    Returns:
        windows:
            [number_of_windows, tokens_per_window, C]

        valid_windows:
            Boolean [number_of_windows, tokens_per_window].
            Invalid vertical/latitude padding is False.

        attention_mask:
            Additive mask [number_of_windows, N, N].
            Prevents artificial vertical/latitude wraparound.
            Also masks invalid keys.

        info:
            Metadata for shifted_window_reverse_3d().
    """

    if x.ndim != 5:
        raise ValueError("Expected input shape [B,D,H,W,C]")

    if any(size == 0 for size in x.shape):
        raise ValueError("Input dimensions must be non-zero")

    if not x.is_floating_point():
        raise TypeError("Input must have a floating-point dtype")

    if not torch.isfinite(x).all().item():
        raise ValueError("Input contains non-finite values")

    if not torch.empty((), dtype=mask_dtype).is_floating_point():
        raise TypeError("mask_dtype must be floating-point")

    batch_size, depth, height, width, channels = x.shape

    window = _validate_window_size(window_size)

    if shift_size is None:
        shift = tuple(value // 2 for value in window)
    else:
        shift = _validate_shift_size(shift_size, window)

    sd, sh, sw = shift
    wd, wh, ww = window

    # Calculate padded dimensions.
    pad_d = (-depth) % wd
    pad_h = (-height) % wh
    pad_w = (-width) % ww

    padded_d = depth + pad_d
    padded_h = height + pad_h
    padded_w = width + pad_w

    # Shift longitude on the ORIGINAL periodic grid.
    # Do this before adding periodic longitude padding.
    if sw:
        x = torch.roll(x, shifts=-sw, dims=3)

    # Pad vertical and latitude dimensions.
    if pad_d or pad_h:
        x = x.permute(0, 4, 1, 2, 3)

        x = F.pad(
            x,
            (0, 0, 0, pad_h, 0, pad_d),
            mode="replicate",
        )

        x = x.permute(0, 2, 3, 4, 1).contiguous()

    # Shift the padded vertical and latitude dimensions.
    if sd or sh:
        x = torch.roll(
            x,
            shifts=(-sd, -sh),
            dims=(1, 2),
        )

    # Extend longitude periodically after shifting.
    if pad_w:
        longitude_indices = (
            torch.arange(padded_w, device=x.device) % width
        )
        x = x.index_select(3, longitude_indices)

    # Build validity on the padded grid.
    # Periodic longitude copies remain valid.
    valid = torch.zeros(
        (batch_size, padded_d, padded_h, padded_w),
        dtype=torch.bool,
        device=x.device,
    )
    valid[:, :depth, :height, :] = True

    # Move validity exactly as the atmospheric data was moved.
    if sd or sh:
        valid = torch.roll(
            valid,
            shifts=(-sd, -sh),
            dims=(1, 2),
        )

    windows = _partition_grid(x, window)

    valid_windows = _partition_boolean_grid(valid, window)

    # Create region identifiers in the shifted coordinate system.
    # Different regions must not attend to one another.
    d_positions = torch.arange(padded_d, device=x.device)
    h_positions = torch.arange(padded_h, device=x.device)

    if sd:
        d_regions = (d_positions >= padded_d - sd).long()
    else:
        d_regions = torch.zeros_like(d_positions)

    if sh:
        h_regions = (h_positions >= padded_h - sh).long()
    else:
        h_regions = torch.zeros_like(h_positions)

    region_grid = (
        d_regions[:, None, None] * 2
        + h_regions[None, :, None]
    ).expand(padded_d, padded_h, padded_w)

    # Every batch element has the same geometric boundary regions.
    # Expand across the batch so the region mask matches the
    # batch-expanded atmospheric and validity windows.
    region_grid = region_grid.unsqueeze(0).expand(
        batch_size,
        padded_d,
        padded_h,
        padded_w,
    )

    region_windows = _partition_boolean_grid(
        region_grid,
        window,
    )

    # Mask pairs belonging to different non-periodic regions.
    # Longitude is deliberately excluded from this region mask.
    different_regions = (
        region_windows[:, :, None]
        != region_windows[:, None, :]
    )

    attention_mask = torch.zeros(
        different_regions.shape,
        dtype=mask_dtype,
        device=x.device,
    )

    attention_mask = attention_mask.masked_fill(
        different_regions,
        torch.finfo(mask_dtype).min,
    )

    # Also mask invalid padding positions as keys.
    attention_mask = attention_mask.masked_fill(
        ~valid_windows[:, None, :],
        torch.finfo(mask_dtype).min,
    )

    window_info = WindowPartitionInfo(
        batch_size=batch_size,
        original_shape=(depth, height, width),
        padded_shape=(padded_d, padded_h, padded_w),
        window_size=window,
    )

    info = ShiftedWindowPartitionInfo(
        window_info=window_info,
        shift_size=shift,
    )

    return windows, valid_windows, attention_mask, info


def shifted_window_reverse_3d(
    windows: torch.Tensor,
    info: ShiftedWindowPartitionInfo,
) -> torch.Tensor:
    """Reverse shifted partitioning and reconstruct the original grid."""

    if windows.ndim != 3:
        raise ValueError(
            "Expected [number_of_windows, tokens_per_window, channels]"
        )

    if not windows.is_floating_point():
        raise TypeError("Window tensor must have a floating-point dtype")

    base = info.window_info

    batch_size = base.batch_size
    depth, height, width = base.original_shape
    padded_d, padded_h, padded_w = base.padded_shape
    wd, wh, ww = base.window_size

    sd, sh, sw = info.shift_size

    if any(value <= 0 for value in base.original_shape):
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
            f"Expected {expected_tokens} tokens, "
            f"received {windows.shape[1]}"
        )

    channels = windows.shape[2]

    # Reconstruct the COMPLETE padded grid first.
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

    # Reverse vertical and latitude shifts BEFORE cropping padding.
    if sd or sh:
        x = torch.roll(
            x,
            shifts=(sd, sh),
            dims=(1, 2),
        )

    # Remove vertical and latitude padding.
    x = x[:, :depth, :height, :, :]

    # Fold periodic longitude copies back into the shifted grid.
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

    # Reverse the longitude shift.
    if sw:
        result = torch.roll(result, shifts=sw, dims=3)

    return result
