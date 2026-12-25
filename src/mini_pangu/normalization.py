"""Streaming normalization for multi-level atmospheric fields."""

from __future__ import annotations

import torch
from torch import nn


class AtmosphericNormalization(nn.Module):
    """Normalize atmospheric variables independently at each pressure level.

    Input:
        [B, C, Z, H, W]

    Statistics:
        One mean and standard deviation for every (channel, level) pair.

    Statistics are accumulated in CPU float64 using the parallel
    Welford algorithm. Finalized statistics are stored as float32
    buffers and follow the module when moved to another device.
    """

    def __init__(
        self,
        num_channels: int = 4,
        num_levels: int = 3,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if (
            not isinstance(num_channels, int)
            or isinstance(num_channels, bool)
            or num_channels <= 0
        ):
            raise ValueError("num_channels must be a positive integer")

        if (
            not isinstance(num_levels, int)
            or isinstance(num_levels, bool)
            or num_levels <= 0
        ):
            raise ValueError("num_levels must be a positive integer")

        if (
            not isinstance(eps, (int, float))
            or isinstance(eps, bool)
            or not torch.isfinite(torch.tensor(float(eps))).item()
            or eps <= 0
        ):
            raise ValueError("eps must be a finite positive number")

        self.num_channels = num_channels
        self.num_levels = num_levels
        self.eps = float(eps)

        self.register_buffer(
            "mean",
            torch.zeros(num_channels, num_levels, dtype=torch.float32),
        )
        self.register_buffer(
            "std",
            torch.ones(num_channels, num_levels, dtype=torch.float32),
        )
        self.register_buffer(
            "fitted",
            torch.tensor(False, dtype=torch.bool),
        )

        self._running_count = 0
        self._running_mean: torch.Tensor | None = None
        self._running_m2: torch.Tensor | None = None

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor")

        if x.ndim != 5:
            raise ValueError(
                "Expected [B, C, Z, H, W] input, "
                f"received a {x.ndim}-dimensional tensor"
            )

        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} channels, "
                f"received {x.shape[1]}"
            )

        if x.shape[2] != self.num_levels:
            raise ValueError(
                f"Expected {self.num_levels} pressure levels, "
                f"received {x.shape[2]}"
            )

        if any(size == 0 for size in x.shape):
            raise ValueError("Input dimensions must be non-zero")

        if not x.is_floating_point():
            raise TypeError("Input must be floating-point")

        if not torch.isfinite(x).all().item():
            raise ValueError("Input contains non-finite values")

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Add a training batch to the running statistics."""

        if self.fitted.item():
            raise RuntimeError(
                "Statistics have already been finalized; "
                "create a new instance to fit new statistics"
            )

        self._validate_input(x)

        # [B, C, Z, H, W] -> [C, Z, B*H*W]
        values = (
            x.detach()
            .to(device="cpu", dtype=torch.float64)
            .permute(1, 2, 0, 3, 4)
            .reshape(self.num_channels, self.num_levels, -1)
        )

        batch_count = values.shape[-1]
        batch_mean = values.mean(dim=-1)
        batch_m2 = (
            (values - batch_mean.unsqueeze(-1))
            .square()
            .sum(dim=-1)
        )

        if self._running_mean is None:
            self._running_count = batch_count
            self._running_mean = batch_mean
            self._running_m2 = batch_m2
            return

        total_count = self._running_count + batch_count

        delta = batch_mean - self._running_mean

        self._running_mean = (
            self._running_mean
            + delta * (batch_count / total_count)
        )

        self._running_m2 = (
            self._running_m2
            + batch_m2
            + delta.square()
            * (
                self._running_count
                * batch_count
                / total_count
            )
        )

        self._running_count = total_count

    @torch.no_grad()
    def finalize(self) -> None:
        """Calculate and store the final population statistics."""

        if self.fitted.item():
            raise RuntimeError("Statistics have already been finalized")

        if self._running_count == 0:
            raise RuntimeError(
                "Cannot finalize normalization without training samples"
            )

        variance = self._running_m2 / self._running_count
        variance = variance.clamp_min(0.0)

        self.mean.copy_(
            self._running_mean.to(
                device=self.mean.device,
                dtype=self.mean.dtype,
            )
        )

        self.std.copy_(
            variance.sqrt().to(
                device=self.std.device,
                dtype=self.std.dtype,
            )
        )

        self.fitted.fill_(True)

        self._running_mean = None
        self._running_m2 = None
        self._running_count = 0

    def _transform(self, x: torch.Tensor, inverse: bool) -> torch.Tensor:
        self._validate_input(x)

        if not self.fitted.item():
            raise RuntimeError(
                "Normalization statistics have not been finalized"
            )

        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)

        mean = mean.view(1, self.num_channels, self.num_levels, 1, 1)
        std = std.clamp_min(self.eps).view(
            1, self.num_channels, self.num_levels, 1, 1
        )

        if inverse:
            return x * std + mean

        return (x - mean) / std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert physical atmospheric values to normalized values."""

        return self._transform(x, inverse=False)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Convert normalized values back to physical units."""

        return self._transform(x, inverse=True)
