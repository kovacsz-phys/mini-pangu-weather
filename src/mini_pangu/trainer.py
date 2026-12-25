"""Training and validation utilities for miniature Pangu forecasts."""

from __future__ import annotations

import random
from collections.abc import Iterable
from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader

from .loss import LatitudeWeightedMSELoss
from .normalization import AtmosphericNormalization


def select_device() -> torch.device:
    """Prefer Apple MPS, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed Python and PyTorch random-number generators."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ForecastTrainer:
    """Train and validate a 3D atmospheric forecasting model.

    The input and target fields are normalized using the same fitted
    AtmosphericNormalization instance. Coordinate vectors are passed
    to the forecasting model on every forward pass.

    Metrics are calculated in normalized space:
        loss: configured geographically weighted loss
        mse: ordinary mean squared error
        mae: ordinary mean absolute error
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        normalization: AtmosphericNormalization,
        loss_fn: LatitudeWeightedMSELoss,
        pressure_hpa: torch.Tensor,
        latitude_deg: torch.Tensor,
        longitude_deg: torch.Tensor,
        device: torch.device | str | None = None,
        scheduler: object | None = None,
        patience: int | None = None,
        min_delta: float = 0.0,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer")

        if not isinstance(normalization, AtmosphericNormalization):
            raise TypeError(
                "normalization must be an AtmosphericNormalization instance"
            )

        if not normalization.fitted.item():
            raise ValueError("normalization statistics must be finalized")

        if not isinstance(loss_fn, LatitudeWeightedMSELoss):
            raise TypeError(
                "loss_fn must be a LatitudeWeightedMSELoss instance"
            )

        if patience is not None:
            if (
                not isinstance(patience, int)
                or isinstance(patience, bool)
                or patience <= 0
            ):
                raise ValueError("patience must be a positive integer or None")

        if (
            not isinstance(min_delta, (int, float))
            or isinstance(min_delta, bool)
            or not torch.isfinite(torch.tensor(float(min_delta))).item()
            or min_delta < 0
        ):
            raise ValueError("min_delta must be a finite non-negative number")

        self.device = (
            torch.device(device) if device is not None else select_device()
        )

        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        self.model = model.to(self.device)
        self.normalization = normalization.to(self.device)
        self.loss_fn = loss_fn.to(self.device)

        self.optimizer = optimizer
        self.scheduler = scheduler
        self.patience = patience
        self.min_delta = float(min_delta)

        self.pressure_hpa = self._coordinate(pressure_hpa, "pressure_hpa")
        self.latitude_deg = self._coordinate(latitude_deg, "latitude_deg")
        self.longitude_deg = self._coordinate(longitude_deg, "longitude_deg")

    def _coordinate(self, values: torch.Tensor, name: str) -> torch.Tensor:
        values = torch.as_tensor(values, dtype=torch.float32)

        if values.ndim != 1 or values.numel() == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional tensor")

        if not torch.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")

        return values.to(self.device)

    def _run_epoch(
        self,
        loader: Iterable,
        training: bool,
    ) -> dict[str, float]:
        self.model.train(training)

        total_samples = 0
        total_loss = 0.0
        total_mse = 0.0
        total_mae = 0.0

        for batch in loader:
            if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                raise ValueError(
                    "Each batch must contain (input_fields, target_fields)"
                )

            inputs, targets = batch

            if not isinstance(inputs, torch.Tensor) or not isinstance(
                targets, torch.Tensor
            ):
                raise TypeError("Batch inputs and targets must be tensors")

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            inputs = self.normalization(inputs)
            targets = self.normalization(targets)

            if training:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                predictions = self.model(
                    inputs,
                    pressure_hpa=self.pressure_hpa,
                    latitude_deg=self.latitude_deg,
                    longitude_deg=self.longitude_deg,
                )

                loss = self.loss_fn(predictions, targets)

                if not torch.isfinite(loss).item():
                    raise FloatingPointError(
                        "Non-finite loss encountered during "
                        + ("training" if training else "validation")
                    )

                if training:
                    loss.backward()
                    self.optimizer.step()

            batch_size = inputs.shape[0]

            total_samples += batch_size
            total_loss += loss.detach().item() * batch_size
            total_mse += (
                (predictions.detach() - targets).square().mean().item()
                * batch_size
            )
            total_mae += (
                (predictions.detach() - targets).abs().mean().item()
                * batch_size
            )

        if total_samples == 0:
            raise ValueError("The data loader produced no samples")

        return {
            "loss": total_loss / total_samples,
            "mse": total_mse / total_samples,
            "mae": total_mae / total_samples,
        }

    def train_epoch(self, loader: DataLoader) -> dict[str, float]:
        """Run one training epoch."""
        return self._run_epoch(loader, training=True)

    @torch.no_grad()
    def validate_epoch(self, loader: DataLoader) -> dict[str, float]:
        """Run one validation epoch without calculating gradients."""
        return self._run_epoch(loader, training=False)

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        epochs: int,
    ) -> list[dict[str, float]]:
        """Train for multiple epochs, with optional scheduling and early stopping."""

        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        history: list[dict[str, float]] = []
        best_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            validation_metrics = self.validate_epoch(validation_loader)

            validation_loss = validation_metrics["loss"]

            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(validation_loss)
                else:
                    self.scheduler.step()

            learning_rate = float(self.optimizer.param_groups[0]["lr"])

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_mse": train_metrics["mse"],
                "train_mae": train_metrics["mae"],
                "validation_loss": validation_metrics["loss"],
                "validation_mse": validation_metrics["mse"],
                "validation_mae": validation_metrics["mae"],
                "learning_rate": learning_rate,
            }

            history.append(record)

            if validation_loss < best_loss - self.min_delta:
                best_loss = validation_loss
                epochs_without_improvement = 0

                if self.patience is not None:
                    best_state = deepcopy(self.model.state_dict())
            else:
                epochs_without_improvement += 1

            if (
                self.patience is not None
                and epochs_without_improvement >= self.patience
            ):
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return history
