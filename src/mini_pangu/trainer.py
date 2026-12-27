"""Training and validation utilities for miniature Pangu forecasts."""

from __future__ import annotations

import random
from collections.abc import Iterable
from copy import deepcopy
import math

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

        self.completed_epochs = 0
        self.history: list[dict[str, float]] = []
        self.best_loss = float("inf")
        self.best_state: dict[str, torch.Tensor] | None = None
        self.epochs_without_improvement = 0
        self.stopped = False

        self.pressure_hpa = self._coordinate(pressure_hpa, "pressure_hpa")
        self.latitude_deg = self._coordinate(latitude_deg, "latitude_deg")
        self.longitude_deg = self._coordinate(longitude_deg, "longitude_deg")

        if not torch.all((-90.0 <= self.latitude_deg) & (self.latitude_deg <= 90.0)):
            raise ValueError("latitude_deg values must be within [-90, 90]")

        if not torch.all((0.0 <= self.longitude_deg) & (self.longitude_deg < 360.0)):
            raise ValueError("longitude_deg values must be within [0, 360)")

    def _coordinate(self, values: torch.Tensor, name: str) -> torch.Tensor:
        values = torch.as_tensor(values, dtype=torch.float32)

        if values.ndim != 1 or values.numel() == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional tensor")

        if not torch.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")

        return values.to(self.device)

    def _validate_batch(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        if inputs.ndim != 5 or targets.ndim != 5:
            raise ValueError("Batch tensors must have shape [B, C, Z, H, W]")

        if inputs.shape != targets.shape:
            raise ValueError("Input and target batch shapes must match")

        if inputs.shape[0] == 0:
            raise ValueError("Batch size must be non-zero")

        if any(size == 0 for size in inputs.shape[1:]):
            raise ValueError("Batch dimensions must be non-zero")

        _, channels, levels, height, width = inputs.shape

        if channels != self.normalization.num_channels:
            raise ValueError(
                f"Expected {self.normalization.num_channels} channels, "
                f"received {channels}"
            )

        if levels != self.normalization.num_levels:
            raise ValueError(
                f"Expected {self.normalization.num_levels} pressure levels, "
                f"received {levels}"
            )

        expected_dimensions = (
            ("pressure", levels, self.pressure_hpa.numel()),
            ("latitude", height, self.latitude_deg.numel()),
            ("longitude", width, self.longitude_deg.numel()),
        )
        for name, actual, expected in expected_dimensions:
            if actual != expected:
                raise ValueError(
                    f"Batch {name} dimension is {actual}; "
                    f"coordinate vector contains {expected} values"
                )

        for name in ("in_channels", "out_channels"):
            model_channels = getattr(self.model, name, None)
            if model_channels is None:
                continue
            if isinstance(model_channels, bool) or not isinstance(model_channels, int):
                raise TypeError(f"model.{name} must be a positive integer")
            if model_channels <= 0:
                raise ValueError(f"model.{name} must be a positive integer")

        model_input_channels = getattr(self.model, "in_channels", None)
        if model_input_channels is not None and channels != model_input_channels:
            raise ValueError("Input channels do not match the model")

        model_output_channels = getattr(self.model, "out_channels", None)
        if model_output_channels is not None and targets.shape[1] != model_output_channels:
            raise ValueError("Target channels do not match the model output")

        for name, tensor in (("inputs", inputs), ("targets", targets)):
            if not tensor.is_floating_point():
                raise TypeError(f"Batch {name} must be floating-point")
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"Batch {name} contains non-finite values")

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

            self._validate_batch(inputs, targets)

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

    def training_state_dict(self) -> dict:
        """Return the state needed to continue a training run."""
        return {
            "completed_epochs": self.completed_epochs,
            "history": deepcopy(self.history),
            "best_loss": self.best_loss,
            "best_state": deepcopy(self.best_state),
            "epochs_without_improvement": self.epochs_without_improvement,
            "stopped": self.stopped,
        }

    def load_training_state_dict(self, state: dict) -> None:
        """Restore the progress and early-stopping state of a training run."""
        required = {
            "completed_epochs",
            "history",
            "best_loss",
            "best_state",
            "epochs_without_improvement",
            "stopped",
        }

        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("Training state has an invalid structure")

        completed = state["completed_epochs"]
        without_improvement = state["epochs_without_improvement"]

        if (
            not isinstance(completed, int)
            or isinstance(completed, bool)
            or completed < 0
        ):
            raise ValueError("completed_epochs must be a non-negative integer")

        if (
            not isinstance(without_improvement, int)
            or isinstance(without_improvement, bool)
            or without_improvement < 0
        ):
            raise ValueError(
                "epochs_without_improvement must be a non-negative integer"
            )

        if not isinstance(state["history"], list):
            raise ValueError("history must be a list")

        if len(state["history"]) != completed:
            raise ValueError("History length does not match completed_epochs")

        expected_metrics = {
            "epoch",
            "train_loss",
            "train_mse",
            "train_mae",
            "validation_loss",
            "validation_mse",
            "validation_mae",
            "learning_rate",
        }
        for index, record in enumerate(state["history"], start=1):
            if not isinstance(record, dict) or set(record) != expected_metrics:
                raise ValueError("History contains an invalid epoch record")
            if type(record["epoch"]) is not int or record["epoch"] != index:
                raise ValueError("History epoch sequence is invalid")
            for metric in expected_metrics - {"epoch"}:
                value = record[metric]
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                ):
                    raise ValueError(f"History metric {metric} must be finite")

        if without_improvement > completed:
            raise ValueError(
                "epochs_without_improvement cannot exceed completed_epochs"
            )

        if not isinstance(state["stopped"], bool):
            raise ValueError("stopped must be a boolean")

        best_loss = state["best_loss"]
        if (
            not isinstance(best_loss, (int, float))
            or isinstance(best_loss, bool)
            or not (math.isfinite(best_loss) or best_loss == float("inf"))
        ):
            raise ValueError(
                "best_loss must be finite or positive infinity"
            )

        best_state = state["best_state"]
        if best_state is not None and not isinstance(best_state, dict):
            raise ValueError("best_state must be a state dictionary or None")

        self.completed_epochs = completed
        self.history = deepcopy(state["history"])
        self.best_loss = float(best_loss)
        self.best_state = deepcopy(best_state)
        self.epochs_without_improvement = without_improvement
        self.stopped = state["stopped"]

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        epochs: int,
    ) -> list[dict[str, float]]:
        """Train until the total target epoch is reached.

        After resuming from epoch 2, fit(..., epochs=5) runs epochs 3-5.
        """
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        if epochs < self.completed_epochs:
            raise ValueError(
                "epochs cannot be smaller than the completed epoch count"
            )

        if self.stopped:
            return deepcopy(self.history)

        for epoch in range(self.completed_epochs + 1, epochs + 1):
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

            self.history.append(record)
            self.completed_epochs = epoch

            if validation_loss < self.best_loss - self.min_delta:
                self.best_loss = validation_loss
                self.epochs_without_improvement = 0
                if self.patience is not None:
                    self.best_state = deepcopy(self.model.state_dict())
            else:
                self.epochs_without_improvement += 1

            if (
                self.patience is not None
                and self.epochs_without_improvement >= self.patience
            ):
                self.stopped = True
                if self.best_state is not None:
                    self.model.load_state_dict(self.best_state)
                break

        return deepcopy(self.history)
