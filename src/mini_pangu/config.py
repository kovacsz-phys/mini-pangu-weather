"""Validated model, training, and experiment configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


def _positive_int(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _finite_number(value: Any, name: str, minimum: float = 0.0) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value < minimum
    ):
        raise ValueError(f"{name} must be finite and at least {minimum}")


def _triple(value: Any, name: str) -> tuple[int, int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three integers")

    result = tuple(value)
    for item in result:
        _positive_int(item, name)

    return result


def _atomic_json_save(payload: dict[str, Any], path: str | Path) -> None:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            text=True,
        )
        temporary_path = Path(temporary_name)

        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings matching MiniPanguForecastModel3D."""

    in_channels: int = 4
    out_channels: int = 4
    embedding_dim: int = 48
    patch_size: tuple[int, int, int] = (1, 4, 4)
    num_heads: int = 4
    depth: int = 4
    window_size: tuple[int, int, int] = (2, 4, 4)
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    use_relative_position_bias: bool = True
    alternate_shift: bool = True
    forecast_horizon_hours: int = 6

    def __post_init__(self) -> None:
        for name in (
            "in_channels",
            "out_channels",
            "embedding_dim",
            "num_heads",
            "depth",
            "forecast_horizon_hours",
        ):
            _positive_int(getattr(self, name), name)

        object.__setattr__(
            self, "patch_size", _triple(self.patch_size, "patch_size")
        )
        object.__setattr__(
            self, "window_size", _triple(self.window_size, "window_size")
        )

        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        _finite_number(self.mlp_ratio, "mlp_ratio")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be greater than zero")

        for name in ("dropout", "attention_dropout"):
            value = getattr(self, name)
            _finite_number(value, name)
            if value >= 1:
                raise ValueError(f"{name} must be smaller than one")

        for name in ("use_relative_position_bias", "alternate_shift"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")

    def build_model(self):
        """Construct the configured miniature 3D forecast model."""
        from .forecast_model_3d import MiniPanguForecastModel3D

        return MiniPanguForecastModel3D(**asdict(self))


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters and runtime settings."""

    epochs: int = 10
    batch_size: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 42
    patience: int | None = None
    min_delta: float = 0.0
    device: str = "auto"
    num_workers: int = 0

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size"):
            _positive_int(getattr(self, name), name)

        _finite_number(self.learning_rate, "learning_rate")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero")

        _finite_number(self.weight_decay, "weight_decay")

        if (
            not isinstance(self.seed, int)
            or isinstance(self.seed, bool)
            or self.seed < 0
        ):
            raise ValueError("seed must be a non-negative integer")

        if self.patience is not None:
            _positive_int(self.patience, "patience")

        _finite_number(self.min_delta, "min_delta")

        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("device must be auto, cpu, mps, or cuda")

        if (
            not isinstance(self.num_workers, int)
            or isinstance(self.num_workers, bool)
            or self.num_workers < 0
        ):
            raise ValueError("num_workers must be a non-negative integer")

    @property
    def trainer_device(self) -> str | None:
        """Return None when the trainer should select the device automatically."""
        return None if self.device == "auto" else self.device

    def build_optimizer(self, model):
        """Create the default AdamW optimizer for a model."""
        import torch

        return torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete serializable configuration for one experiment."""

    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.model, ModelConfig):
            raise TypeError("model must be a ModelConfig")
        if not isinstance(self.training, TrainingConfig):
            raise TypeError("training must be a TrainingConfig")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": asdict(self.model),
            "training": asdict(self.training),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExperimentConfig:
        if not isinstance(payload, dict) or set(payload) != {"model", "training"}:
            raise ValueError("Experiment configuration has an invalid structure")

        if not isinstance(payload["model"], dict):
            raise ValueError("model configuration must be an object")
        if not isinstance(payload["training"], dict):
            raise ValueError("training configuration must be an object")

        model_fields = set(ModelConfig.__dataclass_fields__)
        training_fields = set(TrainingConfig.__dataclass_fields__)

        if set(payload["model"]) != model_fields:
            raise ValueError("model configuration fields do not match")
        if set(payload["training"]) != training_fields:
            raise ValueError("training configuration fields do not match")

        model_values = dict(payload["model"])
        training_values = dict(payload["training"])

        for name in ("patch_size", "window_size"):
            value = model_values[name]
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{name} must be an array")
            model_values[name] = tuple(value)

        return cls(
            model=ModelConfig(**model_values),
            training=TrainingConfig(**training_values),
        )

    def save_json(self, path: str | Path) -> None:
        _atomic_json_save(self.to_dict(), path)

    @classmethod
    def load_json(cls, path: str | Path) -> ExperimentConfig:
        with Path(path).expanduser().open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        return cls.from_dict(payload)
