"""Atomic checkpointing and reproducible training resumption."""

from __future__ import annotations

import copy
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .normalization import AtmosphericNormalization
from .trainer import ForecastTrainer


CHECKPOINT_VERSION = 1


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, CPU, CUDA, and MPS random-number states."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "torch_mps": (
            torch.mps.get_rng_state()
            if torch.backends.mps.is_available()
            else None
        ),
    }
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore random-number-generator states from a checkpoint."""
    required = {
        "python",
        "numpy",
        "torch_cpu",
        "torch_cuda",
        "torch_mps",
    }

    if not isinstance(state, dict) or set(state) != required:
        raise ValueError("RNG state has an invalid structure")

    _validate_rng_state(state)

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())

    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["torch_cuda"]])

    if state["torch_mps"] is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["torch_mps"].cpu())


def _validate_rng_state(state: dict[str, Any]) -> None:
    required = {
        "python",
        "numpy",
        "torch_cpu",
        "torch_cuda",
        "torch_mps",
    }
    if not isinstance(state, dict) or set(state) != required:
        raise ValueError("RNG state has an invalid structure")

    try:
        random.Random().setstate(state["python"])
        np.random.RandomState().set_state(state["numpy"])

        cpu_generator = torch.Generator(device="cpu")
        cpu_generator.set_state(state["torch_cpu"].cpu())

        cuda_states = state["torch_cuda"]
        if cuda_states is not None:
            if not isinstance(cuda_states, (list, tuple)) or any(
                not isinstance(item, torch.Tensor)
                or item.dtype != torch.uint8
                or item.ndim != 1
                or item.numel() == 0
                for item in cuda_states
            ):
                raise ValueError("CUDA RNG state is invalid")
            if torch.cuda.is_available():
                if len(cuda_states) != torch.cuda.device_count():
                    raise ValueError("CUDA RNG device count does not match")
                for index, item in enumerate(cuda_states):
                    torch.Generator(device=f"cuda:{index}").set_state(
                        item.cpu()
                    )

        mps_state = state["torch_mps"]
        if mps_state is not None:
            if (
                not isinstance(mps_state, torch.Tensor)
                or mps_state.dtype != torch.uint8
                or mps_state.ndim != 1
                or mps_state.numel() == 0
            ):
                raise ValueError("MPS RNG state is invalid")
            if torch.backends.mps.is_available():
                torch.Generator(device="mps").set_state(mps_state.cpu())

    except (TypeError, ValueError, RuntimeError, AttributeError) as error:
        raise ValueError("RNG state is invalid") from error


def _validate_checkpoint_restore(
    payload: dict[str, Any],
    trainer: ForecastTrainer,
    train_loader: DataLoader | None,
    validation_loader: DataLoader | None,
) -> None:
    if not isinstance(payload["metadata"], dict):
        raise ValueError("Checkpoint metadata is invalid")

    if not isinstance(payload["model"], dict):
        raise ValueError("Checkpoint model state is invalid")

    if not isinstance(payload["normalization"], dict):
        raise ValueError("Checkpoint normalization state is invalid")

    if not isinstance(payload["optimizer"], dict):
        raise ValueError("Checkpoint optimizer state is invalid")

    if payload["scheduler"] is not None and not isinstance(
        payload["scheduler"], dict
    ):
        raise ValueError("Checkpoint scheduler state is invalid")

    model_copy = copy.deepcopy(trainer.model)
    model_copy.load_state_dict(payload["model"], strict=True)

    normalization_copy = copy.deepcopy(trainer.normalization)
    normalization_copy.load_state_dict(
        payload["normalization"],
        strict=True,
    )
    if not normalization_copy.fitted.item():
        raise ValueError("Checkpoint contains unfitted normalization")

    optimizer_copy = copy.deepcopy(trainer.optimizer)
    optimizer_copy.load_state_dict(payload["optimizer"])

    if trainer.scheduler is not None:
        scheduler_copy = copy.deepcopy(trainer.scheduler)
        scheduler_copy.load_state_dict(payload["scheduler"])

    trainer_copy = copy.deepcopy(trainer)
    trainer_copy.load_training_state_dict(payload["training"])

    best_state = payload["training"].get("best_state")
    if best_state is not None:
        model_copy.load_state_dict(best_state, strict=True)

    _validate_loader_states(
        payload["loader_generators"],
        train_loader,
        validation_loader,
    )
    _validate_rng_state(payload["rng"])


def _loader_generators(loader: DataLoader | None) -> dict[str, torch.Generator]:
    if loader is None:
        return {}

    generators = {}

    loader_generator = getattr(loader, "generator", None)
    sampler_generator = getattr(
        getattr(loader, "sampler", None),
        "generator",
        None,
    )

    if loader_generator is not None:
        generators["loader"] = loader_generator

    if sampler_generator is not None:
        generators["sampler"] = sampler_generator

    return generators


def _capture_loader_states(
    train_loader: DataLoader | None,
    validation_loader: DataLoader | None,
) -> dict[str, dict[str, torch.Tensor]]:
    result = {}

    for name, loader in (
        ("train", train_loader),
        ("validation", validation_loader),
    ):
        result[name] = {
            key: generator.get_state().clone()
            for key, generator in _loader_generators(loader).items()
        }

    return result


def _validate_loader_states(
    states: dict,
    train_loader: DataLoader | None,
    validation_loader: DataLoader | None,
) -> None:
    if not isinstance(states, dict) or set(states) != {"train", "validation"}:
        raise ValueError("DataLoader generator state has an invalid structure")

    for name, loader in (
        ("train", train_loader),
        ("validation", validation_loader),
    ):
        saved = states[name]

        if not isinstance(saved, dict):
            raise ValueError(f"{name} DataLoader generator state is invalid")

        if any(not isinstance(value, torch.Tensor) for value in saved.values()):
            raise ValueError(f"{name} DataLoader generator states must be tensors")

        available = _loader_generators(loader)

        if set(saved) != set(available):
            if saved or available:
                raise ValueError(
                    f"{name} DataLoader generator configuration "
                    "does not match the checkpoint"
                )

        for key, generator in available.items():
            try:
                candidate = torch.Generator(device=generator.device)
                candidate.set_state(saved[key].cpu())
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(
                    f"{name} DataLoader generator state is invalid"
                ) from error


def _restore_loader_states(
    states: dict,
    train_loader: DataLoader | None,
    validation_loader: DataLoader | None,
) -> None:
    _validate_loader_states(states, train_loader, validation_loader)

    for name, loader in (
        ("train", train_loader),
        ("validation", validation_loader),
    ):
        saved = states[name]
        available = _loader_generators(loader)

        for key, generator in available.items():
            generator.set_state(saved[key].cpu())


def _atomic_torch_save(payload: dict, path: str | Path) -> None:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)

        torch.save(payload, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def save_checkpoint(
    path: str | Path,
    trainer: ForecastTrainer,
    train_loader: DataLoader | None = None,
    validation_loader: DataLoader | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a complete training checkpoint atomically.

    Checkpoints contain Python/NumPy/PyTorch RNG states and DataLoader
    generator states when dedicated generators are configured.
    Only load checkpoints that you trust.
    """
    if not isinstance(trainer, ForecastTrainer):
        raise TypeError("trainer must be a ForecastTrainer")

    if not trainer.normalization.fitted.item():
        raise ValueError("Cannot checkpoint unfitted normalization")

    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary or None")

    payload = {
        "version": CHECKPOINT_VERSION,
        "model": trainer.model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "scheduler": (
            trainer.scheduler.state_dict()
            if trainer.scheduler is not None
            else None
        ),
        "normalization": trainer.normalization.state_dict(),
        "training": trainer.training_state_dict(),
        "rng": capture_rng_state(),
        "loader_generators": _capture_loader_states(
            train_loader,
            validation_loader,
        ),
        "metadata": metadata or {},
    }

    _atomic_torch_save(payload, path)


def load_checkpoint_normalization(
    path: str | Path,
    normalization: AtmosphericNormalization,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore fitted normalization before constructing a ForecastTrainer.

    This permits resuming without rereading the training split to refit
    normalization. Only load checkpoint files that you trust.
    """
    if not isinstance(normalization, AtmosphericNormalization):
        raise TypeError(
            "normalization must be an AtmosphericNormalization instance"
        )

    payload = torch.load(
        Path(path).expanduser(),
        map_location=map_location,
        weights_only=False,
    )

    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a dictionary")

    if (
        type(payload.get("version")) is not int
        or payload["version"] != CHECKPOINT_VERSION
    ):
        raise ValueError("Unsupported checkpoint version")

    required = {
        "version",
        "model",
        "optimizer",
        "scheduler",
        "normalization",
        "training",
        "rng",
        "loader_generators",
        "metadata",
    }
    if set(payload) != required:
        raise ValueError("Checkpoint has an invalid structure")

    if not isinstance(payload["metadata"], dict):
        raise ValueError("Checkpoint metadata is invalid")

    state = payload["normalization"]
    if not isinstance(state, dict):
        raise ValueError("Checkpoint normalization state is invalid")

    candidate = copy.deepcopy(normalization)
    candidate.load_state_dict(state, strict=True)
    if not candidate.fitted.item():
        raise ValueError("Checkpoint contains unfitted normalization")

    normalization.load_state_dict(state, strict=True)

    if not normalization.fitted.item():
        raise ValueError("Checkpoint contains unfitted normalization")

    return payload["metadata"]


def load_checkpoint(
    path: str | Path,
    trainer: ForecastTrainer,
    train_loader: DataLoader | None = None,
    validation_loader: DataLoader | None = None,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Restore a complete training checkpoint into an existing trainer.

    The model, optimizer, normalization, scheduler configuration, and
    DataLoader generator configuration must match the saved run.
    Only load checkpoint files that you trust.
    """
    if not isinstance(trainer, ForecastTrainer):
        raise TypeError("trainer must be a ForecastTrainer")

    location = map_location if map_location is not None else trainer.device

    payload = torch.load(
        Path(path).expanduser(),
        map_location=location,
        weights_only=False,
    )

    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a dictionary")

    if (
        type(payload.get("version")) is not int
        or payload["version"] != CHECKPOINT_VERSION
    ):
        raise ValueError("Unsupported checkpoint version")

    required = {
        "version",
        "model",
        "optimizer",
        "scheduler",
        "normalization",
        "training",
        "rng",
        "loader_generators",
        "metadata",
    }

    if set(payload) != required:
        raise ValueError("Checkpoint has an invalid structure")

    if (payload["scheduler"] is None) != (trainer.scheduler is None):
        raise ValueError("Scheduler configuration does not match checkpoint")

    _validate_checkpoint_restore(
        payload,
        trainer,
        train_loader,
        validation_loader,
    )

    trainer.model.load_state_dict(payload["model"], strict=True)
    trainer.normalization.load_state_dict(
        payload["normalization"],
        strict=True,
    )
    trainer.optimizer.load_state_dict(payload["optimizer"])

    if trainer.scheduler is not None:
        trainer.scheduler.load_state_dict(payload["scheduler"])

    trainer.load_training_state_dict(payload["training"])

    _restore_loader_states(
        payload["loader_generators"],
        train_loader,
        validation_loader,
    )

    restore_rng_state(payload["rng"])

    return payload["metadata"]


def save_inference_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    normalization: AtmosphericNormalization,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save model weights and normalization statistics for inference."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    if not isinstance(normalization, AtmosphericNormalization):
        raise TypeError(
            "normalization must be an AtmosphericNormalization instance"
        )

    if not normalization.fitted.item():
        raise ValueError("Normalization statistics must be finalized")

    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary or None")

    payload = {
        "version": CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "normalization": normalization.state_dict(),
        "metadata": metadata or {},
    }

    _atomic_torch_save(payload, path)


def load_inference_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    normalization: AtmosphericNormalization,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load model weights and normalization statistics for inference."""
    payload = torch.load(
        Path(path).expanduser(),
        map_location=map_location,
        weights_only=False,
    )

    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a dictionary")

    if (
        type(payload.get("version")) is not int
        or payload["version"] != CHECKPOINT_VERSION
    ):
        raise ValueError("Unsupported checkpoint version")

    required = {"version", "model", "normalization", "metadata"}
    if set(payload) != required:
        raise ValueError("Inference checkpoint has an invalid structure")

    if not isinstance(payload["metadata"], dict):
        raise ValueError("Inference checkpoint metadata is invalid")

    model.load_state_dict(payload["model"], strict=True)
    normalization.load_state_dict(payload["normalization"], strict=True)

    return payload["metadata"]
