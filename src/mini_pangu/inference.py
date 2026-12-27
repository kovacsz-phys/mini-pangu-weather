"""Portable inference checkpoints and hierarchical model reconstruction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping

import torch

from .checkpoint import (
    load_inference_checkpoint,
    save_inference_checkpoint,
)
from .config import ModelConfig
from .forecast_model_3d import MiniPanguForecastModel3D
from .hierarchical_rollout import (
    HierarchicalForecast,
    hierarchical_forecast,
)
from .normalization import AtmosphericNormalization


INFERENCE_SCHEMA_VERSION = 1
INFERENCE_METADATA_KEY = "mini_pangu_inference"


def _coordinate(
    values: torch.Tensor,
    name: str,
) -> torch.Tensor:
    try:
        result = torch.as_tensor(values, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as error:
        raise TypeError(f"{name} must be convertible to a tensor") from error

    if result.ndim != 1 or result.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector")

    if not torch.isfinite(result).all().item():
        raise ValueError(f"{name} must contain only finite values")

    if name == "pressure_hpa" and not torch.all(result > 0).item():
        raise ValueError("pressure_hpa values must be strictly positive")

    if name == "latitude_deg" and not torch.all(
        (-90.0 <= result) & (result <= 90.0)
    ).item():
        raise ValueError("latitude_deg values must be within [-90, 90]")

    if name == "longitude_deg" and not torch.all(
        (0.0 <= result) & (result < 360.0)
    ).item():
        raise ValueError("longitude_deg values must be within [0, 360)")

    return result.detach().cpu().contiguous()


def _validate_model_configuration(
    model: MiniPanguForecastModel3D,
    normalization: AtmosphericNormalization,
    config: ModelConfig,
    pressure: torch.Tensor,
    latitude: torch.Tensor,
    longitude: torch.Tensor,
) -> None:
    if not isinstance(model, MiniPanguForecastModel3D):
        raise TypeError("model must be a MiniPanguForecastModel3D")

    if not isinstance(normalization, AtmosphericNormalization):
        raise TypeError(
            "normalization must be an AtmosphericNormalization"
        )

    if not isinstance(config, ModelConfig):
        raise TypeError("model_config must be a ModelConfig")

    if not normalization.fitted.item():
        raise ValueError("Normalization statistics must be finalized")

    if config.in_channels != config.out_channels:
        raise ValueError(
            "Hierarchical inference requires equal input and output channels"
        )

    if model.in_channels != config.in_channels:
        raise ValueError("Model input channels do not match ModelConfig")

    if model.out_channels != config.out_channels:
        raise ValueError("Model output channels do not match ModelConfig")

    if model.embedding_dim != config.embedding_dim:
        raise ValueError("Model embedding dimension does not match ModelConfig")

    if model.patch_size != config.patch_size:
        raise ValueError("Model patch size does not match ModelConfig")

    if model.forecast_horizon_hours != config.forecast_horizon_hours:
        raise ValueError("Model forecast horizon does not match ModelConfig")

    if normalization.num_channels != config.in_channels:
        raise ValueError("Normalization channels do not match ModelConfig")

    if normalization.num_levels != pressure.numel():
        raise ValueError(
            "Normalization pressure levels do not match pressure coordinates"
        )

    if latitude.numel() == 0 or longitude.numel() == 0:
        raise ValueError("Latitude and longitude coordinates cannot be empty")


def export_inference_checkpoint(
    path: str | Path,
    model: MiniPanguForecastModel3D,
    normalization: AtmosphericNormalization,
    model_config: ModelConfig,
    pressure_hpa: torch.Tensor,
    latitude_deg: torch.Tensor,
    longitude_deg: torch.Tensor,
    metadata: dict | None = None,
) -> None:
    """Export model weights, normalization, architecture, and grid metadata.

    The resulting file can reconstruct a model without the original
    training experiment directory.
    """
    pressure = _coordinate(pressure_hpa, "pressure_hpa")
    latitude = _coordinate(latitude_deg, "latitude_deg")
    longitude = _coordinate(longitude_deg, "longitude_deg")

    _validate_model_configuration(
        model,
        normalization,
        model_config,
        pressure,
        latitude,
        longitude,
    )

    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary or None")

    user_metadata = metadata or {}

    try:
        # Ensure metadata is portable and cannot contain NaN or Infinity.
        user_metadata = json.loads(
            json.dumps(user_metadata, allow_nan=False)
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "metadata must contain finite JSON-compatible values"
        ) from error

    inference_metadata = {
        "schema_version": INFERENCE_SCHEMA_VERSION,
        "model_config": asdict(model_config),
        "normalization_eps": normalization.eps,
        "pressure_hpa": pressure.tolist(),
        "latitude_deg": latitude.tolist(),
        "longitude_deg": longitude.tolist(),
    }

    save_inference_checkpoint(
        path,
        model,
        normalization,
        metadata={
            INFERENCE_METADATA_KEY: inference_metadata,
            "user_metadata": user_metadata,
        },
    )


@dataclass(frozen=True)
class InferenceBundle:
    """Reconstructed models and their shared atmospheric grid."""

    models: dict[int, tuple[MiniPanguForecastModel3D, AtmosphericNormalization]]
    model_configs: dict[int, ModelConfig]
    pressure_hpa: torch.Tensor
    latitude_deg: torch.Tensor
    longitude_deg: torch.Tensor
    metadata: dict[int, dict]

    def forecast(
        self,
        initial_state: torch.Tensor,
        forecast_hours: int,
    ) -> HierarchicalForecast:
        """Run a hierarchical forecast using the bundle's shared grid."""
        if not isinstance(initial_state, torch.Tensor):
            raise TypeError("initial_state must be a torch.Tensor")

        if initial_state.ndim != 5:
            raise ValueError(
                "initial_state must have shape [B, C, Z, H, W]"
            )

        expected_levels = self.pressure_hpa.numel()
        if initial_state.shape[2] != expected_levels:
            raise ValueError(
                f"Initial state pressure levels {initial_state.shape[2]} "
                f"do not match checkpoint pressure levels {expected_levels}"
            )

        expected_grid = (
            self.latitude_deg.numel(),
            self.longitude_deg.numel(),
        )

        if tuple(initial_state.shape[-2:]) != expected_grid:
            raise ValueError(
                f"Initial state grid {tuple(initial_state.shape[-2:])} "
                f"does not match checkpoint grid {expected_grid}"
            )

        first_model = next(iter(self.models.values()))[0]
        try:
            model_device = next(first_model.parameters()).device
        except StopIteration:
            model_device = initial_state.device

        initial_state = initial_state.to(model_device)

        return hierarchical_forecast(
            models=self.models,
            initial_state=initial_state,
            pressure_hpa=self.pressure_hpa.to(model_device),
            latitude_deg=self.latitude_deg.to(model_device),
            longitude_deg=self.longitude_deg.to(model_device),
            forecast_hours=forecast_hours,
        )


def _read_model_config(payload: object, horizon: int) -> ModelConfig:
    if not isinstance(payload, dict):
        raise ValueError("Inference checkpoint model_config must be an object")

    expected_fields = set(ModelConfig.__dataclass_fields__)
    if set(payload) != expected_fields:
        raise ValueError(
            "Inference checkpoint model configuration fields do not match"
        )

    values = dict(payload)

    for name in ("patch_size", "window_size"):
        if name not in values or not isinstance(values[name], (list, tuple)):
            raise ValueError(f"Invalid model configuration field: {name}")
        values[name] = tuple(values[name])

    try:
        config = ModelConfig(**values)
    except (TypeError, ValueError) as error:
        raise ValueError("Inference checkpoint ModelConfig is invalid") from error

    if config.forecast_horizon_hours != horizon:
        raise ValueError(
            f"Checkpoint registered as {horizon} hours contains a "
            f"{config.forecast_horizon_hours}-hour model"
        )

    return config


def _read_inference_metadata(payload: object, horizon: int) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Inference checkpoint must contain a dictionary")

    required = {"version", "model", "normalization", "metadata"}

    if set(payload) != required:
        raise ValueError("Inference checkpoint has an invalid structure")

    metadata = payload["metadata"]

    if not isinstance(metadata, dict):
        raise ValueError("Inference checkpoint metadata is invalid")

    inference = metadata.get(INFERENCE_METADATA_KEY)

    if not isinstance(inference, dict):
        raise ValueError("Checkpoint does not contain miniature Pangu metadata")

    expected = {
        "schema_version",
        "model_config",
        "normalization_eps",
        "pressure_hpa",
        "latitude_deg",
        "longitude_deg",
    }

    if set(inference) != expected:
        raise ValueError("Miniature Pangu inference metadata is invalid")

    if (
        type(inference["schema_version"]) is not int
        or inference["schema_version"] != INFERENCE_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported miniature Pangu inference schema")

    config = _read_model_config(inference["model_config"], horizon)

    eps = inference["normalization_eps"]

    if (
        not isinstance(eps, (int, float))
        or isinstance(eps, bool)
        or not torch.isfinite(torch.tensor(float(eps))).item()
        or eps <= 0
    ):
        raise ValueError("Checkpoint normalization_eps is invalid")

    user_metadata = metadata.get("user_metadata", {})
    if not isinstance(user_metadata, dict):
        raise ValueError("Inference checkpoint user_metadata must be an object")

    return {
        "config": config,
        "eps": float(eps),
        "pressure": _coordinate(inference["pressure_hpa"], "pressure_hpa"),
        "latitude": _coordinate(inference["latitude_deg"], "latitude_deg"),
        "longitude": _coordinate(inference["longitude_deg"], "longitude_deg"),
        "user_metadata": user_metadata,
    }


def load_hierarchical_checkpoints(
    checkpoints: Mapping[int, str | Path],
    device: str | torch.device = "cpu",
) -> InferenceBundle:
    """Reconstruct and validate a collection of horizon-specific checkpoints.

    All checkpoints must use identical pressure, latitude, and longitude
    coordinates. Each checkpoint retains its own model and normalization.
    """
    if not isinstance(checkpoints, Mapping) or not checkpoints:
        raise ValueError("checkpoints must be a non-empty horizon-to-path mapping")

    validated_paths = {}

    for horizon, path in checkpoints.items():
        if (
            not isinstance(horizon, int)
            or isinstance(horizon, bool)
            or horizon <= 0
        ):
            raise ValueError("Checkpoint horizons must be positive integers")

        validated_paths[horizon] = Path(path).expanduser()

    target_device = torch.device(device)

    models = {}
    configs = {}
    metadata_by_horizon = {}

    reference_pressure = None
    reference_latitude = None
    reference_longitude = None

    for horizon in sorted(validated_paths):
        path = validated_paths[horizon]

        if not path.is_file():
            raise FileNotFoundError(f"Inference checkpoint not found: {path}")

        # Read metadata first to reconstruct the correct architecture.
        # Only load checkpoint files from trusted sources.
        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        details = _read_inference_metadata(payload, horizon)
        config = details["config"]

        pressure = details["pressure"]
        latitude = details["latitude"]
        longitude = details["longitude"]

        if reference_pressure is None:
            reference_pressure = pressure
            reference_latitude = latitude
            reference_longitude = longitude
        else:
            if not torch.equal(reference_pressure, pressure):
                raise ValueError(
                    f"Pressure coordinates differ in the {horizon}-hour checkpoint"
                )

            if not torch.equal(reference_latitude, latitude):
                raise ValueError(
                    f"Latitude coordinates differ in the {horizon}-hour checkpoint"
                )

            if not torch.equal(reference_longitude, longitude):
                raise ValueError(
                    f"Longitude coordinates differ in the {horizon}-hour checkpoint"
                )

        if config.in_channels != config.out_channels:
            raise ValueError(
                f"The {horizon}-hour model has incompatible input/output channels"
            )

        if config.in_channels <= 0 or config.in_channels != config.out_channels:
            raise ValueError("Invalid hierarchical model channel configuration")

        if config.forecast_horizon_hours != horizon:
            raise ValueError("Checkpoint horizon does not match its registry key")

        model = config.build_model().to(target_device)

        normalization = AtmosphericNormalization(
            num_channels=config.in_channels,
            num_levels=pressure.numel(),
            eps=details["eps"],
        ).to(target_device)

        loaded_metadata = load_inference_checkpoint(
            path,
            model,
            normalization,
            map_location=target_device,
        )

        if not normalization.fitted.item():
            raise ValueError(
                f"The {horizon}-hour checkpoint contains unfitted normalization"
            )

        models[horizon] = (model, normalization)
        configs[horizon] = config
        metadata_by_horizon[horizon] = loaded_metadata

    return InferenceBundle(
        models=models,
        model_configs=configs,
        pressure_hpa=reference_pressure,
        latitude_deg=reference_latitude,
        longitude_deg=reference_longitude,
        metadata=metadata_by_horizon,
    )
