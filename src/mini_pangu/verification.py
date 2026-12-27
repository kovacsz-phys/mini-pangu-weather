"""Portable forecast artifacts and timestamp-aligned verification metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import tempfile
from typing import Sequence

import torch

from .hierarchical_rollout import HierarchicalForecast


FORECAST_ARTIFACT_VERSION = 1


def _validate_timestamp(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")

    return value


def _coordinate(
    values: torch.Tensor,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_exclusive: float | None = None,
    maximum_exclusive: float | None = None,
) -> torch.Tensor:
    try:
        result = torch.as_tensor(values, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as error:
        raise TypeError(f"{name} must be convertible to a tensor") from error

    if result.ndim != 1 or result.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector")

    if not torch.isfinite(result).all().item():
        raise ValueError(f"{name} must contain only finite values")

    if minimum is not None and (result < minimum).any().item():
        raise ValueError(f"{name} contains values below {minimum}")

    if maximum is not None and (result > maximum).any().item():
        raise ValueError(f"{name} contains values above {maximum}")

    if minimum_exclusive is not None and (result <= minimum_exclusive).any().item():
        raise ValueError(f"{name} must contain values strictly above {minimum_exclusive}")

    if maximum_exclusive is not None and (result >= maximum_exclusive).any().item():
        raise ValueError(f"{name} must contain values strictly below {maximum_exclusive}")

    return result.detach().cpu().contiguous()


def _json_metadata(metadata: dict | None) -> dict:
    if metadata is None:
        return {}

    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary or None")

    try:
        return json.loads(json.dumps(metadata, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(
            "metadata must contain finite JSON-compatible values"
        ) from error


@dataclass(frozen=True)
class ForecastArtifact:
    """A saved physical forecast and its geographic/time coordinates."""

    forecast: HierarchicalForecast
    initial_timestamp: datetime
    pressure_hpa: torch.Tensor
    latitude_deg: torch.Tensor
    longitude_deg: torch.Tensor
    metadata: dict

    def __post_init__(self):
        _validate_timestamp(self.initial_timestamp, "initial_timestamp")

        if not isinstance(self.forecast, HierarchicalForecast):
            raise TypeError("forecast must be a HierarchicalForecast")

        predictions = self.forecast.forecasts

        if not predictions.is_floating_point():
            raise TypeError("Forecast predictions must be floating-point")

        if any(size == 0 for size in predictions.shape):
            raise ValueError("Forecast dimensions must be non-zero")

        if not torch.isfinite(predictions).all().item():
            raise ValueError("Forecast predictions contain non-finite values")

        pressure = _coordinate(
            self.pressure_hpa, "pressure_hpa", minimum_exclusive=0.0
        )
        latitude = _coordinate(
            self.latitude_deg,
            "latitude_deg",
            minimum=-90.0,
            maximum=90.0,
        )
        longitude = _coordinate(
            self.longitude_deg, "longitude_deg",
            minimum=0.0, maximum_exclusive=360.0,
        )

        if pressure.numel() != predictions.shape[3]:
            raise ValueError("Pressure coordinate count does not match forecast")

        if latitude.numel() != predictions.shape[4]:
            raise ValueError("Latitude coordinate count does not match forecast")

        if longitude.numel() != predictions.shape[5]:
            raise ValueError("Longitude coordinate count does not match forecast")

        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary")

        object.__setattr__(self, "pressure_hpa", pressure)
        object.__setattr__(self, "latitude_deg", latitude)
        object.__setattr__(self, "longitude_deg", longitude)
        object.__setattr__(self, "metadata", _json_metadata(self.metadata))

    @property
    def valid_times(self) -> tuple[datetime, ...]:
        """Return the exact valid timestamp for every forecast lead."""
        return tuple(
            self.initial_timestamp + timedelta(hours=hours)
            for hours in self.forecast.lead_times_hours
        )


def save_forecast_artifact(
    path: str | Path,
    forecast: HierarchicalForecast,
    initial_timestamp: datetime,
    pressure_hpa: torch.Tensor,
    latitude_deg: torch.Tensor,
    longitude_deg: torch.Tensor,
    metadata: dict | None = None,
) -> None:
    """Atomically save a forecast and its complete time/grid metadata."""
    artifact = ForecastArtifact(
        forecast=forecast,
        initial_timestamp=initial_timestamp,
        pressure_hpa=pressure_hpa,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        metadata=_json_metadata(metadata),
    )

    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "version": FORECAST_ARTIFACT_VERSION,
        "forecasts": artifact.forecast.forecasts.detach().cpu(),
        "lead_times_hours": artifact.forecast.lead_times_hours,
        "initial_timestamp": artifact.initial_timestamp.isoformat(),
        "pressure_hpa": artifact.pressure_hpa,
        "latitude_deg": artifact.latitude_deg,
        "longitude_deg": artifact.longitude_deg,
        "metadata": artifact.metadata,
    }

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, destination)
        temporary_path = None

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_forecast_artifact(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> ForecastArtifact:
    """Load and validate a previously saved forecast artifact.

    Only load files from trusted sources because PyTorch checkpoint
    deserialization can execute Python pickle payloads.
    """
    source = Path(path).expanduser()

    payload = torch.load(
        source,
        map_location=map_location,
        weights_only=False,
    )

    required = {
        "version",
        "forecasts",
        "lead_times_hours",
        "initial_timestamp",
        "pressure_hpa",
        "latitude_deg",
        "longitude_deg",
        "metadata",
    }

    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("Forecast artifact has an invalid structure")

    if type(payload["version"]) is not int or payload["version"] != FORECAST_ARTIFACT_VERSION:
        raise ValueError("Unsupported forecast artifact version")

    if not isinstance(payload["initial_timestamp"], str):
        raise ValueError("Forecast artifact timestamp is invalid")

    try:
        initial_timestamp = datetime.fromisoformat(
            payload["initial_timestamp"]
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Forecast artifact timestamp is invalid") from error

    if not isinstance(payload["forecasts"], torch.Tensor):
        raise ValueError("Forecast artifact predictions must be a tensor")

    if not isinstance(payload["lead_times_hours"], (tuple, list)):
        raise ValueError("Forecast artifact lead times must be a sequence")

    try:
        forecast = HierarchicalForecast(
            forecasts=payload["forecasts"],
            lead_times_hours=tuple(payload["lead_times_hours"]),
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Forecast artifact predictions or lead times are invalid") from error

    return ForecastArtifact(
        forecast=forecast,
        initial_timestamp=initial_timestamp,
        pressure_hpa=payload["pressure_hpa"],
        latitude_deg=payload["latitude_deg"],
        longitude_deg=payload["longitude_deg"],
        metadata=payload["metadata"],
    )


@dataclass(frozen=True)
class ForecastVerification:
    """Latitude-weighted verification metrics.

    rmse and mae have shape [N, C, Z], where N is the number of
    forecast lead times, C is the atmospheric variable count, and Z
    is the pressure-level count.
    """

    rmse: torch.Tensor
    mae: torch.Tensor
    lead_times_hours: tuple[int, ...]
    valid_times: tuple[datetime, ...]

    def __post_init__(self):
        if not isinstance(self.rmse, torch.Tensor):
            raise TypeError("rmse must be a tensor")

        if not isinstance(self.mae, torch.Tensor):
            raise TypeError("mae must be a tensor")

        if self.rmse.ndim != 3 or self.mae.ndim != 3:
            raise ValueError("Verification metrics must have shape [N, C, Z]")

        if any(size == 0 for size in self.rmse.shape):
            raise ValueError("Verification metric dimensions must be non-zero")

        if not self.rmse.is_floating_point():
            raise TypeError("rmse must be floating-point")

        if not self.mae.is_floating_point():
            raise TypeError("mae must be floating-point")

        if self.rmse.shape != self.mae.shape:
            raise ValueError("RMSE and MAE shapes must match")

        if not isinstance(self.lead_times_hours, (tuple, list)):
            raise TypeError("lead_times_hours must be a sequence")
        lead_times = tuple(self.lead_times_hours)
        if not lead_times or any(type(x) is not int or x <= 0 for x in lead_times):
            raise ValueError("Lead times must be positive integers")
        if tuple(sorted(set(lead_times))) != lead_times:
            raise ValueError("Lead times must be strictly increasing")
        if self.rmse.shape[0] != len(lead_times):
            raise ValueError("Metric count does not match lead times")
        if not isinstance(self.valid_times, (tuple, list)):
            raise TypeError("valid_times must be a sequence")
        valid_times = tuple(
            _validate_timestamp(value, "valid timestamp")
            for value in self.valid_times
        )
        if len(valid_times) != len(lead_times):
            raise ValueError("Valid timestamp count does not match lead times")

        if not torch.isfinite(self.rmse).all().item():
            raise ValueError("RMSE contains non-finite values")

        if not torch.isfinite(self.mae).all().item():
            raise ValueError("MAE contains non-finite values")

        if (self.rmse < 0).any().item():
            raise ValueError("RMSE must be non-negative")
        if (self.mae < 0).any().item():
            raise ValueError("MAE must be non-negative")

        object.__setattr__(self, "lead_times_hours", lead_times)
        object.__setattr__(self, "valid_times", valid_times)


def verify_forecast(
    artifact: ForecastArtifact,
    observations: torch.Tensor,
    observation_timestamps: Sequence[datetime],
    latitude_deg: torch.Tensor,
    pressure_hpa: torch.Tensor,
    longitude_deg: torch.Tensor,
) -> ForecastVerification:
    """Compare forecasts against observations at exact valid timestamps.

    Args:
        artifact:
            Forecast artifact containing physical predictions.
        observations:
            Physical ERA5 fields with shape [N, B, C, Z, H, W].
            N must equal the number of forecast lead times.
        observation_timestamps:
            Timestamp for each observation slice. These must exactly
            equal the forecast's valid timestamps in the same order.
        latitude_deg:
            Latitude coordinates for the observation grid.
        pressure_hpa:
            Pressure-level coordinates for the observation grid.
        longitude_deg:
            Longitude coordinates for the observation grid.

    Returns:
        Latitude-weighted RMSE and MAE, each shaped [N, C, Z].

    Latitude weighting uses cos(latitude). Longitude and batch dimensions
    are averaged uniformly. Channel and pressure-level dimensions are
    retained independently.
    """
    if not isinstance(artifact, ForecastArtifact):
        raise TypeError("artifact must be a ForecastArtifact")

    if not isinstance(observations, torch.Tensor):
        raise TypeError("observations must be a torch.Tensor")

    if observations.ndim != 6:
        raise ValueError(
            "observations must have shape [N, B, C, Z, H, W]"
        )
    if any(size == 0 for size in observations.shape):
        raise ValueError("Observation dimensions must be non-zero")

    if not observations.is_floating_point():
        raise TypeError("observations must be floating-point")

    if not torch.isfinite(observations).all().item():
        raise ValueError("Observations contain non-finite values")

    if not isinstance(observation_timestamps, Sequence):
        raise TypeError("observation_timestamps must be a sequence")

    expected_times = artifact.valid_times

    try:
        supplied_times = tuple(
            _validate_timestamp(value, "observation timestamp")
            for value in observation_timestamps
        )
    except TypeError:
        raise
    except Exception as error:
        raise ValueError("Invalid observation timestamps") from error

    if supplied_times != expected_times:
        raise ValueError(
            "Observation timestamps must exactly match forecast valid times "
            "in the same order"
        )

    predictions = artifact.forecast.forecasts

    expected_shape = (
        predictions.shape[1],
        predictions.shape[0],
        predictions.shape[2],
        predictions.shape[3],
        predictions.shape[4],
        predictions.shape[5],
    )

    if tuple(observations.shape) != expected_shape:
        raise ValueError(
            f"Observation shape {tuple(observations.shape)} does not match "
            f"expected {expected_shape}"
        )

    latitude = _coordinate(
        latitude_deg,
        "latitude_deg",
        minimum=-90.0,
        maximum=90.0,
    )

    if not torch.equal(latitude, artifact.latitude_deg):
        raise ValueError(
            "Observation latitude coordinates do not match forecast coordinates"
        )

    pressure = _coordinate(
        pressure_hpa,
        "pressure_hpa",
        minimum_exclusive=0.0,
    )
    if not torch.equal(pressure, artifact.pressure_hpa):
        raise ValueError(
            "Observation pressure coordinates do not match forecast coordinates"
        )

    longitude = _coordinate(
        longitude_deg, "longitude_deg",
        minimum=0.0, maximum_exclusive=360.0,
    )
    if not torch.equal(longitude, artifact.longitude_deg):
        raise ValueError(
            "Observation longitude coordinates do not match forecast coordinates"
        )

    latitude_weights = torch.cos(torch.deg2rad(latitude)).clamp_min(0.0)

    if latitude_weights.sum().item() <= 0:
        raise ValueError(
            "Latitude coordinates must include at least one non-polar latitude"
        )

    # Forecast storage is [B, N, C, Z, H, W], whereas the
    # observation convention is [N, B, C, Z, H, W].
    # Align these axes before subtraction to prevent accidental
    # broadcasting between batch and lead-time dimensions.
    predictions = predictions.permute(1, 0, 2, 3, 4, 5).to(
        device=observations.device,
        dtype=torch.float64,
    )
    observations = observations.to(dtype=torch.float64)

    # [H] -> [1, 1, 1, 1, H, 1]
    weights = latitude_weights.to(
        device=observations.device,
        dtype=torch.float64,
    ).view(1, 1, 1, 1, -1, 1)

    squared_error = (
        predictions - observations
    ).square()

    absolute_error = (
        predictions - observations
    ).abs()

    # Each metric is calculated independently for every [N, C, Z].
    denominator = (
        observations.shape[1]
        * observations.shape[5]
        * latitude_weights.sum().to(
            device=observations.device,
            dtype=torch.float64,
        )
    )

    mse = (squared_error * weights).sum(
        dim=(1, 4, 5)
    ) / denominator

    mae = (absolute_error * weights).sum(
        dim=(1, 4, 5)
    ) / denominator

    return ForecastVerification(
        rmse=mse.sqrt().to(dtype=torch.float32),
        mae=mae.to(dtype=torch.float32),
        lead_times_hours=artifact.forecast.lead_times_hours,
        valid_times=expected_times,
    )
