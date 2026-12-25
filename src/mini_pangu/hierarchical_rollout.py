"""Hierarchical atmospheric forecasting with multiple forecast horizons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn

from .normalization import AtmosphericNormalization


@dataclass(frozen=True)
class HierarchicalForecast:
    """Forecast predictions and their actual lead times.

    forecasts:
        Physical atmospheric predictions with shape
        [B, N, C, Z, H, W].

    lead_times_hours:
        Actual forecast lead time corresponding to each prediction.
        Direct 24-hour predictions, for example, appear at lead time 24,
        not at artificial intermediate six-hour intervals.
    """

    forecasts: torch.Tensor
    lead_times_hours: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.forecasts, torch.Tensor):
            raise TypeError("forecasts must be a torch.Tensor")

        if self.forecasts.ndim != 6:
            raise ValueError("forecasts must have six dimensions")

        if self.forecasts.shape[1] != len(self.lead_times_hours):
            raise ValueError(
                "Forecast count must match the number of lead times"
            )

        if not self.lead_times_hours:
            raise ValueError("At least one forecast lead time is required")

        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in self.lead_times_hours
        ):
            raise ValueError("Lead times must be positive integers")

        if tuple(sorted(set(self.lead_times_hours))) != self.lead_times_hours:
            raise ValueError("Lead times must be strictly increasing")


def _validate_horizon(value: int, name: str) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")


def _select_horizons(
    available: tuple[int, ...],
    forecast_hours: int,
) -> tuple[int, ...]:
    """Find an exact decomposition with as few model calls as possible.

    Ties are resolved by preferring longer horizons earlier in the
    sequence. Dynamic programming avoids the dead ends possible with
    a greedy longest-horizon strategy.
    """

    best: list[tuple[int, ...] | None] = [
        None
    ] * (forecast_hours + 1)
    best[0] = ()

    for total in range(1, forecast_hours + 1):
        candidates = []

        for horizon in available:
            if horizon > total:
                break

            previous = best[total - horizon]
            if previous is not None:
                candidates.append(
                    tuple(sorted(
                        (*previous, horizon),
                        reverse=True,
                    ))
                )

        if candidates:
            best[total] = min(
                candidates,
                key=lambda sequence: (
                    len(sequence),
                    tuple(-value for value in sequence),
                ),
            )

    selected = best[forecast_hours]

    if selected is None:
        raise ValueError(
            f"Cannot represent a {forecast_hours}-hour forecast "
            f"using available horizons {available}"
        )

    return selected


@torch.no_grad()
def hierarchical_forecast(
    models: Mapping[
        int,
        tuple[nn.Module, AtmosphericNormalization],
    ],
    initial_state: torch.Tensor,
    pressure_hpa: torch.Tensor,
    latitude_deg: torch.Tensor,
    longitude_deg: torch.Tensor,
    forecast_hours: int,
) -> HierarchicalForecast:
    """Generate a forecast using independently trained horizon models.

    Args:
        models:
            Mapping from forecast horizon in hours to a
            (model, normalization) pair. Each model must expose
            forecast_horizon_hours, in_channels, and out_channels.
        initial_state:
            Initial physical atmospheric state [B, C, Z, H, W].
        pressure_hpa:
            Pressure-level coordinates.
        latitude_deg:
            Latitude coordinates.
        longitude_deg:
            Longitude coordinates.
        forecast_hours:
            Requested total forecast horizon in hours.

    Returns:
        HierarchicalForecast containing physical predictions and their
        actual lead times.

    The longest available horizon not exceeding the remaining forecast
    period is selected at each step. Each model uses its own normalization.
    """

    _validate_horizon(forecast_hours, "forecast_hours")

    if not isinstance(models, Mapping) or not models:
        raise ValueError("models must be a non-empty mapping")

    validated_models = {}

    for horizon, entry in models.items():
        _validate_horizon(horizon, "model horizon")

        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise TypeError(
                "Each model entry must be a (model, normalization) pair"
            )

        model, normalization = entry

        if not isinstance(model, nn.Module):
            raise TypeError("Each forecasting model must be an nn.Module")

        if not isinstance(normalization, AtmosphericNormalization):
            raise TypeError(
                "Each normalization must be an AtmosphericNormalization"
            )

        if not normalization.fitted.item():
            raise RuntimeError(
                f"Normalization for the {horizon}-hour model is not fitted"
            )

        if not hasattr(model, "forecast_horizon_hours"):
            raise TypeError(
                "Each model must expose forecast_horizon_hours"
            )

        if model.forecast_horizon_hours != horizon:
            raise ValueError(
                f"Registry horizon {horizon} does not match model "
                f"horizon {model.forecast_horizon_hours}"
            )

        if (
            not isinstance(model.forecast_horizon_hours, int)
            or isinstance(model.forecast_horizon_hours, bool)
            or model.forecast_horizon_hours <= 0
        ):
            raise ValueError("Model forecast horizon is invalid")

        if not hasattr(model, "in_channels") or not hasattr(
            model, "out_channels"
        ):
            raise TypeError(
                "Each model must expose in_channels and out_channels"
            )

        if model.in_channels != model.out_channels:
            raise ValueError(
                "Hierarchical autoregressive forecasting requires "
                "equal input and output channel counts"
            )

        if model.in_channels != normalization.num_channels:
            raise ValueError(
                "Model channels do not match its normalization"
            )

        validated_models[horizon] = (model, normalization)

    if not isinstance(initial_state, torch.Tensor):
        raise TypeError("initial_state must be a torch.Tensor")

    if initial_state.ndim != 5:
        raise ValueError(
            "initial_state must have shape [B, C, Z, H, W]"
        )

    if any(size == 0 for size in initial_state.shape):
        raise ValueError("initial_state dimensions must be non-zero")

    if not initial_state.is_floating_point():
        raise TypeError("initial_state must be floating-point")

    if not torch.isfinite(initial_state).all().item():
        raise ValueError("initial_state contains non-finite values")

    available = tuple(sorted(validated_models))
    selected = _select_horizons(available, forecast_hours)

    first_normalization = validated_models[selected[0]][1]

    if (
        initial_state.shape[1] != first_normalization.num_channels
        or initial_state.shape[2] != first_normalization.num_levels
    ):
        raise ValueError(
            "Initial state channels or levels do not match normalization"
        )

    for horizon in selected:
        normalization = validated_models[horizon][1]

        if (
            normalization.num_channels != initial_state.shape[1]
            or normalization.num_levels != initial_state.shape[2]
        ):
            raise ValueError(
                f"Normalization for the {horizon}-hour model has "
                "incompatible channels or pressure levels"
            )

    # Preserve the individual modes of every participating module.
    module_modes = {}
    for model, _ in validated_models.values():
        for module in model.modules():
            module_modes.setdefault(module, module.training)

    forecasts = []
    current_state = initial_state
    lead_times = []
    elapsed_hours = 0

    try:
        for horizon in selected:
            model, normalization = validated_models[horizon]
            model.eval()

            normalized_input = normalization(current_state)

            normalized_prediction = model(
                normalized_input,
                pressure_hpa=pressure_hpa,
                latitude_deg=latitude_deg,
                longitude_deg=longitude_deg,
            )

            if not isinstance(normalized_prediction, torch.Tensor):
                raise TypeError("Model must return a torch.Tensor")

            expected_shape = (
                initial_state.shape[0],
                model.out_channels,
                *initial_state.shape[-3:],
            )

            if tuple(normalized_prediction.shape) != expected_shape:
                raise ValueError(
                    f"The {horizon}-hour model returned shape "
                    f"{tuple(normalized_prediction.shape)}; "
                    f"expected {expected_shape}"
                )

            if not normalized_prediction.is_floating_point():
                raise TypeError("Model output must be floating-point")

            if not torch.isfinite(normalized_prediction).all().item():
                raise ValueError("Model output contains non-finite values")

            current_state = normalization.inverse(
                normalized_prediction
            )

            forecasts.append(current_state)
            elapsed_hours += horizon
            lead_times.append(elapsed_hours)

        return HierarchicalForecast(
            forecasts=torch.stack(forecasts, dim=1),
            lead_times_hours=tuple(lead_times),
        )

    finally:
        for module, was_training in module_modes.items():
            module.training = was_training
