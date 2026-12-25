"""Timestamp-aligned atmospheric forecast datasets."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Sequence

import torch
from torch.utils.data import Dataset


class AtmosphericForecastDataset(Dataset):
    """Create timestamp-aligned input/target forecast pairs.

    Args:
        fields:
            Atmospheric fields with shape [T, C, Z, H, W].
        timestamps:
            One datetime for each time step.
        forecast_horizon:
            Time difference between input and target.
        expected_interval:
            Optional required interval between consecutive timestamps.
            Supplying this detects missing time steps.
        start_time:
            Optional inclusive lower time boundary.
        end_time:
            Optional inclusive upper time boundary.

    Each item is a pair:
        (fields[input_index], fields[target_index])

    The underlying atmospheric tensor is not copied.
    """

    def __init__(
        self,
        fields: torch.Tensor,
        timestamps: Sequence[datetime],
        forecast_horizon: timedelta = timedelta(hours=6),
        expected_interval: timedelta | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> None:
        super().__init__()

        if not isinstance(fields, torch.Tensor):
            raise TypeError("fields must be a torch.Tensor")

        if fields.ndim != 5:
            raise ValueError(
                "Expected fields with shape [T, C, Z, H, W]"
            )

        if any(size == 0 for size in fields.shape):
            raise ValueError("All fields dimensions must be non-zero")

        if not fields.is_floating_point():
            raise TypeError("Atmospheric fields must be floating-point")

        if not isinstance(forecast_horizon, timedelta):
            raise TypeError("forecast_horizon must be a datetime.timedelta")

        if forecast_horizon <= timedelta(0):
            raise ValueError("forecast_horizon must be positive")

        if expected_interval is not None:
            if not isinstance(expected_interval, timedelta):
                raise TypeError(
                    "expected_interval must be a datetime.timedelta"
                )
            if expected_interval <= timedelta(0):
                raise ValueError("expected_interval must be positive")

        try:
            timestamps = tuple(timestamps)
        except TypeError as exc:
            raise TypeError("timestamps must be an iterable of datetimes") from exc

        if len(timestamps) != fields.shape[0]:
            raise ValueError(
                f"Expected {fields.shape[0]} timestamps, "
                f"received {len(timestamps)}"
            )

        if not timestamps:
            raise ValueError("At least one timestamp is required")

        if any(not isinstance(value, datetime) for value in timestamps):
            raise TypeError("Every timestamp must be a datetime")

        awareness = [value.utcoffset() is not None for value in timestamps]

        if any(value != awareness[0] for value in awareness):
            raise ValueError(
                "Timestamps must consistently be timezone-aware or naive"
            )

        for previous, current in zip(timestamps, timestamps[1:]):
            if current <= previous:
                raise ValueError(
                    "Timestamps must be strictly increasing and unique"
                )

            if (
                expected_interval is not None
                and current - previous != expected_interval
            ):
                raise ValueError(
                    "Timestamp sequence contains a missing or irregular "
                    "time step: expected "
                    f"{expected_interval}, received {current - previous}"
                )

        for name, boundary in (
            ("start_time", start_time),
            ("end_time", end_time),
        ):
            if boundary is not None:
                if not isinstance(boundary, datetime):
                    raise TypeError(f"{name} must be a datetime")

                if (boundary.utcoffset() is not None) != awareness[0]:
                    raise ValueError(
                        f"{name} must have the same timezone awareness "
                        "as timestamps"
                    )

        if (
            start_time is not None
            and end_time is not None
            and start_time > end_time
        ):
            raise ValueError("start_time must not be later than end_time")

        self.fields = fields
        self.timestamps = timestamps
        self.forecast_horizon = forecast_horizon
        self.expected_interval = expected_interval
        self.start_time = start_time
        self.end_time = end_time

        timestamp_to_index = {
            timestamp: index
            for index, timestamp in enumerate(timestamps)
        }

        self.pairs: list[tuple[int, int]] = []

        for input_index, input_time in enumerate(timestamps):
            target_time = input_time + forecast_horizon
            target_index = timestamp_to_index.get(target_time)

            if target_index is None:
                continue

            if start_time is not None and input_time < start_time:
                continue

            if end_time is not None and input_time > end_time:
                continue

            if start_time is not None and target_time < start_time:
                continue

            if end_time is not None and target_time > end_time:
                continue

            self.pairs.append((input_index, target_index))

        if not self.pairs:
            raise ValueError(
                "No valid forecast pairs exist within the supplied "
                "timestamps and time boundaries"
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("Dataset index must be an integer")

        if index < 0:
            index += len(self.pairs)

        if index < 0 or index >= len(self.pairs):
            raise IndexError("Forecast dataset index out of range")

        input_index, target_index = self.pairs[index]

        return self.fields[input_index], self.fields[target_index]
