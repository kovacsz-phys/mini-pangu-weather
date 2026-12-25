"""Memory-efficient streaming datasets for ERA5 atmospheric forecasts."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import IterableDataset, get_worker_info

from .era5 import ERA5DailyRequest
from .era5_multi_loader import ERA5MultiFileLoader


class ERA5StreamingForecastDataset(IterableDataset):
    """Stream timestamp-aligned forecast pairs from daily ERA5 files.

    Files are read chronologically. Only the atmospheric samples needed
    for the configured forecast horizon are retained between timestamps.

    The yielded items have the same structure as AtmosphericForecastDataset:
        (input_fields, target_fields)

    Each tensor has shape [C, Z, H, W].

    This initial implementation intentionally requires DataLoader
    num_workers=0. That avoids duplicated or missing pairs at file
    boundaries while preserving deterministic chronological iteration.
    """

    def __init__(
        self,
        paths: Iterable[str | Path],
        requests: Iterable[ERA5DailyRequest],
        multi_file_loader: ERA5MultiFileLoader | None = None,
        forecast_horizon: timedelta = timedelta(hours=6),
        expected_interval: timedelta | None = timedelta(hours=6),
    ) -> None:
        super().__init__()

        if not isinstance(forecast_horizon, timedelta):
            raise TypeError("forecast_horizon must be a datetime.timedelta")

        if forecast_horizon <= timedelta(0):
            raise ValueError("forecast_horizon must be positive")

        if expected_interval is not None:
            if not isinstance(expected_interval, timedelta):
                raise TypeError(
                    "expected_interval must be a datetime.timedelta or None"
                )
            if expected_interval <= timedelta(0):
                raise ValueError("expected_interval must be positive")

        if multi_file_loader is None:
            multi_file_loader = ERA5MultiFileLoader()

        if not isinstance(multi_file_loader, ERA5MultiFileLoader):
            raise TypeError(
                "multi_file_loader must be an ERA5MultiFileLoader"
            )

        entries = multi_file_loader._prepare_entries(paths, requests)

        self.paths = tuple(path for path, _ in entries)
        self.requests = tuple(request for _, request in entries)
        self.multi_file_loader = multi_file_loader
        self.forecast_horizon = forecast_horizon
        self.expected_interval = expected_interval

    def __iter__(self):
        worker = get_worker_info()

        if worker is not None:
            raise RuntimeError(
                "ERA5StreamingForecastDataset currently requires "
                "DataLoader(num_workers=0)"
            )

        pending: dict[object, torch.Tensor] = {}

        daily_iterator = self.multi_file_loader.iter_files(
            self.paths,
            self.requests,
            expected_interval=self.expected_interval,
        )

        for daily in daily_iterator:
            for timestamp, current_fields in zip(
                daily.timestamps,
                daily.fields,
            ):
                input_timestamp = timestamp - self.forecast_horizon
                input_fields = pending.pop(input_timestamp, None)

                # Keep independent samples instead of views into the
                # complete daily ERA5 tensor.
                current_sample = current_fields.detach().clone()
                pending[timestamp] = current_sample

                for old_timestamp in tuple(pending):
                    if old_timestamp < input_timestamp:
                        del pending[old_timestamp]

                if input_fields is not None:
                    yield input_fields, current_sample

            del daily
