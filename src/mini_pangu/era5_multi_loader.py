"""Chronological assembly and streaming of multiple daily ERA5 files."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

from .era5 import ERA5DailyRequest
from .era5_loader import ERA5LoadedData, ERA5NetCDFLoader
from .normalization import AtmosphericNormalization


class ERA5MultiFileLoader:
    """Load or stream multiple daily ERA5 files in chronological order.

    Each path is paired with its ERA5DailyRequest before entries are sorted.
    Daily files are validated against one another for consistent variables,
    pressure levels, geographic coordinates, and timestamp continuity.

    ``expected_interval`` defaults to six hours. Set it to None to permit
    intentionally irregular time series.

    ``iter_files`` retains only the current daily tensor and metadata.
    ``load_files`` concatenates all daily tensors into one ERA5LoadedData.
    """

    def __init__(
        self,
        file_loader: ERA5NetCDFLoader | None = None,
    ):
        if file_loader is None:
            file_loader = ERA5NetCDFLoader()

        if not callable(getattr(file_loader, "load_file", None)):
            raise TypeError("file_loader must provide a callable load_file")

        self.file_loader = file_loader

    @staticmethod
    def _prepare_entries(
        paths: Iterable[str | Path],
        requests: Iterable[ERA5DailyRequest],
    ) -> list[tuple[Path, ERA5DailyRequest]]:
        paths = list(paths)
        requests = list(requests)

        if not paths:
            raise ValueError("At least one ERA5 file is required")

        if len(paths) != len(requests):
            raise ValueError("The number of paths and requests must match")

        entries = []
        seen_paths = set()
        seen_dates = set()

        for path, request in zip(paths, requests):
            if not isinstance(request, ERA5DailyRequest):
                raise TypeError(
                    "Every request must be an ERA5DailyRequest"
                )

            normalized_path = Path(path).expanduser().resolve(strict=False)

            if normalized_path in seen_paths:
                raise ValueError(
                    f"Duplicate ERA5 file path: {normalized_path}"
                )

            if request.request_date in seen_dates:
                raise ValueError(
                    f"Duplicate ERA5 request date: {request.request_date}"
                )

            seen_paths.add(normalized_path)
            seen_dates.add(request.request_date)
            entries.append((normalized_path, request))

        entries.sort(key=lambda item: item[1].request_date)
        return entries

    @staticmethod
    def _validate_request_consistency(
        reference: ERA5DailyRequest,
        current: ERA5DailyRequest,
    ) -> None:
        attributes = (
            "variables",
            "pressure_levels",
            "times",
            "grid",
            "data_format",
            "download_format",
        )

        for attribute in attributes:
            if getattr(reference, attribute) != getattr(current, attribute):
                raise ValueError(
                    f"ERA5 daily requests have inconsistent {attribute}"
                )

    @staticmethod
    def _validate_interval(
        expected_interval: timedelta | None,
    ) -> None:
        if expected_interval is not None:
            if (
                not isinstance(expected_interval, timedelta)
                or expected_interval <= timedelta(0)
            ):
                raise ValueError(
                    "expected_interval must be a positive timedelta or None"
                )

    def iter_files(
        self,
        paths: Iterable[str | Path],
        requests: Iterable[ERA5DailyRequest],
        expected_interval: timedelta | None = timedelta(hours=6),
    ) -> Iterator[ERA5LoadedData]:
        """Yield validated daily data in chronological order."""
        self._validate_interval(expected_interval)
        entries = self._prepare_entries(paths, requests)

        reference_request = entries[0][1]
        # Keep only small reference metadata, never the first day's
        # potentially large atmospheric tensor.
        reference_shape = None
        reference_pressure_levels = None
        reference_latitude = None
        reference_longitude = None
        previous_timestamp = None

        for path, request in entries:
            self._validate_request_consistency(
                reference_request,
                request,
            )

            daily = self.file_loader.load_file(path, request)

            if not isinstance(daily, ERA5LoadedData):
                raise TypeError(
                    "file_loader.load_file must return ERA5LoadedData"
                )

            if daily.fields.shape[1] != len(request.variables):
                raise ValueError(
                    f"Channel count in {path} does not match its request"
                )

            if daily.pressure_levels != request.pressure_levels:
                raise ValueError(
                    f"Pressure levels in {path} do not match its request"
                )

            if not daily.timestamps:
                raise ValueError(f"No timestamps found in {path}")

            if any(
                timestamp.date() != request.request_date
                for timestamp in daily.timestamps
            ):
                raise ValueError(
                    f"Timestamps in {path} do not belong to "
                    f"{request.request_date}"
                )

            if any(
                later <= earlier
                for earlier, later in zip(
                    daily.timestamps,
                    daily.timestamps[1:],
                )
            ):
                raise ValueError(
                    f"Timestamps in {path} are not strictly increasing"
                )

            expected_timestamps = tuple(
                datetime.combine(
                    request.request_date,
                    time.fromisoformat(request_time),
                )
                for request_time in sorted(request.times)
            )

            if daily.timestamps != expected_timestamps:
                raise ValueError(
                    f"Timestamps in {path} do not match the daily request"
                )

            if reference_shape is None:
                reference_shape = daily.fields.shape[1:]
                reference_pressure_levels = daily.pressure_levels
                reference_latitude = daily.latitude.copy()
                reference_longitude = daily.longitude.copy()
            else:
                if daily.fields.shape[1:] != reference_shape:
                    raise ValueError(
                        f"Atmospheric tensor shape in {path} is inconsistent"
                    )

                if daily.pressure_levels != reference_pressure_levels:
                    raise ValueError(
                        f"Pressure levels in {path} are inconsistent"
                    )

                tolerance = getattr(
                    self.file_loader,
                    "coordinate_tolerance",
                    1e-4,
                )

                if not np.allclose(
                    daily.latitude,
                    reference_latitude,
                    atol=tolerance,
                    rtol=0,
                ):
                    raise ValueError(
                        f"Latitude coordinates in {path} are inconsistent"
                    )

                if not np.allclose(
                    daily.longitude,
                    reference_longitude,
                    atol=tolerance,
                    rtol=0,
                ):
                    raise ValueError(
                        f"Longitude coordinates in {path} are inconsistent"
                    )

            if previous_timestamp is not None:
                if daily.timestamps[0] <= previous_timestamp:
                    raise ValueError(
                        "Duplicate or overlapping timestamps across files"
                    )

                if (
                    expected_interval is not None
                    and daily.timestamps[0] - previous_timestamp
                    != expected_interval
                ):
                    raise ValueError(
                        "Missing or irregular ERA5 time interval between "
                        f"{previous_timestamp} and {daily.timestamps[0]}"
                    )

            if expected_interval is not None:
                for earlier, later in zip(
                    daily.timestamps,
                    daily.timestamps[1:],
                ):
                    if later - earlier != expected_interval:
                        raise ValueError(
                            "Unexpected interval within daily file: "
                            f"{earlier} to {later}"
                        )

            previous_timestamp = daily.timestamps[-1]
            yield daily
            del daily

    def load_files(
        self,
        paths: Iterable[str | Path],
        requests: Iterable[ERA5DailyRequest],
        expected_interval: timedelta | None = timedelta(hours=6),
    ) -> ERA5LoadedData:
        """Load and concatenate multiple daily files chronologically."""
        daily_data = list(
            self.iter_files(
                paths,
                requests,
                expected_interval=expected_interval,
            )
        )

        first = daily_data[0]

        fields = torch.cat(
            [daily.fields for daily in daily_data],
            dim=0,
        )

        timestamps = tuple(
            timestamp
            for daily in daily_data
            for timestamp in daily.timestamps
        )

        return ERA5LoadedData(
            fields=fields,
            timestamps=timestamps,
            pressure_levels=first.pressure_levels,
            latitude=first.latitude.copy(),
            longitude=first.longitude.copy(),
        )

    def fit_normalization(
        self,
        paths: Iterable[str | Path],
        requests: Iterable[ERA5DailyRequest],
        expected_interval: timedelta | None = timedelta(hours=6),
        eps: float = 1e-6,
    ) -> AtmosphericNormalization:
        """Fit normalization statistics by streaming daily training files.

        Each daily tensor has shape [T, C, Z, H, W]. Its time dimension
        is treated as the batch dimension by AtmosphericNormalization.

        Only the current daily tensor is processed at a time.
        """
        paths = list(paths)
        requests = list(requests)

        # Validate and sort before constructing the normalizer.
        entries = self._prepare_entries(paths, requests)
        first_request = entries[0][1]

        normalizer = AtmosphericNormalization(
            num_channels=len(first_request.variables),
            num_levels=len(first_request.pressure_levels),
            eps=eps,
        )

        sorted_paths = [path for path, _ in entries]
        sorted_requests = [request for _, request in entries]

        for daily in self.iter_files(
            sorted_paths,
            sorted_requests,
            expected_interval=expected_interval,
        ):
            normalizer.update(daily.fields)
            del daily

        normalizer.finalize()
        return normalizer
