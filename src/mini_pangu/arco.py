"""Anonymous retrieval of ERA5 data from Google's public ARCO Zarr archive."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable
import errno
import os
import tempfile
import time

import numpy as np

from .era5 import (
    ERA5DailyRequest,
    _is_valid_netcdf,
    _validate_cached_era5_file,
)


ARCO_ERA5_URL = (
    "gs://gcp-public-data-arco-era5/ar/"
    "full_37-1h-0p25deg-chunk-1.zarr-v3"
)

SOURCE_RESOLUTION = 0.25


class _ProgressCallbackError(RuntimeError):
    """Raised when a user-supplied progress callback fails."""


class ARCOERA5DataSource:
    """Retrieve daily ERA5 files anonymously from Google's public Zarr archive.

    The remote dataset is opened lazily and cached for reuse. The selected
    data are written as NetCDF-4 files compatible with ERA5NetCDFLoader.

    xarray, zarr and gcsfs are imported lazily.
    """

    def __init__(
        self,
        dataset_opener: Callable | None = None,
        max_attempts: int = 3,
        retry_delay_seconds: float = 5.0,
        overwrite: bool = False,
        sleeper: Callable[[float], None] = time.sleep,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> None:
        if (
            not isinstance(max_attempts, int)
            or isinstance(max_attempts, bool)
            or max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer")

        if (
            not isinstance(retry_delay_seconds, (int, float))
            or isinstance(retry_delay_seconds, bool)
            or not np.isfinite(retry_delay_seconds)
            or retry_delay_seconds < 0
        ):
            raise ValueError("retry_delay_seconds must be non-negative")

        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")

        if dataset_opener is not None and not callable(dataset_opener):
            raise TypeError("dataset_opener must be callable")

        if not callable(sleeper):
            raise TypeError("sleeper must be callable")

        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable")

        self._dataset_opener = dataset_opener
        self._dataset = None
        self.max_attempts = max_attempts
        self.retry_delay_seconds = float(retry_delay_seconds)
        self.overwrite = overwrite
        self._sleep = sleeper
        self._progress_callback = progress_callback

    def _report_progress(
        self,
        completed: int,
        total: int,
        message: str,
    ) -> None:
        if self._progress_callback is not None:
            try:
                self._progress_callback(completed, total, message)
            except Exception as exc:
                raise _ProgressCallbackError(
                    "The ARCO progress callback failed"
                ) from exc

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        """Return whether an error plausibly represents a transient I/O failure."""
        if isinstance(
            exc,
            (ValueError, TypeError, ImportError, _ProgressCallbackError),
        ):
            return False

        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True

        module = type(exc).__module__
        error_name = type(exc).__name__

        if isinstance(exc, OSError):
            transient_errnos = {
                errno.EAGAIN,
                errno.EINTR,
                errno.ETIMEDOUT,
                errno.ECONNRESET,
                errno.ECONNABORTED,
                errno.EHOSTUNREACH,
                errno.ENETUNREACH,
                errno.EPIPE,
                errno.ENOTCONN,
            }
            if exc.errno in transient_errnos:
                return True

        if module.startswith("aiohttp."):
            if error_name in {
                "ClientConnectionError",
                "ClientConnectorError",
                "ClientOSError",
                "ClientPayloadError",
                "ServerDisconnectedError",
                "ServerTimeoutError",
            }:
                return True

            if error_name == "ClientResponseError":
                status = getattr(exc, "status", None)
                return (
                    isinstance(status, int)
                    and (status in (408, 429) or 500 <= status < 600)
                )

        if module.startswith("requests."):
            if error_name in {"ConnectionError", "Timeout"}:
                return True

            if error_name == "HTTPError":
                response = getattr(exc, "response", None)
                status = getattr(response, "status_code", None)
                return (
                    isinstance(status, int)
                    and (status in (408, 429) or 500 <= status < 600)
                )

        transient_errors = {
            "google.api_core.exceptions": {
                "Aborted",
                "DeadlineExceeded",
                "InternalServerError",
                "ServiceUnavailable",
                "TooManyRequests",
            },
            "fsspec.exceptions": {"FSTimeoutError"},
        }

        return any(
            (module == prefix or module.startswith(prefix + "."))
            and error_name in names
            for prefix, names in transient_errors.items()
        )

    def _open_dataset(self):
        if self._dataset is not None:
            return self._dataset

        if self._dataset_opener is not None:
            self._dataset = self._dataset_opener(ARCO_ERA5_URL)
        else:
            try:
                import xarray as xr
            except ImportError as exc:
                raise ImportError(
                    "ARCO ERA5 retrieval requires xarray, zarr and gcsfs. "
                    'Install them with: python -m pip install '
                    '"xarray" "zarr>=3" "gcsfs".'
                ) from exc

            self._dataset = xr.open_zarr(
                ARCO_ERA5_URL,
                chunks=None,
                storage_options={"token": "anon"},
            )

        return self._dataset

    def close(self) -> None:
        """Close and discard the cached remote dataset, if it was opened."""
        dataset = self._dataset
        self._dataset = None

        if dataset is not None:
            close = getattr(dataset, "close", None)
            if callable(close):
                close()

    @staticmethod
    def _grid_strides(request: ERA5DailyRequest) -> tuple[int, int]:
        strides = []

        for name, spacing in zip(
            ("latitude", "longitude"),
            request.grid,
        ):
            ratio = spacing / SOURCE_RESOLUTION
            stride = round(ratio)

            if not np.isclose(ratio, stride, rtol=0, atol=1e-8):
                raise ValueError(
                    f"Requested {name} spacing {spacing}° is not "
                    "an integer multiple of the ARCO 0.25° grid"
                )

            extent = 180.0 if name == "latitude" else 360.0
            intervals = extent / spacing

            if not np.isclose(
                intervals,
                round(intervals),
                rtol=0,
                atol=1e-8,
            ):
                raise ValueError(
                    f"Requested {name} spacing {spacing}° cannot "
                    "represent the complete global grid"
                )

            strides.append(stride)

        return tuple(strides)

    def _select_request(
        self,
        dataset,
        request,
        latitude_stride,
        longitude_stride,
    ):
        """Load all requested pressure levels together for each variable."""
        import xarray as xr

        total = len(request.variables)
        completed = 0

        expected_times = [
            np.datetime64(
                datetime.strptime(
                    f"{request.request_date.isoformat()} {item}",
                    "%Y-%m-%d %H:%M",
                ),
                "ns",
            )
            for item in request.times
        ]

        selected_variables = {}

        for variable in request.variables:
            selected_variable = (
                dataset[variable]
                .sel(
                    time=expected_times,
                    level=list(request.pressure_levels),
                )
                .isel(
                    latitude=slice(None, None, latitude_stride),
                    longitude=slice(None, None, longitude_stride),
                )
                .transpose(
                    "time",
                    "level",
                    "latitude",
                    "longitude",
                )
                .load()
            )

            selected_variables[variable] = selected_variable
            completed += 1
            self._report_progress(
                completed,
                total,
                f"Loaded {variable} at all {len(request.pressure_levels)} pressure levels",
            )

        selected = xr.Dataset(selected_variables).transpose(
            "time",
            "level",
            "latitude",
            "longitude",
        )

        if not np.array_equal(
            np.asarray(selected.time.values).astype("datetime64[ns]"),
            np.asarray(expected_times).astype("datetime64[ns]"),
        ):
            raise ValueError("ARCO timestamps do not match the daily request")

        expected_levels = np.asarray(request.pressure_levels)
        actual_levels = np.asarray(selected.level.values)

        if not np.array_equal(actual_levels, expected_levels):
            raise ValueError(
                "ARCO pressure levels do not match the daily request"
            )

        latitude = np.asarray(selected.latitude.values, dtype=np.float64)
        longitude = np.asarray(selected.longitude.values, dtype=np.float64)

        normalized_longitude = np.mod(longitude, 360.0)

        if len(set(latitude.tolist())) != latitude.size:
            raise ValueError("ARCO latitude coordinates contain duplicates")

        if len(set(normalized_longitude.tolist())) != longitude.size:
            raise ValueError(
                "ARCO longitude coordinates contain duplicates "
                "after periodic wrapping"
            )

        expected_latitude = np.arange(
            -90.0,
            90.0 + request.grid[0] * 0.5,
            request.grid[0],
        )
        expected_longitude = np.arange(
            0.0,
            360.0,
            request.grid[1],
        )

        if not np.allclose(
            np.sort(latitude),
            expected_latitude,
            rtol=0,
            atol=1e-4,
        ):
            raise ValueError(
                "ARCO latitude coordinates do not match the requested grid"
            )

        if not np.allclose(
            np.sort(normalized_longitude),
            expected_longitude,
            rtol=0,
            atol=1e-4,
        ):
            raise ValueError(
                "ARCO longitude coordinates do not match the requested grid"
            )

        for variable in request.variables:
            values = np.asarray(selected[variable].values)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"ARCO variable {variable!r} contains missing "
                    "or non-finite values"
                )

        return selected

    def retrieve(
        self,
        request: ERA5DailyRequest,
        destination: Path,
    ) -> Path:
        """Retrieve and validate one daily NetCDF file from ARCO."""
        if not isinstance(request, ERA5DailyRequest):
            raise TypeError("request must be an ERA5DailyRequest")

        latitude_stride, longitude_stride = self._grid_strides(request)
        destination = Path(destination).expanduser()

        if destination.exists() and not self.overwrite:
            _validate_cached_era5_file(destination, request)
            return destination

        destination.parent.mkdir(parents=True, exist_ok=True)

        last_error = None
        total = len(request.variables)

        for attempt in range(1, self.max_attempts + 1):
            temporary_path = None

            try:
                self._report_progress(
                    0,
                    total,
                    f"Attempt {attempt}/{self.max_attempts}: opening ARCO archive",
                )
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".{destination.stem}.",
                    suffix=".nc",
                    dir=destination.parent,
                )
                os.close(descriptor)

                temporary_path = Path(temporary_name)

                dataset = self._open_dataset()
                selected = self._select_request(
                    dataset,
                    request,
                    latitude_stride,
                    longitude_stride,
                )

                selected.to_netcdf(
                    temporary_path,
                    mode="w",
                    engine="netcdf4",
                )
                self._report_progress(
                    total,
                    total,
                    "NetCDF file written; checking its signature",
                )

                if not _is_valid_netcdf(temporary_path):
                    raise ValueError(
                        "ARCO retrieval did not produce a valid NetCDF file"
                    )

                # Reopen the file to detect truncated or structurally corrupt
                # output before replacing an existing destination.
                import xarray as xr

                with xr.open_dataset(
                    temporary_path,
                    engine="netcdf4",
                    cache=False,
                ) as written:
                    if set(written.data_vars) != set(request.variables):
                        raise ValueError(
                            "Written NetCDF variables do not match the request"
                        )

                    for coordinate in (
                        "time",
                        "level",
                        "latitude",
                        "longitude",
                    ):
                        if coordinate not in written.coords or not np.array_equal(
                            written[coordinate].values,
                            selected[coordinate].values,
                        ):
                            raise ValueError(
                                f"Written NetCDF coordinate {coordinate!r} "
                                "does not match the selected data"
                            )

                    expected_dimensions = (
                        "time",
                        "level",
                        "latitude",
                        "longitude",
                    )

                    for variable in request.variables:
                        actual = written[variable]

                        if actual.dims != expected_dimensions:
                            raise ValueError(
                                f"Written variable {variable!r} has "
                                f"unexpected dimensions {actual.dims}"
                            )

                        if not np.array_equal(
                            actual.values,
                            selected[variable].values,
                        ):
                            raise ValueError(
                                f"Written variable {variable!r} "
                                "does not match the selected data"
                            )

                temporary_path.replace(destination)
                return destination

            except Exception as exc:
                last_error = exc

                if (
                    attempt < self.max_attempts
                    and self._is_retryable_error(exc)
                ):
                    try:
                        self.close()
                    except Exception:
                        # Preserve the original retrieval error.
                        pass

                    try:
                        self._report_progress(
                            0,
                            total,
                            f"Attempt {attempt} failed: {exc}; retrying",
                        )
                    except _ProgressCallbackError as callback_exc:
                        last_error = callback_exc
                        break

                    self._sleep(self.retry_delay_seconds)
                else:
                    break

            finally:
                if temporary_path is not None and temporary_path.exists():
                    try:
                        temporary_path.unlink()
                    except OSError:
                        # Do not mask the original retrieval or validation error.
                        pass

        raise RuntimeError(
            f"ARCO ERA5 retrieval failed after {self.max_attempts} attempts "
            f"for {request.request_date}"
        ) from last_error
