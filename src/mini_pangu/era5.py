"""Configuration and daily request planning for ERA5 pressure-level data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Protocol
import tempfile
import time


ERA5_DATASET = "reanalysis-era5-pressure-levels"

DEFAULT_VARIABLES = (
    "temperature",
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
)

DEFAULT_PRESSURE_LEVELS = (500, 700, 850)

DEFAULT_TIMES = (
    "00:00",
    "06:00",
    "12:00",
    "18:00",
)

SUPPORTED_VARIABLES = frozenset(DEFAULT_VARIABLES)
SUPPORTED_PRESSURE_LEVELS = frozenset(
    (1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150,
     175, 200, 225, 250, 300, 350, 400, 450, 500, 550,
     600, 650, 700, 750, 775, 800, 825, 850, 875, 900,
     925, 950, 975, 1000)
)


def _validate_date(value: date, name: str) -> None:
    if not isinstance(value, date) or isinstance(value, type):
        raise TypeError(f"{name} must be a datetime.date")

    if hasattr(value, "hour"):
        raise TypeError(f"{name} must be a date, not a datetime")


def _validate_grid(value: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("grid must contain latitude and longitude spacing")

    result = tuple(float(item) for item in value)

    if any(not 0 < item <= 2 for item in result):
        raise ValueError("grid spacing must be greater than zero and at most 2")

    return result


@dataclass(frozen=True)
class ERA5RequestConfig:
    """Settings for a bounded global ERA5 pressure-level retrieval.

    Dates are inclusive. The planner produces one request per calendar day,
    keeping individual downloads small and independently retryable.
    """

    start_date: date
    end_date: date
    variables: tuple[str, ...] = DEFAULT_VARIABLES
    pressure_levels: tuple[int, ...] = DEFAULT_PRESSURE_LEVELS
    times: tuple[str, ...] = DEFAULT_TIMES
    grid: tuple[float, float] = (2.0, 2.0)
    data_format: str = "netcdf"
    download_format: str = "unarchived"

    def __post_init__(self) -> None:
        _validate_date(self.start_date, "start_date")
        _validate_date(self.end_date, "end_date")

        if self.start_date > self.end_date:
            raise ValueError("start_date must not be later than end_date")

        variables = tuple(self.variables)
        if not variables:
            raise ValueError("At least one ERA5 variable is required")
        if len(set(variables)) != len(variables):
            raise ValueError("ERA5 variables must be unique")
        if any(
            not isinstance(item, str) or item not in SUPPORTED_VARIABLES
            for item in variables
        ):
            raise ValueError("Unsupported ERA5 variable")

        levels = tuple(self.pressure_levels)
        if not levels:
            raise ValueError("At least one pressure level is required")
        if len(set(levels)) != len(levels):
            raise ValueError("Pressure levels must be unique")
        if any(
            not isinstance(item, int)
            or isinstance(item, bool)
            or item not in SUPPORTED_PRESSURE_LEVELS
            for item in levels
        ):
            raise ValueError("Unsupported ERA5 pressure level")

        times = tuple(self.times)
        if not times:
            raise ValueError("At least one analysis time is required")
        if len(set(times)) != len(times):
            raise ValueError("Analysis times must be unique")

        for item in times:
            if (
                not isinstance(item, str)
                or len(item) != 5
                or item[2] != ":"
                or not item[:2].isdigit()
                or not item[3:].isdigit()
            ):
                raise ValueError(f"Invalid analysis time: {item!r}")

            hour = int(item[:2])
            minute = int(item[3:])
            if hour > 23 or minute != 0:
                raise ValueError(f"Invalid analysis time: {item!r}")

        if self.data_format != "netcdf":
            raise ValueError("Only NetCDF output is currently supported")

        if self.download_format != "unarchived":
            raise ValueError("Only unarchived downloads are currently supported")

        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "pressure_levels", levels)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "grid", _validate_grid(self.grid))

    @property
    def number_of_days(self) -> int:
        return (self.end_date - self.start_date).days + 1

    @property
    def number_of_time_steps(self) -> int:
        return self.number_of_days * len(self.times)

    def daily_requests(self):
        """Yield one independently retrievable request per calendar day."""
        current = self.start_date

        while current <= self.end_date:
            yield ERA5DailyRequest(
                request_date=current,
                variables=self.variables,
                pressure_levels=self.pressure_levels,
                times=self.times,
                grid=self.grid,
                data_format=self.data_format,
                download_format=self.download_format,
            )
            current += timedelta(days=1)


@dataclass(frozen=True)
class ERA5DailyRequest:
    """One day's ERA5 request and its CDS API representation."""

    request_date: date
    variables: tuple[str, ...]
    pressure_levels: tuple[int, ...]
    times: tuple[str, ...]
    grid: tuple[float, float]
    data_format: str = "netcdf"
    download_format: str = "unarchived"

    @property
    def filename(self) -> str:
        return f"era5_pressure_levels_{self.request_date:%Y%m%d}.nc"

    def to_cds_api_request(self) -> dict:
        """Return the request payload expected by the CDS API client."""
        return {
            "product_type": ["reanalysis"],
            "variable": list(self.variables),
            "pressure_level": [
                str(level) for level in self.pressure_levels
            ],
            "year": [self.request_date.strftime("%Y")],
            "month": [self.request_date.strftime("%m")],
            "day": [self.request_date.strftime("%d")],
            "time": list(self.times),
            "grid": list(self.grid),
            "data_format": self.data_format,
            "download_format": self.download_format,
        }


class ERA5DataSource(Protocol):
    """Interface implemented by concrete ERA5 retrieval clients."""

    def retrieve(
        self,
        request: ERA5DailyRequest,
        destination: Path,
    ) -> Path:
        """Retrieve one daily request and return the resulting file path."""
        ...


def plan_era5_requests(
    config: ERA5RequestConfig,
) -> list[ERA5DailyRequest]:
    """Build the complete daily request plan without downloading data."""
    if not isinstance(config, ERA5RequestConfig):
        raise TypeError("config must be an ERA5RequestConfig")

    return list(config.daily_requests())

def _is_valid_netcdf(path: Path) -> bool:
    """Check that a file is non-empty and has a recognized NetCDF signature."""
    try:
        if not path.is_file() or path.stat().st_size < 8:
            return False

        with path.open("rb") as stream:
            signature = stream.read(8)

        # NetCDF classic formats: CDF-1, CDF-2 and CDF-5.
        if signature[:3] == b"CDF" and signature[3] in (1, 2, 5):
            return True

        # NetCDF-4 files use the HDF5 container format.
        return signature == b"\\x89HDF\\r\\n\\x1a\\n"
    except OSError:
        return False


class CDSERA5DataSource:
    """Retrieve individual ERA5 daily files through the CDS API.

    The CDS client is imported lazily. A client can be injected for tests.

    Downloads are first written to a temporary file in the destination
    directory. Only a validated NetCDF file is atomically moved into place.
    """

    def __init__(
        self,
        client=None,
        max_attempts: int = 3,
        retry_delay_seconds: float = 5.0,
        overwrite: bool = False,
        sleeper: Callable[[float], None] = time.sleep,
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
            or retry_delay_seconds < 0
        ):
            raise ValueError("retry_delay_seconds must be non-negative")

        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")

        if not callable(sleeper):
            raise TypeError("sleeper must be callable")

        self._client = client
        self.max_attempts = max_attempts
        self.retry_delay_seconds = float(retry_delay_seconds)
        self.overwrite = overwrite
        self._sleep = sleeper

    def _get_client(self):
        if self._client is None:
            try:
                import cdsapi
            except ImportError as exc:
                raise ImportError(
                    'CDS retrieval requires cdsapi. Install it with '
                    '"python -m pip install \'cdsapi>=0.7.7\'".'
                ) from exc

            self._client = cdsapi.Client()

        return self._client

    def retrieve(
        self,
        request: ERA5DailyRequest,
        destination: Path,
    ) -> Path:
        """Retrieve and validate one daily NetCDF file.

        Existing valid files are reused unless overwrite=True.
        Failed attempts never replace an existing destination file.
        """
        if not isinstance(request, ERA5DailyRequest):
            raise TypeError("request must be an ERA5DailyRequest")

        destination = Path(destination).expanduser()

        if destination.exists():
            if _is_valid_netcdf(destination) and not self.overwrite:
                return destination

            if not self.overwrite:
                raise ValueError(
                    f"Destination exists but is not a valid NetCDF file: "
                    f"{destination}"
                )

        destination.parent.mkdir(parents=True, exist_ok=True)

        client = self._get_client()
        last_error = None

        for attempt in range(1, self.max_attempts + 1):
            temporary_path = None

            try:
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".{destination.stem}.",
                    suffix=".nc",
                    dir=destination.parent,
                )
                import os
                os.close(descriptor)

                temporary_path = Path(temporary_name)
                temporary_path.unlink()

                client.retrieve(
                    ERA5_DATASET,
                    request.to_cds_api_request(),
                    str(temporary_path),
                )

                if not _is_valid_netcdf(temporary_path):
                    raise ValueError(
                        "CDS retrieval did not produce a valid NetCDF file"
                    )

                temporary_path.replace(destination)
                return destination

            except Exception as exc:
                last_error = exc

                if attempt < self.max_attempts:
                    self._sleep(self.retry_delay_seconds)

            finally:
                if temporary_path is not None and temporary_path.exists():
                    temporary_path.unlink()

        raise RuntimeError(
            f"ERA5 retrieval failed after {self.max_attempts} attempts "
            f"for {request.request_date}"
        ) from last_error
