"""Memory-conscious loading of individual ERA5 pressure-level NetCDF files."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .era5 import ERA5DailyRequest


_VARIABLE_ALIASES = {
    "temperature": ("temperature", "t"),
    "geopotential": ("geopotential", "z"),
    "u_component_of_wind": ("u_component_of_wind", "u"),
    "v_component_of_wind": ("v_component_of_wind", "v"),
}

_COORDINATE_ALIASES = {
    "time": ("time", "valid_time"),
    "level": ("pressure_level", "level", "isobaricInhPa"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon"),
}

_DIMENSION_ALIASES = {
    "time": ("time", "valid_time"),
    "level": ("pressure_level", "level", "isobaricInhPa"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon"),
}


@dataclass(frozen=True)
class ERA5LoadedData:
    """One daily ERA5 file converted to the model's tensor convention.

    fields:
        Float32 tensor with shape [T, C, Z, H, W].
    timestamps:
        Naive UTC datetimes, one per time step.
    pressure_levels:
        Pressure levels in hPa, in request order.
    latitude:
        Latitude in ascending order, from south to north.
    longitude:
        Longitude in ascending order, in the range [0, 360).
    """

    fields: torch.Tensor
    timestamps: tuple[datetime, ...]
    pressure_levels: tuple[int, ...]
    latitude: np.ndarray
    longitude: np.ndarray

    def __post_init__(self):
        if not isinstance(self.fields, torch.Tensor):
            raise TypeError("fields must be a torch.Tensor")
        if self.fields.ndim != 5:
            raise ValueError("fields must have shape [T, C, Z, H, W]")
        if self.fields.dtype != torch.float32:
            raise TypeError("fields must have dtype torch.float32")
        if len(self.timestamps) != self.fields.shape[0]:
            raise ValueError("Timestamp count does not match tensor")
        if len(self.pressure_levels) != self.fields.shape[2]:
            raise ValueError("Pressure-level count does not match tensor")
        if len(self.latitude) != self.fields.shape[3]:
            raise ValueError("Latitude count does not match tensor")
        if len(self.longitude) != self.fields.shape[4]:
            raise ValueError("Longitude count does not match tensor")


class ERA5NetCDFLoader:
    """Load and validate one daily ERA5 pressure-level NetCDF file.

    netCDF4 is imported only when a file is actually opened. Tests and
    alternative readers can inject a compatible dataset opener.
    """

    def __init__(
        self,
        dataset_opener: Callable | None = None,
        coordinate_tolerance: float = 1e-4,
    ):
        if (
            not isinstance(coordinate_tolerance, (int, float))
            or isinstance(coordinate_tolerance, bool)
            or not np.isfinite(coordinate_tolerance)
            or coordinate_tolerance <= 0
        ):
            raise ValueError("coordinate_tolerance must be positive and finite")

        if dataset_opener is not None and not callable(dataset_opener):
            raise TypeError("dataset_opener must be callable")

        self.dataset_opener = dataset_opener
        self.coordinate_tolerance = float(coordinate_tolerance)

    def _open(self, path: Path):
        if self.dataset_opener is not None:
            return self.dataset_opener(path)

        try:
            import netCDF4
        except ImportError as exc:
            raise ImportError(
                "Reading ERA5 NetCDF files requires netCDF4. "
                "Install it with: python -m pip install netCDF4"
            ) from exc

        return netCDF4.Dataset(path, mode="r")

    @staticmethod
    def _find_variable(dataset, aliases, description):
        for name in aliases:
            if name in dataset.variables:
                return dataset.variables[name]
        raise ValueError(
            f"NetCDF file is missing {description}; "
            f"accepted names are {aliases}"
        )

    @staticmethod
    def _decode_timestamps(variable) -> tuple[datetime, ...]:
        values = np.asarray(variable[:])

        if np.issubdtype(values.dtype, np.datetime64):
            decoded = []
            for value in values:
                if np.isnat(value):
                    raise ValueError("Time coordinate contains NaT")
                decoded.append(
                    value.astype("datetime64[us]").astype(datetime)
                )
            return tuple(decoded)

        if values.dtype.kind == "O" and all(
            isinstance(value, datetime) for value in values
        ):
            return tuple(values.tolist())

        units = getattr(variable, "units", None)
        if not units:
            raise ValueError("Numeric time coordinate has no CF units")

        calendar = getattr(variable, "calendar", "standard")

        try:
            from netCDF4 import num2date

            decoded = num2date(
                values,
                units=units,
                calendar=calendar,
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )
        except ImportError as exc:
            raise ImportError(
                "Decoding numeric CF time coordinates requires netCDF4"
            ) from exc

        result = []
        for value in np.asarray(decoded).reshape(-1):
            if isinstance(value, datetime):
                result.append(value.replace(tzinfo=None))
            elif all(hasattr(value, part) for part in (
                "year", "month", "day", "hour", "minute", "second"
            )):
                result.append(datetime(
                    value.year,
                    value.month,
                    value.day,
                    value.hour,
                    value.minute,
                    value.second,
                    getattr(value, "microsecond", 0),
                ))
            else:
                raise ValueError(
                    f"Unsupported decoded time value: {value!r}"
                )

        return tuple(result)

    def _validate_grid(self, latitude, longitude, request):
        lat_step, lon_step = request.grid

        expected_latitude = np.arange(
            -90.0,
            90.0 + lat_step * 0.5,
            lat_step,
            dtype=np.float64,
        )
        expected_longitude = np.arange(
            0.0,
            360.0,
            lon_step,
            dtype=np.float64,
        )

        if latitude.shape != expected_latitude.shape or not np.allclose(
            latitude,
            expected_latitude,
            atol=self.coordinate_tolerance,
            rtol=0,
        ):
            raise ValueError(
                "Latitude coordinates do not match the requested "
                "global ERA5 grid"
            )

        if longitude.shape != expected_longitude.shape or not np.allclose(
            longitude,
            expected_longitude,
            atol=self.coordinate_tolerance,
            rtol=0,
        ):
            raise ValueError(
                "Longitude coordinates do not match the requested "
                "global ERA5 grid"
            )

    def load_file(
        self,
        path: str | Path,
        request: ERA5DailyRequest,
    ) -> ERA5LoadedData:
        """Load a single daily file into [T, C, Z, H, W] float32 data."""
        if not isinstance(request, ERA5DailyRequest):
            raise TypeError("request must be an ERA5DailyRequest")

        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)

        with self._open(path) as dataset:
            coordinates = {}

            for coordinate, aliases in _COORDINATE_ALIASES.items():
                variable = self._find_variable(
                    dataset,
                    aliases,
                    f"{coordinate} coordinate",
                )
                if coordinate == "time":
                    coordinates[coordinate] = self._decode_timestamps(
                        variable
                    )
                else:
                    coordinates[coordinate] = np.asarray(
                        variable[:],
                        dtype=np.float64,
                    ).reshape(-1)

            timestamps = coordinates["time"]
            levels = coordinates["level"]
            latitude = coordinates["latitude"]
            longitude = coordinates["longitude"]

            for name, values in (
                ("time", timestamps),
                ("pressure level", levels),
                ("latitude", latitude),
                ("longitude", longitude),
            ):
                if len(values) == 0:
                    raise ValueError(f"{name} coordinate is empty")

            if any(not isinstance(value, datetime) for value in timestamps):
                raise ValueError("Invalid timestamp coordinate")

            if any(
                value.tzinfo is not None and value.utcoffset() is not None
                for value in timestamps
            ):
                raise ValueError("ERA5 timestamps must be naive UTC datetimes")

            expected_timestamps = tuple(
                datetime.combine(request.request_date, datetime.min.time())
                + timedelta(hours=int(item[:2]))
                for item in request.times
            )

            if set(timestamps) != set(expected_timestamps):
                raise ValueError(
                    "File timestamps do not match the daily request: "
                    f"expected {expected_timestamps}, received {timestamps}"
                )

            if len(set(timestamps)) != len(timestamps):
                raise ValueError("Duplicate timestamps in NetCDF file")

            time_order = np.argsort(
                np.asarray(timestamps, dtype="datetime64[us]")
            )
            timestamps = tuple(timestamps[index] for index in time_order)

            if len(set(levels.tolist())) != len(levels):
                raise ValueError("Duplicate pressure levels")

            level_indices = []
            for expected_level in request.pressure_levels:
                matches = np.flatnonzero(
                    np.isclose(levels, expected_level, atol=1e-6, rtol=0)
                )
                if len(matches) != 1:
                    raise ValueError(
                        f"Requested pressure level {expected_level} hPa "
                        "is missing or ambiguous"
                    )
                level_indices.append(int(matches[0]))

            if len(set(latitude.tolist())) != len(latitude):
                raise ValueError("Duplicate latitude coordinates")

            if len(set((longitude % 360.0).tolist())) != len(longitude):
                raise ValueError(
                    "Duplicate longitude coordinates after periodic wrapping"
                )

            latitude_order = np.argsort(latitude)
            normalized_longitude = np.mod(longitude, 360.0)
            longitude_order = np.argsort(normalized_longitude)

            latitude = latitude[latitude_order]
            longitude = normalized_longitude[longitude_order]

            self._validate_grid(latitude, longitude, request)

            channel_arrays = []

            for channel in request.variables:
                aliases = _VARIABLE_ALIASES.get(channel)
                if aliases is None:
                    raise ValueError(
                        f"No NetCDF variable mapping for {channel!r}"
                    )

                variable = self._find_variable(
                    dataset,
                    aliases,
                    f"atmospheric variable {channel!r}",
                )

                dimensions = tuple(variable.dimensions)
                dimension_indices = {}

                for logical_name, accepted_names in _DIMENSION_ALIASES.items():
                    matches = [
                        index
                        for index, dimension in enumerate(dimensions)
                        if dimension in accepted_names
                    ]
                    if len(matches) != 1:
                        raise ValueError(
                            f"Variable {channel!r} must contain exactly "
                            f"one {logical_name} dimension; "
                            f"found dimensions {dimensions}"
                        )
                    dimension_indices[logical_name] = matches[0]

                if len(dimensions) != 4:
                    raise ValueError(
                        f"Variable {channel!r} must have exactly four "
                        f"dimensions; received {dimensions}"
                    )

                raw = np.ma.asarray(variable[:], dtype=np.float32)
                raw = np.asarray(raw.filled(np.nan), dtype=np.float32)

                if raw.ndim != 4:
                    raise ValueError(
                        f"Variable {channel!r} must be four-dimensional"
                    )

                permutation = [
                    dimension_indices[name]
                    for name in ("time", "level", "latitude", "longitude")
                ]
                raw = np.transpose(raw, axes=permutation)

                expected_shape = (
                    len(coordinates["time"]),
                    len(levels),
                    len(coordinates["latitude"]),
                    len(coordinates["longitude"]),
                )

                if raw.shape != expected_shape:
                    raise ValueError(
                        f"Variable {channel!r} shape {raw.shape} does not "
                        f"match coordinate shape {expected_shape}"
                    )

                raw = raw[
                    time_order, :, :, :
                ][:, level_indices, :, :]

                raw = raw[:, :, latitude_order, :]
                raw = raw[:, :, :, longitude_order]

                if not np.isfinite(raw).all():
                    raise ValueError(
                        f"Variable {channel!r} contains missing or "
                        "non-finite values"
                    )

                channel_arrays.append(raw)

            fields = np.stack(channel_arrays, axis=1)
            fields = np.ascontiguousarray(fields, dtype=np.float32)

            return ERA5LoadedData(
                fields=torch.from_numpy(fields),
                timestamps=timestamps,
                pressure_levels=tuple(request.pressure_levels),
                latitude=latitude.copy(),
                longitude=longitude.copy(),
            )
