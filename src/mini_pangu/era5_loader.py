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
    "expver": ("expver",),
}


@dataclass(frozen=True)
class ERA5LoadedData:
    """One daily ERA5 file converted to [T, C, Z, H, W]."""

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
        if not self.fields.is_floating_point():
            raise TypeError("fields must be floating-point")
        if not torch.isfinite(self.fields).all():
            raise ValueError("fields contain non-finite values")
        if len(self.timestamps) != self.fields.shape[0]:
            raise ValueError("Timestamp count does not match tensor")
        if len(self.pressure_levels) != self.fields.shape[2]:
            raise ValueError("Pressure-level count does not match tensor")
        if len(self.latitude) != self.fields.shape[3]:
            raise ValueError("Latitude count does not match tensor")
        if len(self.longitude) != self.fields.shape[4]:
            raise ValueError("Longitude count does not match tensor")


class ERA5NetCDFLoader:
    """Load one daily ERA5 pressure-level NetCDF file.

    netCDF4 is imported lazily. An alternative dataset opener can be
    injected for testing.

    If an expver dimension is present, expver=1 is preferred and
    expver=5 supplies fallback values where expver=1 is missing.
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
        if calendar not in (
            "standard",
            "gregorian",
            "proleptic_gregorian",
        ):
            raise ValueError(
                f"Unsupported ERA5 time calendar: {calendar!r}"
            )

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

    @staticmethod
    def _dimension_indices(variable, channel):
        dimensions = tuple(variable.dimensions)

        if len(dimensions) not in (4, 5):
            raise ValueError(
                f"Variable {channel!r} must have four dimensions, "
                "or five when expver is present"
            )

        result = {}
        for logical_name, accepted_names in _DIMENSION_ALIASES.items():
            matches = [
                index
                for index, dimension in enumerate(dimensions)
                if dimension in accepted_names
            ]

            if logical_name == "expver" and not matches:
                continue

            if len(matches) != 1:
                if logical_name == "expver":
                    raise ValueError(
                        f"Variable {channel!r} has ambiguous expver dimension"
                    )
                raise ValueError(
                    f"Variable {channel!r} must contain exactly one "
                    f"{logical_name} dimension; found {dimensions}"
                )

            result[logical_name] = matches[0]

        if len(result) not in (4, 5):
            raise ValueError(f"Invalid dimensions for {channel!r}")

        if len(set(result.values())) != len(dimensions):
            raise ValueError(
                f"Variable {channel!r} has duplicate or unexpected dimensions"
            )

        return dimensions, result

    @staticmethod
    def _validate_coordinate_dimensions(variable, logical_name):
        dimensions = tuple(variable.dimensions)
        accepted_names = _DIMENSION_ALIASES[logical_name]

        if len(dimensions) != 1 or dimensions[0] not in accepted_names:
            raise ValueError(
                f"{logical_name} coordinate must have exactly one "
                f"matching dimension from {accepted_names}; "
                f"found {dimensions}"
            )

    @staticmethod
    def _merge_expver(raw, expver_values):
        """Prefer expver 1 and fill its missing cells from expver 5."""
        values = np.asarray(expver_values).reshape(-1)

        if len(values) != raw.shape[-1]:
            raise ValueError("expver coordinate size does not match data")

        if len(set(values.tolist())) != len(values):
            raise ValueError("Duplicate expver coordinate values")

        if any(value not in (1, 5) for value in values.tolist()):
            raise ValueError(
                f"Unsupported expver values: {values.tolist()}"
            )

        if len(values) == 1:
            return raw[..., 0]

        if len(values) != 2 or set(values.tolist()) != {1, 5}:
            raise ValueError(
                "Expected one expver value or the pair (1, 5)"
            )

        indices = {
            int(value): index
            for index, value in enumerate(values)
        }

        final = raw[..., indices[1]]
        preliminary = raw[..., indices[5]]

        merged = np.where(
            np.isfinite(final),
            final,
            preliminary,
        )

        return np.asarray(merged, dtype=np.float32)

    def validate_file(
        self,
        path: str | Path,
        request: ERA5DailyRequest,
    ) -> None:
        """Validate request compatibility without loading atmospheric data."""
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
                self._validate_coordinate_dimensions(variable, coordinate)
                if coordinate == "time":
                    coordinates[coordinate] = self._decode_timestamps(
                        variable
                    )
                else:
                    values = np.asarray(
                        variable[:],
                        dtype=np.float64,
                    ).reshape(-1)
                    if not np.isfinite(values).all():
                        raise ValueError(
                            f"{coordinate} coordinate contains non-finite values"
                        )
                    coordinates[coordinate] = values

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
                datetime.combine(
                    request.request_date,
                    datetime.strptime(item, "%H:%M").time(),
                )
                for item in request.times
            )
            if set(timestamps) != set(expected_timestamps):
                raise ValueError(
                    "File timestamps do not match the daily request: "
                    f"expected {expected_timestamps}, received {timestamps}"
                )
            if len(set(timestamps)) != len(timestamps):
                raise ValueError("Duplicate timestamps in NetCDF file")

            if len(set(levels.tolist())) != len(levels):
                raise ValueError("Duplicate pressure levels")
            for expected_level in request.pressure_levels:
                matches = np.flatnonzero(
                    np.isclose(levels, expected_level, atol=1e-6, rtol=0)
                )
                if len(matches) != 1:
                    raise ValueError(
                        f"Requested pressure level {expected_level} hPa "
                        "is missing or ambiguous"
                    )

            if len(set(latitude.tolist())) != len(latitude):
                raise ValueError("Duplicate latitude coordinates")

            normalized_longitude = np.mod(longitude, 360.0)
            if len(set(normalized_longitude.tolist())) != len(longitude):
                raise ValueError(
                    "Duplicate longitude coordinates after periodic wrapping"
                )

            self._validate_grid(
                np.sort(latitude),
                np.sort(normalized_longitude),
                request,
            )

            expected_sizes = {
                "time": len(timestamps),
                "level": len(levels),
                "latitude": len(latitude),
                "longitude": len(longitude),
            }
            expver_coordinate = None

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
                dimensions, indices = self._dimension_indices(
                    variable,
                    channel,
                )

                for logical_name, index in indices.items():
                    if logical_name == "expver":
                        continue
                    if variable.shape[index] != expected_sizes[logical_name]:
                        raise ValueError(
                            f"Variable {channel!r} shape {variable.shape} "
                            f"does not match its {logical_name} coordinate"
                        )

                if "expver" in indices:
                    expver_variable = self._find_variable(
                        dataset,
                        _DIMENSION_ALIASES["expver"],
                        "expver coordinate",
                    )
                    self._validate_coordinate_dimensions(
                        expver_variable,
                        "expver",
                    )
                    current_expver = np.asarray(
                        expver_variable[:]
                    ).reshape(-1)

                    if len(current_expver) != variable.shape[indices["expver"]]:
                        raise ValueError(
                            f"Variable {channel!r} expver dimension size "
                            "does not match its coordinate"
                        )
                    if (
                        len(current_expver) == 0
                        or len(set(current_expver.tolist())) != len(current_expver)
                        or any(value not in (1, 5) for value in current_expver)
                        or (
                            len(current_expver) == 2
                            and set(current_expver.tolist()) != {1, 5}
                        )
                        or len(current_expver) > 2
                    ):
                        raise ValueError(
                            f"Invalid expver coordinate: {current_expver.tolist()}"
                        )

                    if expver_coordinate is None:
                        expver_coordinate = current_expver
                    elif not np.array_equal(
                        expver_coordinate,
                        current_expver,
                    ):
                        raise ValueError(
                            "Atmospheric variables have inconsistent "
                            "expver coordinates"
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
                    values = np.asarray(
                        variable[:],
                        dtype=np.float64,
                    ).reshape(-1)
                    if not np.isfinite(values).all():
                        raise ValueError(
                            f"{coordinate} coordinate contains non-finite values"
                        )
                    coordinates[coordinate] = values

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
                datetime.combine(
                    request.request_date,
                    datetime.strptime(item, "%H:%M").time(),
                )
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

            normalized_longitude = np.mod(longitude, 360.0)
            if len(set(normalized_longitude.tolist())) != len(longitude):
                raise ValueError(
                    "Duplicate longitude coordinates after periodic wrapping"
                )

            latitude_order = np.argsort(latitude)
            longitude_order = np.argsort(normalized_longitude)

            latitude = latitude[latitude_order]
            longitude = normalized_longitude[longitude_order]

            self._validate_grid(latitude, longitude, request)

            expver_coordinate = None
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

                dimensions, dimension_indices = self._dimension_indices(
                    variable,
                    channel,
                )

                canonical_names = [
                    "time",
                    "level",
                    "latitude",
                    "longitude",
                ]

                permutation = [
                    dimension_indices[name]
                    for name in canonical_names
                ]

                has_expver = "expver" in dimension_indices
                if has_expver:
                    permutation.append(dimension_indices["expver"])

                masked = np.ma.asarray(variable[:], dtype=np.float32)
                raw = np.asarray(
                    masked.filled(np.nan),
                    dtype=np.float32,
                )
                raw = np.transpose(raw, axes=permutation)

                expected_shape = (
                    len(coordinates["time"]),
                    len(levels),
                    len(coordinates["latitude"]),
                    len(coordinates["longitude"]),
                )

                if raw.shape[:4] != expected_shape:
                    raise ValueError(
                        f"Variable {channel!r} shape {raw.shape} does not "
                        f"match coordinate shape {expected_shape}"
                    )

                if has_expver:
                    expver_variable = self._find_variable(
                        dataset,
                        _DIMENSION_ALIASES["expver"],
                        "expver coordinate",
                    )
                    current_expver = np.asarray(
                        expver_variable[:]
                    ).reshape(-1)

                    if expver_coordinate is None:
                        expver_coordinate = current_expver
                    elif not np.array_equal(
                        expver_coordinate,
                        current_expver,
                    ):
                        raise ValueError(
                            "Atmospheric variables have inconsistent "
                            "expver coordinates"
                        )

                    raw = self._merge_expver(raw, current_expver)

                raw = raw[
                    time_order, :, :, :
                ][:, level_indices, :, :]

                raw = raw[:, :, latitude_order, :]
                raw = raw[:, :, :, longitude_order]

                if not np.isfinite(raw).all():
                    raise ValueError(
                        f"Variable {channel!r} contains missing or "
                        "non-finite values after expver resolution"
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
