"""Offline tests for ERA5 NetCDF loading and coordinate normalization."""

from datetime import date, datetime, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mini_pangu.era5 import (
    DEFAULT_PRESSURE_LEVELS,
    DEFAULT_TIMES,
    DEFAULT_VARIABLES,
    ERA5DailyRequest,
)
from mini_pangu.era5_loader import ERA5LoadedData, ERA5NetCDFLoader


class FakeVariable:
    def __init__(self, data, dimensions=(), units=None):
        self.data = np.asarray(data)
        self.dimensions = tuple(dimensions)
        self.units = units

    @property
    def shape(self):
        return self.data.shape

    def __getitem__(self, key):
        return self.data[key]


class MetadataOnlyVariable(FakeVariable):
    """Expose variable metadata but fail if atmospheric values are read."""

    @property
    def shape(self):
        return self.data.shape

    def __getitem__(self, key):
        raise AssertionError("Atmospheric data must not be read")


class FakeDataset:
    def __init__(self, variables):
        self.variables = variables

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestERA5NetCDFLoader(unittest.TestCase):

    def setUp(self):
        self.request = ERA5DailyRequest(
            request_date=date(2020, 1, 1),
            variables=DEFAULT_VARIABLES,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )

        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "era5.nc"
        self.path.write_bytes(b"synthetic test file")

        self.latitude_desc = np.arange(90.0, -90.1, -2.0)
        self.longitude = np.arange(0.0, 360.0, 2.0)
        self.levels = np.array([850, 500, 700])
        self.timestamps = np.array([
            datetime(2020, 1, 1, hour)
            for hour in (12, 0, 18, 6)
        ], dtype=object)

        self.base = self._make_variables()

    def tearDown(self):
        self.temp.cleanup()

    def _make_variables(self):
        variables = {
            "valid_time": FakeVariable(
                self.timestamps,
                ("valid_time",),
            ),
            "pressure_level": FakeVariable(
                self.levels,
                ("pressure_level",),
            ),
            "latitude": FakeVariable(
                self.latitude_desc,
                ("latitude",),
            ),
            "longitude": FakeVariable(
                self.longitude,
                ("longitude",),
            ),
        }

        shape = (
            len(self.timestamps),
            len(self.levels),
            len(self.latitude_desc),
            len(self.longitude),
        )

        for channel_index, name in enumerate(("t", "z", "u", "v")):
            data = np.full(
                shape,
                channel_index + 1,
                dtype=np.float32,
            )
            variables[name] = FakeVariable(
                data,
                (
                    "valid_time",
                    "pressure_level",
                    "latitude",
                    "longitude",
                ),
            )

        return variables

    def make_loader(self, variables=None):
        dataset = FakeDataset(
            self.base if variables is None else variables
        )
        return ERA5NetCDFLoader(
            dataset_opener=lambda _: dataset
        )

    def test_validate_file_rejects_mismatched_coordinate_dimensions(self):
        coordinate_names = {
            "valid_time": "time",
            "pressure_level": "level",
            "latitude": "latitude",
            "longitude": "longitude",
        }

        for variable_name, logical_name in coordinate_names.items():
            with self.subTest(coordinate=variable_name):
                variables = dict(self.base)
                original = variables[variable_name]
                variables[variable_name] = FakeVariable(
                    original.data,
                    ("unrelated_dimension",),
                    original.units,
                )

                with self.assertRaisesRegex(ValueError, "coordinate"):
                    self.make_loader(variables).validate_file(
                        self.path,
                        self.request,
                    )

    def test_validate_file_rejects_mismatched_expver_dimension(self):
        variables = dict(self.base)
        original = variables["t"]
        variables["t"] = MetadataOnlyVariable(
            original.data[..., np.newaxis],
            original.dimensions + ("expver",),
            original.units,
        )
        variables["expver"] = FakeVariable(
            np.array([1]),
            ("unrelated_dimension",),
        )

        with self.assertRaisesRegex(ValueError, "expver coordinate"):
            self.make_loader(variables).validate_file(
                self.path,
                self.request,
            )

    def test_validate_file_rejects_multidimensional_coordinate(self):
        variables = dict(self.base)
        original = variables["latitude"]
        variables["latitude"] = FakeVariable(
            np.stack((original.data, original.data), axis=1),
            ("latitude", "extra_dimension"),
            original.units,
        )

        with self.assertRaisesRegex(ValueError, "coordinate"):
            self.make_loader(variables).validate_file(
                self.path,
                self.request,
            )

    def test_validate_file_does_not_read_atmospheric_data(self):
        variables = dict(self.base)

        for name in ("t", "z", "u", "v"):
            variable = variables[name]
            variables[name] = MetadataOnlyVariable(
                variable.data,
                variable.dimensions,
                variable.units,
            )

        self.make_loader(variables).validate_file(
            self.path,
            self.request,
        )

    def test_validate_file_rejects_incompatible_variable_shape(self):
        variables = dict(self.base)
        variables["t"] = MetadataOnlyVariable(
            np.empty((4, 3, 91, 179), dtype=np.float32),
            (
                "valid_time",
                "pressure_level",
                "latitude",
                "longitude",
            ),
        )

        with self.assertRaisesRegex(ValueError, "shape"):
            self.make_loader(variables).validate_file(
                self.path,
                self.request,
            )

    def test_loads_expected_tensor_shape(self):
        result = self.make_loader().load_file(self.path, self.request)

        self.assertEqual(
            tuple(result.fields.shape),
            (4, 4, 3, 91, 180),
        )
        self.assertEqual(result.fields.dtype, torch.float32)

    def test_returns_expected_channel_order(self):
        result = self.make_loader().load_file(self.path, self.request)

        for channel in range(4):
            self.assertTrue(
                torch.all(result.fields[:, channel] == channel + 1)
            )

    def test_sorts_timestamps_chronologically(self):
        result = self.make_loader().load_file(self.path, self.request)

        self.assertEqual(
            result.timestamps,
            tuple(
                datetime(2020, 1, 1, hour)
                for hour in (0, 6, 12, 18)
            ),
        )

    def test_sorts_pressure_levels_into_request_order(self):
        result = self.make_loader().load_file(self.path, self.request)

        self.assertEqual(
            result.pressure_levels,
            DEFAULT_PRESSURE_LEVELS,
        )

    def test_sorts_latitude_south_to_north(self):
        result = self.make_loader().load_file(self.path, self.request)

        self.assertAlmostEqual(result.latitude[0], -90.0)
        self.assertAlmostEqual(result.latitude[-1], 90.0)
        self.assertTrue(np.all(np.diff(result.latitude) > 0))

    def test_longitude_is_sorted_and_periodic(self):
        result = self.make_loader().load_file(self.path, self.request)

        self.assertAlmostEqual(result.longitude[0], 0.0)
        self.assertAlmostEqual(result.longitude[-1], 358.0)
        self.assertTrue(np.all(np.diff(result.longitude) > 0))

    def test_accepts_long_variable_names(self):
        variables = dict(self.base)
        for short, long_name in zip(
            ("t", "z", "u", "v"),
            DEFAULT_VARIABLES,
        ):
            variables[long_name] = variables.pop(short)

        result = self.make_loader(variables).load_file(
            self.path,
            self.request,
        )
        self.assertEqual(result.fields.shape[1], 4)

    def test_rejects_missing_variable(self):
        variables = dict(self.base)
        del variables["u"]

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_rejects_missing_pressure_level(self):
        variables = dict(self.base)
        variables["pressure_level"] = FakeVariable(
            [500, 700],
            ("pressure_level",),
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_rejects_wrong_timestamp_set(self):
        variables = dict(self.base)
        variables["valid_time"] = FakeVariable(
            [
                datetime(2020, 1, 1, hour)
                for hour in (0, 6, 12, 17)
            ],
            ("valid_time",),
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_rejects_duplicate_timestamps(self):
        variables = dict(self.base)
        variables["valid_time"] = FakeVariable(
            [
                datetime(2020, 1, 1, hour)
                for hour in (0, 6, 6, 18)
            ],
            ("valid_time",),
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_daily_request_rejects_invalid_or_duplicate_times(self):
        for times in (
            ("00:00", "00:00"),
            ("24:00",),
            ("00:60",),
            ("00:30",),
            ("0:00",),
            ("invalid",),
        ):
            with self.subTest(times=times):
                with self.assertRaises(ValueError):
                    ERA5DailyRequest(
                        request_date=self.request.request_date,
                        variables=self.request.variables,
                        pressure_levels=self.request.pressure_levels,
                        times=times,
                        grid=self.request.grid,
                    )

    def test_rejects_wrong_global_grid(self):
        variables = dict(self.base)
        variables["latitude"] = FakeVariable(
            np.arange(90.0, -88.0, -2.0),
            ("latitude",),
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_rejects_non_finite_data(self):
        variables = dict(self.base)
        values = self.base["t"].data.copy()
        values[0, 0, 0, 0] = np.nan
        variables["t"] = FakeVariable(
            values,
            self.base["t"].dimensions,
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_rejects_unexpected_extra_dimension(self):
        variables = dict(self.base)
        values = self.base["t"].data[np.newaxis, ...]
        variables["t"] = FakeVariable(
            values,
            ("expver", "valid_time", "pressure_level",
             "latitude", "longitude"),
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            self.make_loader().load_file(
                self.path.with_name("missing.nc"),
                self.request,
            )

    def test_rejects_invalid_request(self):
        with self.assertRaises(TypeError):
            self.make_loader().load_file(self.path, "invalid")

    def test_result_checks_tensor_rank(self):
        with self.assertRaises(ValueError):
            ERA5LoadedData(
                fields=torch.zeros(2, 3),
                timestamps=(),
                pressure_levels=(),
                latitude=np.array([]),
                longitude=np.array([]),
            )

    def test_loader_rejects_invalid_tolerance(self):
        with self.assertRaises(ValueError):
            ERA5NetCDFLoader(coordinate_tolerance=0)


    def test_expver_1_is_preferred_over_expver_5(self):
        variables = dict(self.base)
        original = self.base["t"].data

        final = original.copy()
        preliminary = original.copy()
        final[:] = 11.0
        preliminary[:] = 55.0

        variables["expver"] = FakeVariable(
            [5, 1],
            ("expver",),
        )
        variables["t"] = FakeVariable(
            np.stack([preliminary, final], axis=-1),
            (
                "valid_time",
                "pressure_level",
                "latitude",
                "longitude",
                "expver",
            ),
        )

        result = self.make_loader(variables).load_file(
            self.path,
            self.request,
        )

        self.assertTrue(torch.all(result.fields[:, 0] == 11.0))

    def test_expver_5_fills_missing_expver_1_cells(self):
        variables = dict(self.base)
        final = np.full(
            (4, 3, 91, 180),
            11.0,
            dtype=np.float32,
        )
        preliminary = np.full_like(final, 55.0)

        final[..., 0, 0] = np.nan

        variables["expver"] = FakeVariable(
            [1, 5],
            ("expver",),
        )
        variables["t"] = FakeVariable(
            np.stack([final, preliminary], axis=-1),
            (
                "valid_time",
                "pressure_level",
                "latitude",
                "longitude",
                "expver",
            ),
        )

        result = self.make_loader(variables).load_file(
            self.path,
            self.request,
        )

        # Original latitude index 0 becomes the last index after the
        # loader sorts latitude coordinates south-to-north.
        self.assertTrue(
            torch.all(result.fields[:, 0, :, -1, 0] == 55.0)
        )
        self.assertTrue(
            torch.all(result.fields[:, 0, :, :-1, 0] == 11.0)
        )
        self.assertTrue(
            torch.all(result.fields[:, 0, :, :, 1:] == 11.0)
        )

    def test_expver_dimension_with_single_version_is_supported(self):
        variables = dict(self.base)
        values = self.base["t"].data[..., np.newaxis]

        variables["expver"] = FakeVariable(
            [1],
            ("expver",),
        )
        variables["t"] = FakeVariable(
            values,
            (
                "valid_time",
                "pressure_level",
                "latitude",
                "longitude",
                "expver",
            ),
        )

        result = self.make_loader(variables).load_file(
            self.path,
            self.request,
        )
        self.assertEqual(tuple(result.fields.shape), (4, 4, 3, 91, 180))

    def test_expver_missing_all_versions_is_rejected(self):
        variables = dict(self.base)
        final = np.full((4, 3, 91, 180), np.nan, dtype=np.float32)
        preliminary = np.full_like(final, np.nan)

        variables["expver"] = FakeVariable(
            [1, 5],
            ("expver",),
        )
        variables["t"] = FakeVariable(
            np.stack([final, preliminary], axis=-1),
            (
                "valid_time",
                "pressure_level",
                "latitude",
                "longitude",
                "expver",
            ),
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_unsupported_expver_value_is_rejected(self):
        variables = dict(self.base)
        values = self.base["t"].data[..., np.newaxis]

        variables["expver"] = FakeVariable(
            [9],
            ("expver",),
        )
        variables["t"] = FakeVariable(
            values,
            (
                "valid_time",
                "pressure_level",
                "latitude",
                "longitude",
                "expver",
            ),
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )

    def test_missing_expver_coordinate_is_rejected(self):
        variables = dict(self.base)
        values = self.base["t"].data[..., np.newaxis]

        variables["t"] = FakeVariable(
            values,
            (
                "valid_time",
                "pressure_level",
                "latitude",
                "longitude",
                "expver",
            ),
        )

        with self.assertRaises(ValueError):
            self.make_loader(variables).load_file(
                self.path,
                self.request,
            )


if __name__ == "__main__":
    unittest.main()
