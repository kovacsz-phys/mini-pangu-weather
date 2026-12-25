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

    def __getitem__(self, key):
        return self.data[key]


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
