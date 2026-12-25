"""Integration tests using real, locally generated NetCDF files."""

from datetime import date, datetime
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

try:
    import netCDF4
except ImportError:
    netCDF4 = None

from mini_pangu.era5 import (
    DEFAULT_PRESSURE_LEVELS,
    DEFAULT_TIMES,
    DEFAULT_VARIABLES,
    ERA5DailyRequest,
)
from mini_pangu.era5_loader import ERA5NetCDFLoader


@unittest.skipIf(netCDF4 is None, "netCDF4 is not installed")
class TestERA5NetCDFIntegration(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "synthetic_era5.nc"

        self.request = ERA5DailyRequest(
            request_date=date(2020, 1, 1),
            variables=DEFAULT_VARIABLES,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )

    def tearDown(self):
        self.temp.cleanup()

    def create_file(self, with_expver=False):
        with netCDF4.Dataset(self.path, "w", format="NETCDF4") as dataset:
            dataset.createDimension("valid_time", 4)
            dataset.createDimension("pressure_level", 3)
            dataset.createDimension("latitude", 91)
            dataset.createDimension("longitude", 180)

            if with_expver:
                dataset.createDimension("expver", 2)

            times = dataset.createVariable(
                "valid_time", "i4", ("valid_time",)
            )
            times.units = "hours since 2020-01-01 00:00:00"
            times.calendar = "proleptic_gregorian"
            times[:] = [12, 0, 18, 6]

            levels = dataset.createVariable(
                "pressure_level", "i4", ("pressure_level",)
            )
            levels[:] = [850, 500, 700]

            latitude = dataset.createVariable(
                "latitude", "f4", ("latitude",)
            )
            latitude[:] = np.arange(90, -90.1, -2)

            longitude = dataset.createVariable(
                "longitude", "f4", ("longitude",)
            )
            longitude[:] = np.arange(0, 360, 2)

            if with_expver:
                expver = dataset.createVariable(
                    "expver", "i4", ("expver",)
                )
                expver[:] = [1, 5]

            shape = (4, 3, 91, 180)
            dimensions = (
                ("valid_time", "pressure_level", "latitude", "longitude")
                if not with_expver
                else (
                    "valid_time",
                    "pressure_level",
                    "latitude",
                    "longitude",
                    "expver",
                )
            )

            for index, name in enumerate(("t", "z", "u", "v"), start=1):
                variable = dataset.createVariable(
                    name,
                    "f4",
                    dimensions,
                    fill_value=np.float32(9.96921e36),
                )

                if with_expver:
                    data = np.full(
                        shape + (2,),
                        index * 10,
                        dtype=np.float32,
                    )
                    data[..., 1] = index * 50
                    variable[:] = data
                else:
                    variable[:] = np.full(
                        shape,
                        index,
                        dtype=np.float32,
                    )

    def test_reads_real_netcdf_file(self):
        self.create_file()
        result = ERA5NetCDFLoader().load_file(
            self.path,
            self.request,
        )

        self.assertEqual(
            tuple(result.fields.shape),
            (4, 4, 3, 91, 180),
        )
        self.assertEqual(
            result.timestamps,
            tuple(
                datetime(2020, 1, 1, hour)
                for hour in (0, 6, 12, 18)
            ),
        )
        self.assertEqual(result.fields.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result.fields).all())

    def test_reads_real_netcdf_with_expver(self):
        self.create_file(with_expver=True)
        result = ERA5NetCDFLoader().load_file(
            self.path,
            self.request,
        )

        self.assertTrue(
            np.allclose(result.fields[:, 0].numpy(), 10.0)
        )


if __name__ == "__main__":
    unittest.main()
