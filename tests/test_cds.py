"""Offline tests for the CDS ERA5 retrieval adapter."""

from datetime import date
from pathlib import Path
import tempfile
import unittest

import numpy as np
import xarray as xr

from mini_pangu.era5 import (
    CDSERA5DataSource,
    ERA5DailyRequest,
    DEFAULT_VARIABLES,
    DEFAULT_PRESSURE_LEVELS,
    DEFAULT_TIMES,
)


NETCDF_SIGNATURE = b"CDF\x01" + b"\x00" * 5


class FakeCDSClient:
    def __init__(self, outcomes=None):
        self.outcomes = list(outcomes or ["success"])
        self.calls = []

    def retrieve(self, dataset, request, target):
        self.calls.append((dataset, request, target))
        outcome = self.outcomes.pop(0) if self.outcomes else "success"

        if isinstance(outcome, Exception):
            raise outcome

        if outcome == "invalid":
            Path(target).write_bytes(b"invalid")
            return

        Path(target).write_bytes(NETCDF_SIGNATURE + b"test-data")


class TestCDSERA5DataSource(unittest.TestCase):

    def setUp(self):
        self.request = ERA5DailyRequest(
            request_date=date(2020, 1, 1),
            variables=DEFAULT_VARIABLES,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.destination = self.root / "era5.nc"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def make_source(self, client, **kwargs):
        return CDSERA5DataSource(
            client=client,
            sleeper=lambda _: None,
            **kwargs,
        )

    def write_valid_cache(self, request=None):
        request = request or self.request
        latitude = np.arange(-90.0, 90.1, request.grid[0])
        longitude = np.arange(0.0, 360.0, request.grid[1])
        times = np.asarray(
            [
                f"{request.request_date.isoformat()}T{time}"
                for time in request.times
            ],
            dtype="datetime64[ns]",
        )
        shape = (
            len(times),
            len(request.pressure_levels),
            len(latitude),
            len(longitude),
        )
        dataset = xr.Dataset(
            {
                variable: (
                    ("time", "level", "latitude", "longitude"),
                    np.ones(shape, dtype=np.float32),
                )
                for variable in request.variables
            },
            coords={
                "time": times,
                "level": list(request.pressure_levels),
                "latitude": latitude,
                "longitude": longitude,
            },
        )
        dataset.to_netcdf(self.destination, engine="netcdf4")

    def test_successful_retrieval(self):
        client = FakeCDSClient()
        source = self.make_source(client)

        result = source.retrieve(self.request, self.destination)

        self.assertEqual(result, self.destination)
        self.assertTrue(self.destination.is_file())
        self.assertTrue(self.destination.read_bytes().startswith(b"CDF"))
        self.assertEqual(len(client.calls), 1)

    def test_uses_correct_dataset(self):
        client = FakeCDSClient()
        self.make_source(client).retrieve(self.request, self.destination)

        self.assertEqual(
            client.calls[0][0],
            "reanalysis-era5-pressure-levels",
        )

    def test_uses_planned_request_payload(self):
        client = FakeCDSClient()
        self.make_source(client).retrieve(self.request, self.destination)

        self.assertEqual(
            client.calls[0][1],
            self.request.to_cds_api_request(),
        )

    def test_existing_request_compatible_file_is_reused(self):
        self.write_valid_cache()
        client = FakeCDSClient()

        result = self.make_source(client).retrieve(
            self.request,
            self.destination,
        )

        self.assertEqual(result, self.destination)
        self.assertEqual(len(client.calls), 0)

    def test_existing_file_for_different_date_is_rejected(self):
        self.write_valid_cache()
        client = FakeCDSClient()
        request = ERA5DailyRequest(
            request_date=date(2020, 1, 2),
            variables=self.request.variables,
            pressure_levels=self.request.pressure_levels,
            times=self.request.times,
            grid=self.request.grid,
        )

        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.make_source(client).retrieve(request, self.destination)

        self.assertEqual(len(client.calls), 0)

    def test_existing_invalid_file_is_rejected(self):
        self.destination.write_bytes(b"invalid")
        client = FakeCDSClient()

        with self.assertRaises(ValueError):
            self.make_source(client).retrieve(
                self.request,
                self.destination,
            )

        self.assertEqual(len(client.calls), 0)

    def test_existing_signature_only_file_is_rejected(self):
        self.destination.write_bytes(NETCDF_SIGNATURE + b"existing")
        client = FakeCDSClient()

        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.make_source(client).retrieve(
                self.request,
                self.destination,
            )

        self.assertEqual(len(client.calls), 0)

    def test_overwrite_replaces_existing_file(self):
        self.destination.write_bytes(NETCDF_SIGNATURE + b"old")
        client = FakeCDSClient()

        self.make_source(client, overwrite=True).retrieve(
            self.request,
            self.destination,
        )

        self.assertNotIn(b"old", self.destination.read_bytes())
        self.assertIn(b"test-data", self.destination.read_bytes())

    def test_retries_after_client_failure(self):
        client = FakeCDSClient([
            RuntimeError("temporary failure"),
            "success",
        ])

        self.make_source(client).retrieve(
            self.request,
            self.destination,
        )

        self.assertEqual(len(client.calls), 2)
        self.assertTrue(self.destination.exists())

    def test_retries_after_invalid_download(self):
        client = FakeCDSClient(["invalid", "success"])

        self.make_source(client).retrieve(
            self.request,
            self.destination,
        )

        self.assertEqual(len(client.calls), 2)
        self.assertTrue(self.destination.read_bytes().startswith(b"CDF"))

    def test_exhausted_retries_raise_runtime_error(self):
        client = FakeCDSClient([
            RuntimeError("failure one"),
            RuntimeError("failure two"),
        ])

        source = self.make_source(client, max_attempts=2)

        with self.assertRaises(RuntimeError):
            source.retrieve(self.request, self.destination)

        self.assertEqual(len(client.calls), 2)
        self.assertFalse(self.destination.exists())

    def test_failed_overwrite_preserves_original_file(self):
        original = NETCDF_SIGNATURE + b"original"
        self.destination.write_bytes(original)

        client = FakeCDSClient([
            RuntimeError("failure"),
            RuntimeError("failure"),
        ])

        source = self.make_source(
            client,
            max_attempts=2,
            overwrite=True,
        )

        with self.assertRaises(RuntimeError):
            source.retrieve(self.request, self.destination)

        self.assertEqual(self.destination.read_bytes(), original)

    def test_temporary_files_are_removed_after_failure(self):
        client = FakeCDSClient([
            RuntimeError("failure"),
            RuntimeError("failure"),
        ])

        source = self.make_source(client, max_attempts=2)

        with self.assertRaises(RuntimeError):
            source.retrieve(self.request, self.destination)

        self.assertEqual(list(self.root.glob(".*.nc")), [])

    def test_destination_directory_is_created(self):
        nested = self.root / "nested" / "data.nc"
        client = FakeCDSClient()

        self.make_source(client).retrieve(self.request, nested)

        self.assertTrue(nested.is_file())

    def test_invalid_request_type_is_rejected(self):
        source = self.make_source(FakeCDSClient())

        with self.assertRaises(TypeError):
            source.retrieve("invalid", self.destination)

    def test_invalid_attempt_count_is_rejected(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    CDSERA5DataSource(
                        client=FakeCDSClient(),
                        max_attempts=value,
                    )

    def test_negative_retry_delay_is_rejected(self):
        with self.assertRaises(ValueError):
            CDSERA5DataSource(
                client=FakeCDSClient(),
                retry_delay_seconds=-1,
            )

    def test_non_boolean_overwrite_is_rejected(self):
        with self.assertRaises(TypeError):
            CDSERA5DataSource(
                client=FakeCDSClient(),
                overwrite=1,
            )


if __name__ == "__main__":
    unittest.main()
