"""Offline tests for the Google ARCO ERA5 retrieval adapter."""

from datetime import date
from pathlib import Path
import errno
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

from mini_pangu.arco import ARCOERA5DataSource
from mini_pangu.era5 import ERA5DailyRequest
from mini_pangu.era5_loader import ERA5NetCDFLoader


class TestARCOERA5DataSource(unittest.TestCase):

    def setUp(self):
        self.request = ERA5DailyRequest(
            request_date=date(2020, 1, 1),
            variables=("temperature",),
            pressure_levels=(500,),
            times=("00:00",),
            grid=(2.0, 2.0),
        )
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.destination = Path(self.temporary_directory.name) / "era5.nc"

        latitude = np.arange(90.0, -90.0001, -0.25)
        longitude = np.arange(0.0, 360.0, 0.25)

        values = np.ones(
            (1, 1, len(latitude), len(longitude)),
            dtype=np.float32,
        )

        self.dataset = xr.Dataset(
            {
                "temperature": (
                    ("time", "level", "latitude", "longitude"),
                    values,
                )
            },
            coords={
                "time": np.array(["2020-01-01T00:00"], dtype="datetime64[ns]"),
                "level": [500],
                "latitude": latitude,
                "longitude": longitude,
            },
        )

        self.open_calls = []
        self.progress_events = []

        def opener(url):
            self.open_calls.append(url)
            return self.dataset

        self.source = ARCOERA5DataSource(
            dataset_opener=opener,
            sleeper=lambda _: None,
            progress_callback=lambda *event: self.progress_events.append(event),
        )

    def tearDown(self):
        self.source.close()
        self.temporary_directory.cleanup()

    def test_grid_strides(self):
        self.assertEqual(
            self.source._grid_strides(self.request),
            (8, 8),
        )

    def test_retrieval_produces_loader_compatible_file(self):
        result = self.source.retrieve(self.request, self.destination)

        self.assertEqual(result, self.destination)
        self.assertTrue(self.destination.is_file())

        loaded = ERA5NetCDFLoader().load_file(
            self.destination,
            self.request,
        )

        self.assertEqual(tuple(loaded.fields.shape), (1, 1, 1, 91, 180))
        self.assertTrue(np.isfinite(loaded.fields.numpy()).all())
        self.assertTrue(np.allclose(loaded.fields.numpy(), 1.0))
        self.assertEqual(loaded.pressure_levels, (500,))
        self.assertEqual(len(loaded.timestamps), 1)
        self.assertTrue(np.allclose(loaded.latitude, np.arange(-90, 91, 2)))
        self.assertTrue(np.allclose(loaded.longitude, np.arange(0, 360, 2)))

    def test_progress_callback_reports_loading_and_completion(self):
        self.source.retrieve(self.request, self.destination)

        self.assertEqual(
            [(event[0], event[1]) for event in self.progress_events],
            [(0, 1), (1, 1), (1, 1)],
        )
        self.assertIn("Loaded temperature", self.progress_events[1][2])
        self.assertIn("NetCDF file written", self.progress_events[2][2])

    def test_transient_io_error_is_retried(self):
        calls = []

        def opener(url):
            calls.append(url)
            if len(calls) == 1:
                raise OSError(errno.ECONNRESET, "temporary network failure")
            return self.dataset

        source = ARCOERA5DataSource(
            dataset_opener=opener,
            max_attempts=2,
            retry_delay_seconds=0,
            sleeper=lambda _: None,
        )
        try:
            source.retrieve(self.request, self.destination)
        finally:
            source.close()

        self.assertEqual(len(calls), 2)
        self.assertTrue(self.destination.is_file())

    def test_lazy_read_failure_discards_dataset_before_retry(self):
        class FailingArray:
            def __init__(self, array):
                self.array = array

            def sel(self, **kwargs):
                self.array = self.array.sel(**kwargs)
                return self

            def isel(self, **kwargs):
                self.array = self.array.isel(**kwargs)
                return self

            def transpose(self, *args, **kwargs):
                self.array = self.array.transpose(*args, **kwargs)
                return self

            def load(self):
                raise OSError(
                    errno.ECONNRESET,
                    "connection lost during lazy read",
                )

        class FailingDataset:
            def __init__(self, dataset):
                self.dataset = dataset
                self.closed = False

            def __getitem__(self, name):
                return FailingArray(self.dataset[name])

            def close(self):
                self.closed = True

        first_dataset = FailingDataset(self.dataset)
        calls = []

        def opener(url):
            calls.append(url)
            if len(calls) == 1:
                return first_dataset
            return self.dataset

        source = ARCOERA5DataSource(
            dataset_opener=opener,
            max_attempts=2,
            retry_delay_seconds=0,
            sleeper=lambda _: None,
        )
        try:
            source.retrieve(self.request, self.destination)
        finally:
            source.close()

        self.assertEqual(len(calls), 2)
        self.assertTrue(first_dataset.closed)
        self.assertTrue(self.destination.is_file())

    def test_permanent_io_error_is_not_retried(self):
        calls = []

        def opener(url):
            calls.append(url)
            raise OSError(errno.ENOSPC, "disk is full")

        source = ARCOERA5DataSource(
            dataset_opener=opener,
            max_attempts=3,
            retry_delay_seconds=0,
            sleeper=lambda _: None,
        )
        try:
            with self.assertRaises(RuntimeError) as context:
                source.retrieve(self.request, self.destination)
        finally:
            source.close()

        self.assertIsInstance(context.exception.__cause__, OSError)
        self.assertEqual(len(calls), 1)
        self.assertFalse(self.destination.exists())
        self.assertEqual(
            list(self.destination.parent.glob(".era5.*.nc")),
            [],
        )

    def test_progress_callback_failure_is_not_retried(self):
        calls = []

        def opener(url):
            calls.append(url)
            return self.dataset

        def failing_callback(completed, total, message):
            if message.startswith("Loaded "):
                raise RuntimeError("display failed")

        source = ARCOERA5DataSource(
            dataset_opener=opener,
            max_attempts=3,
            retry_delay_seconds=0,
            sleeper=lambda _: None,
            progress_callback=failing_callback,
        )
        try:
            with self.assertRaises(RuntimeError):
                source.retrieve(self.request, self.destination)
        finally:
            source.close()

        self.assertEqual(len(calls), 1)
        self.assertFalse(self.destination.exists())
        self.assertEqual(
            list(self.destination.parent.glob(".era5.*.nc")),
            [],
        )

    def test_retry_progress_callback_failure_is_wrapped(self):
        calls = []

        def opener(url):
            calls.append(url)
            raise OSError(errno.ECONNRESET, "temporary network failure")

        def failing_callback(completed, total, message):
            if message.startswith("Attempt 1 failed:"):
                raise RuntimeError("retry notification failed")

        source = ARCOERA5DataSource(
            dataset_opener=opener,
            max_attempts=3,
            retry_delay_seconds=0,
            sleeper=lambda _: None,
            progress_callback=failing_callback,
        )
        try:
            with self.assertRaises(RuntimeError) as context:
                source.retrieve(self.request, self.destination)
        finally:
            source.close()

        self.assertEqual(len(calls), 1)
        self.assertEqual(
            type(context.exception.__cause__).__name__,
            "_ProgressCallbackError",
        )
        self.assertFalse(self.destination.exists())
        self.assertEqual(
            list(self.destination.parent.glob(".era5.*.nc")),
            [],
        )

    def test_cloud_transient_errors_are_retryable(self):
        cases = (
            ("google.api_core.exceptions", "ServiceUnavailable"),
            ("fsspec.exceptions", "FSTimeoutError"),
            ("aiohttp.client_exceptions", "ClientConnectorError"),
            ("aiohttp.client_exceptions", "ServerDisconnectedError"),
            ("requests.exceptions", "ConnectionError"),
            ("requests.exceptions", "Timeout"),
        )

        for module, name in cases:
            with self.subTest(module=module, name=name):
                error_type = type(
                    name,
                    (Exception,),
                    {"__module__": module},
                )
                self.assertTrue(
                    ARCOERA5DataSource._is_retryable_error(error_type())
                )

    def test_aiohttp_http_status_retry_classification(self):
        for status in (408, 429, 500, 503, 599):
            with self.subTest(status=status):
                error_type = type(
                    "ClientResponseError",
                    (Exception,),
                    {"__module__": "aiohttp.client_exceptions"},
                )
                error = error_type()
                error.status = status
                self.assertTrue(
                    ARCOERA5DataSource._is_retryable_error(error)
                )

        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                error_type = type(
                    "ClientResponseError",
                    (Exception,),
                    {"__module__": "aiohttp.client_exceptions"},
                )
                error = error_type()
                error.status = status
                self.assertFalse(
                    ARCOERA5DataSource._is_retryable_error(error)
                )

    def test_requests_http_status_retry_classification(self):
        for status in (408, 429, 500, 503, 599):
            with self.subTest(status=status):
                error_type = type(
                    "HTTPError",
                    (Exception,),
                    {"__module__": "requests.exceptions"},
                )
                response_type = type(
                    "Response",
                    (),
                    {"status_code": status},
                )
                error = error_type()
                error.response = response_type()
                self.assertTrue(
                    ARCOERA5DataSource._is_retryable_error(error)
                )

        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                error_type = type(
                    "HTTPError",
                    (Exception,),
                    {"__module__": "requests.exceptions"},
                )
                response_type = type(
                    "Response",
                    (),
                    {"status_code": status},
                )
                error = error_type()
                error.response = response_type()
                self.assertFalse(
                    ARCOERA5DataSource._is_retryable_error(error)
                )

    def test_aiohttp_connector_oserror_is_retryable(self):
        error_type = type(
            "ClientConnectorError",
            (OSError,),
            {"__module__": "aiohttp.client_exceptions"},
        )
        self.assertTrue(
            ARCOERA5DataSource._is_retryable_error(error_type())
        )

    def test_dataset_is_reused(self):
        self.source.retrieve(self.request, self.destination)
        self.destination.unlink()

        second_destination = self.destination.with_name("second.nc")
        self.source.retrieve(self.request, second_destination)

        self.assertEqual(len(self.open_calls), 1)

    def test_existing_request_compatible_file_is_reused(self):
        self.source.retrieve(self.request, self.destination)
        self.open_calls.clear()

        result = self.source.retrieve(self.request, self.destination)

        self.assertEqual(result, self.destination)
        self.assertEqual(self.open_calls, [])

    def test_existing_file_for_different_date_is_rejected(self):
        self.source.retrieve(self.request, self.destination)
        self.open_calls.clear()

        request = ERA5DailyRequest(
            request_date=date(2020, 1, 2),
            variables=self.request.variables,
            pressure_levels=self.request.pressure_levels,
            times=self.request.times,
            grid=self.request.grid,
        )

        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.source.retrieve(request, self.destination)

        self.assertEqual(self.open_calls, [])

    def test_incompatible_grid_is_rejected(self):
        request = ERA5DailyRequest(
            request_date=date(2020, 1, 1),
            variables=("temperature",),
            pressure_levels=(500,),
            times=("00:00",),
            grid=(1.1, 2.0),
        )

        with self.assertRaises(ValueError):
            self.source.retrieve(request, self.destination)

    def test_failed_overwrite_preserves_original_file(self):
        original = b"existing destination must remain unchanged"
        self.destination.write_bytes(original)

        def failing_opener(url):
            raise OSError(errno.ENOSPC, "disk full")

        source = ARCOERA5DataSource(
            dataset_opener=failing_opener,
            max_attempts=1,
            overwrite=True,
            sleeper=lambda _: None,
        )

        try:
            with self.assertRaises(RuntimeError):
                source.retrieve(self.request, self.destination)

            self.assertEqual(self.destination.read_bytes(), original)
            self.assertEqual(
                list(self.destination.parent.glob(".era5.*.nc")),
                [],
            )
        finally:
            source.close()

    def test_output_verification_does_not_load_entire_dataset(self):
        opened_datasets = []
        original_open_dataset = xr.open_dataset
        original_dataset_load = xr.Dataset.load

        def tracked_open_dataset(*args, **kwargs):
            dataset = original_open_dataset(*args, **kwargs)
            opened_datasets.append(dataset)
            return dataset

        def guarded_dataset_load(dataset, *args, **kwargs):
            if any(dataset is opened for opened in opened_datasets):
                raise AssertionError(
                    "Output verification must not load the entire dataset"
                )
            return original_dataset_load(dataset, *args, **kwargs)

        with (
            patch.object(
                xr,
                "open_dataset",
                side_effect=tracked_open_dataset,
            ),
            patch.object(
                xr.Dataset,
                "load",
                autospec=True,
                side_effect=guarded_dataset_load,
            ),
        ):
            result = self.source.retrieve(
                self.request,
                self.destination,
            )

        self.assertEqual(result, self.destination)
        self.assertTrue(self.destination.is_file())

    def test_cleanup_failure_does_not_mask_retrieval_error(self):
        def failing_opener(url):
            raise OSError(errno.ENOSPC, "disk is full")

        source = ARCOERA5DataSource(
            dataset_opener=failing_opener,
            max_attempts=1,
            sleeper=lambda _: None,
        )
        try:
            with patch.object(
                Path,
                "unlink",
                side_effect=PermissionError("cleanup failed"),
            ):
                with self.assertRaises(RuntimeError) as context:
                    source.retrieve(self.request, self.destination)

            self.assertIsInstance(context.exception.__cause__, OSError)
            self.assertEqual(
                context.exception.__cause__.errno,
                errno.ENOSPC,
            )
        finally:
            source.close()

    def test_corrupt_netcdf_is_rejected_before_replacement(self):
        original_to_netcdf = xr.Dataset.to_netcdf

        def write_corrupt_file(dataset, path, *args, **kwargs):
            original_to_netcdf(dataset, path, *args, **kwargs)
            signature = bytes((137, 72, 68, 70, 13, 10, 26, 10))
            Path(path).write_bytes(signature + b"corrupt")

        with patch.object(
            xr.Dataset,
            "to_netcdf",
            write_corrupt_file,
        ):
            with self.assertRaises(RuntimeError) as context:
                self.source.retrieve(self.request, self.destination)

        self.assertIsNotNone(context.exception.__cause__)
        self.assertFalse(self.destination.exists())
        self.assertEqual(
            list(self.destination.parent.glob(".era5.*.nc")),
            [],
        )

    def test_duplicate_latitude_coordinates_are_rejected(self):
        dataset = self.dataset.copy()
        latitude = dataset.latitude.values.copy()
        latitude[8] = latitude[0]
        dataset = dataset.assign_coords(latitude=latitude)

        with self.assertRaisesRegex(ValueError, "latitude coordinates contain duplicates"):
            self.source._select_request(dataset, self.request, 8, 8)

    def test_duplicate_periodic_longitude_coordinates_are_rejected(self):
        dataset = self.dataset.copy()
        longitude = dataset.longitude.values.copy()
        longitude[8] = 360.0
        dataset = dataset.assign_coords(longitude=longitude)

        with self.assertRaisesRegex(
            ValueError,
            "longitude coordinates contain duplicates after periodic wrapping",
        ):
            self.source._select_request(dataset, self.request, 8, 8)

    def test_missing_data_is_rejected(self):
        self.dataset["temperature"].values[0, 0, 0, 0] = np.nan

        with self.assertRaises(RuntimeError) as context:
            self.source.retrieve(self.request, self.destination)

        self.assertIsInstance(context.exception.__cause__, ValueError)
        self.assertFalse(self.destination.exists())
        self.assertFalse(
            any("failed:" in event[2] for event in self.progress_events)
        )
        self.assertEqual(
            list(self.destination.parent.glob(".era5.*.nc")),
            [],
        )

    def test_invalid_request_type_is_rejected(self):
        with self.assertRaises(TypeError):
            self.source.retrieve("invalid", self.destination)


if __name__ == "__main__":
    unittest.main()
