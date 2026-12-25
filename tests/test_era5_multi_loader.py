"""Tests for chronological multi-file ERA5 loading."""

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
from mini_pangu.era5_loader import ERA5LoadedData
from mini_pangu import AtmosphericNormalization
from mini_pangu.era5_multi_loader import ERA5MultiFileLoader


class FakeDailyLoader:
    coordinate_tolerance = 1e-4

    def __init__(self, data_by_path):
        self.data_by_path = data_by_path
        self.calls = []

    def load_file(self, path, request):
        path = Path(path)
        self.calls.append((path, request))
        return self.data_by_path[path.name]


class TestERA5MultiFileLoader(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.requests = [
            self.make_request(date(2020, 1, day))
            for day in (1, 2, 3)
        ]

        self.data = {
            f"day{day}.nc": self.make_data(day)
            for day in (1, 2, 3)
        }

        self.fake_loader = FakeDailyLoader(self.data)
        self.loader = ERA5MultiFileLoader(self.fake_loader)

        self.paths = [
            self.root / f"day{day}.nc"
            for day in (1, 2, 3)
        ]

        for path in self.paths:
            path.write_bytes(b"synthetic")

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def make_request(request_date):
        return ERA5DailyRequest(
            request_date=request_date,
            variables=DEFAULT_VARIABLES,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )

    @staticmethod
    def make_data(day):
        timestamps = tuple(
            datetime(2020, 1, day, hour)
            for hour in (0, 6, 12, 18)
        )

        fields = torch.full(
            (4, 4, 3, 91, 180),
            float(day),
            dtype=torch.float32,
        )

        return ERA5LoadedData(
            fields=fields,
            timestamps=timestamps,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            latitude=np.arange(-90.0, 91.0, 2.0),
            longitude=np.arange(0.0, 360.0, 2.0),
        )

    def test_loads_multiple_files(self):
        result = self.loader.load_files(self.paths, self.requests)

        self.assertEqual(
            tuple(result.fields.shape),
            (12, 4, 3, 91, 180),
        )
        self.assertEqual(result.fields.dtype, torch.float32)

    def test_sorts_files_chronologically(self):
        paths = [self.paths[2], self.paths[0], self.paths[1]]
        requests = [
            self.requests[2],
            self.requests[0],
            self.requests[1],
        ]

        result = self.loader.load_files(paths, requests)

        self.assertEqual(
            result.timestamps[0],
            datetime(2020, 1, 1, 0),
        )
        self.assertEqual(
            result.timestamps[-1],
            datetime(2020, 1, 3, 18),
        )
        self.assertTrue(
            torch.all(result.fields[:4] == 1)
        )
        self.assertTrue(
            torch.all(result.fields[4:8] == 2)
        )
        self.assertTrue(
            torch.all(result.fields[8:] == 3)
        )

    def test_iterator_yields_one_day_at_a_time(self):
        results = list(
            self.loader.iter_files(self.paths, self.requests)
        )

        self.assertEqual(len(results), 3)
        self.assertEqual(
            [item.fields.shape[0] for item in results],
            [4, 4, 4],
        )

    def test_iterator_sorts_shuffled_files(self):
        paths = [self.paths[1], self.paths[0]]
        requests = [self.requests[1], self.requests[0]]

        results = list(
            self.loader.iter_files(paths, requests)
        )

        self.assertEqual(
            results[0].timestamps[0],
            datetime(2020, 1, 1, 0),
        )
        self.assertEqual(
            results[1].timestamps[0],
            datetime(2020, 1, 2, 0),
        )

    def test_rejects_empty_file_list(self):
        with self.assertRaises(ValueError):
            self.loader.load_files([], [])

    def test_rejects_path_request_count_mismatch(self):
        with self.assertRaises(ValueError):
            self.loader.load_files(self.paths[:2], self.requests)

    def test_rejects_duplicate_paths(self):
        with self.assertRaises(ValueError):
            self.loader.load_files(
                [self.paths[0], self.paths[0]],
                self.requests[:2],
            )

    def test_rejects_duplicate_request_dates(self):
        requests = [
            self.requests[0],
            self.requests[0],
        ]

        with self.assertRaises(ValueError):
            self.loader.load_files(self.paths[:2], requests)

    def test_rejects_inconsistent_variables(self):
        altered = ERA5DailyRequest(
            request_date=date(2020, 1, 2),
            variables=DEFAULT_VARIABLES[:3],
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )

        with self.assertRaisesRegex(ValueError, "variables"):
            self.loader.load_files(
                self.paths[:2],
                [self.requests[0], altered],
            )

    def test_rejects_inconsistent_pressure_levels(self):
        altered = ERA5DailyRequest(
            request_date=date(2020, 1, 2),
            variables=DEFAULT_VARIABLES,
            pressure_levels=(500, 700),
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )

        with self.assertRaisesRegex(ValueError, "pressure_levels"):
            self.loader.load_files(
                self.paths[:2],
                [self.requests[0], altered],
            )

    def test_rejects_inconsistent_grid_requests(self):
        altered = ERA5DailyRequest(
            request_date=date(2020, 1, 2),
            variables=DEFAULT_VARIABLES,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(1.0, 1.0),
        )

        with self.assertRaisesRegex(ValueError, "grid"):
            self.loader.load_files(
                self.paths[:2],
                [self.requests[0], altered],
            )

    def test_rejects_missing_six_hour_interval(self):
        times = ("06:00", "12:00", "18:00")

        requests = [
            ERA5DailyRequest(
                request_date=date(2020, 1, day),
                variables=DEFAULT_VARIABLES,
                pressure_levels=DEFAULT_PRESSURE_LEVELS,
                times=times,
                grid=(2.0, 2.0),
            )
            for day in (1, 2)
        ]

        for day in (1, 2):
            original = self.make_data(day)
            self.fake_loader.data_by_path[f"day{day}.nc"] = ERA5LoadedData(
                fields=original.fields[1:],
                timestamps=tuple(
                    datetime(2020, 1, day, hour)
                    for hour in (6, 12, 18)
                ),
                pressure_levels=original.pressure_levels,
                latitude=original.latitude,
                longitude=original.longitude,
            )

        with self.assertRaisesRegex(ValueError, "interval"):
            self.loader.load_files(
                self.paths[:2],
                requests,
                expected_interval=timedelta(hours=6),
            )

    def test_rejects_missing_day(self):
        paths = [self.paths[0], self.paths[2]]
        requests = [self.requests[0], self.requests[2]]

        with self.assertRaisesRegex(ValueError, "interval"):
            self.loader.load_files(paths, requests)

    def test_allows_irregular_intervals_when_disabled(self):
        result = self.loader.load_files(
            [self.paths[0], self.paths[2]],
            [self.requests[0], self.requests[2]],
            expected_interval=None,
        )

        self.assertEqual(result.fields.shape[0], 8)

    def test_rejects_invalid_expected_interval(self):
        for interval in (timedelta(0), timedelta(hours=-1), 6):
            with self.subTest(interval=interval):
                with self.assertRaises(ValueError):
                    list(
                        self.loader.iter_files(
                            self.paths[:1],
                            self.requests[:1],
                            expected_interval=interval,
                        )
                    )

    def test_rejects_inconsistent_latitude(self):
        original = self.fake_loader.data_by_path["day2.nc"]
        altered_latitude = original.latitude.copy()
        altered_latitude[0] += 0.1

        self.fake_loader.data_by_path["day2.nc"] = ERA5LoadedData(
            fields=original.fields,
            timestamps=original.timestamps,
            pressure_levels=original.pressure_levels,
            latitude=altered_latitude,
            longitude=original.longitude,
        )

        with self.assertRaisesRegex(ValueError, "Latitude"):
            self.loader.load_files(self.paths[:2], self.requests[:2])

    def test_rejects_inconsistent_longitude(self):
        original = self.fake_loader.data_by_path["day2.nc"]
        altered_longitude = original.longitude.copy()
        altered_longitude[0] += 0.1

        self.fake_loader.data_by_path["day2.nc"] = ERA5LoadedData(
            fields=original.fields,
            timestamps=original.timestamps,
            pressure_levels=original.pressure_levels,
            latitude=original.latitude,
            longitude=altered_longitude,
        )

        with self.assertRaisesRegex(ValueError, "Longitude"):
            self.loader.load_files(self.paths[:2], self.requests[:2])

    def test_rejects_wrong_loader_return_type(self):
        self.fake_loader.data_by_path["day1.nc"] = object()

        with self.assertRaises(TypeError):
            self.loader.load_files(self.paths[:1], self.requests[:1])

    def test_rejects_wrong_channel_count(self):
        original = self.fake_loader.data_by_path["day1.nc"]
        self.fake_loader.data_by_path["day1.nc"] = ERA5LoadedData(
            fields=torch.zeros(4, 3, 3, 91, 180),
            timestamps=original.timestamps,
            pressure_levels=original.pressure_levels,
            latitude=original.latitude,
            longitude=original.longitude,
        )

        with self.assertRaisesRegex(ValueError, "Channel count"):
            self.loader.load_files(self.paths[:1], self.requests[:1])

    def test_rejects_incomplete_daily_timestamp_set(self):
        original = self.fake_loader.data_by_path["day1.nc"]
        self.fake_loader.data_by_path["day1.nc"] = ERA5LoadedData(
            fields=original.fields[1:],
            timestamps=original.timestamps[1:],
            pressure_levels=original.pressure_levels,
            latitude=original.latitude,
            longitude=original.longitude,
        )

        with self.assertRaisesRegex(ValueError, "do not match the daily request"):
            self.loader.load_files(self.paths[:1], self.requests[:1])

    def test_rejects_timestamps_from_wrong_day(self):
        original = self.fake_loader.data_by_path["day2.nc"]
        self.fake_loader.data_by_path["day2.nc"] = ERA5LoadedData(
            fields=original.fields,
            timestamps=tuple(
                timestamp.replace(day=1)
                for timestamp in original.timestamps
            ),
            pressure_levels=original.pressure_levels,
            latitude=original.latitude,
            longitude=original.longitude,
        )

        with self.assertRaisesRegex(ValueError, "do not belong"):
            self.loader.load_files(self.paths[:2], self.requests[:2])

    def test_rejects_duplicate_or_overlapping_timestamps(self):
        original = self.fake_loader.data_by_path["day2.nc"]
        self.fake_loader.data_by_path["day2.nc"] = ERA5LoadedData(
            fields=original.fields,
            timestamps=(
                datetime(2020, 1, 2, 0),
                datetime(2020, 1, 2, 6),
                datetime(2020, 1, 2, 12),
                datetime(2020, 1, 2, 12),
            ),
            pressure_levels=original.pressure_levels,
            latitude=original.latitude,
            longitude=original.longitude,
        )

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self.loader.load_files(self.paths[:2], self.requests[:2])

    def test_rejects_non_daily_request(self):
        with self.assertRaises(TypeError):
            self.loader.load_files(
                self.paths[:1],
                [object()],
            )

    def test_rejects_loader_without_load_file(self):
        with self.assertRaises(TypeError):
            ERA5MultiFileLoader(object())


    def test_fit_normalization_matches_concatenated_statistics(self):
        normalizer = self.loader.fit_normalization(
            self.paths,
            self.requests,
        )

        all_fields = torch.cat(
            [self.data[f"day{day}.nc"].fields for day in (1, 2, 3)],
            dim=0,
        )

        expected_mean = all_fields.mean(dim=(0, 3, 4))
        expected_std = all_fields.std(
            dim=(0, 3, 4),
            correction=0,
        )

        self.assertIsInstance(
            normalizer,
            AtmosphericNormalization,
        )
        self.assertTrue(normalizer.fitted.item())

        self.assertTrue(torch.allclose(
            normalizer.mean,
            expected_mean,
            atol=1e-6,
            rtol=1e-6,
        ))

        self.assertTrue(torch.allclose(
            normalizer.std,
            expected_std,
            atol=1e-6,
            rtol=1e-6,
        ))

    def test_fit_normalization_processes_each_file_once(self):
        normalizer = self.loader.fit_normalization(
            self.paths,
            self.requests,
        )

        self.assertTrue(normalizer.fitted.item())
        self.assertEqual(len(self.fake_loader.calls), 3)

    def test_fit_normalization_sorts_shuffled_files(self):
        normalizer = self.loader.fit_normalization(
            [self.paths[2], self.paths[0], self.paths[1]],
            [self.requests[2], self.requests[0], self.requests[1]],
        )

        self.assertTrue(normalizer.fitted.item())

        self.assertEqual(
            [request.request_date for _, request in self.fake_loader.calls],
            [
                date(2020, 1, 1),
                date(2020, 1, 2),
                date(2020, 1, 3),
            ],
        )

    def test_fit_normalization_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            self.loader.fit_normalization([], [])

    def test_fit_normalization_rejects_inconsistent_files(self):
        altered = ERA5DailyRequest(
            request_date=date(2020, 1, 2),
            variables=DEFAULT_VARIABLES[:3],
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )

        with self.assertRaisesRegex(ValueError, "variables"):
            self.loader.fit_normalization(
                self.paths[:2],
                [self.requests[0], altered],
            )

    def test_fit_normalization_respects_epsilon(self):
        normalizer = self.loader.fit_normalization(
            self.paths,
            self.requests,
            eps=1e-4,
        )

        self.assertEqual(normalizer.eps, 1e-4)

    def test_fit_normalization_rejects_invalid_epsilon(self):
        with self.assertRaises(ValueError):
            self.loader.fit_normalization(
                self.paths[:1],
                self.requests[:1],
                eps=0,
            )


if __name__ == "__main__":
    unittest.main()
