"""Tests for streaming ERA5 forecast-pair datasets."""

from datetime import date, datetime, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from mini_pangu.era5 import (
    DEFAULT_PRESSURE_LEVELS,
    DEFAULT_TIMES,
    DEFAULT_VARIABLES,
    ERA5DailyRequest,
)
from mini_pangu.era5_loader import ERA5LoadedData
from mini_pangu.era5_multi_loader import ERA5MultiFileLoader
from mini_pangu.streaming_dataset import ERA5StreamingForecastDataset


class FakeDailyLoader:
    coordinate_tolerance = 1e-4

    def __init__(self, data_by_path):
        self.data_by_path = data_by_path
        self.calls = []

    def load_file(self, path, request):
        path = Path(path)
        self.calls.append(path.name)
        return self.data_by_path[path.name]


class TestERA5StreamingForecastDataset(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.requests = [
            self.make_request(date(2020, 1, day))
            for day in (1, 2, 3)
        ]

        self.paths = [
            self.root / f"day{day}.nc"
            for day in (1, 2, 3)
        ]

        self.data = {
            f"day{day}.nc": self.make_data(day)
            for day in (1, 2, 3)
        }

        for path in self.paths:
            path.write_bytes(b"synthetic")

        self.fake_loader = FakeDailyLoader(self.data)
        self.multi_loader = ERA5MultiFileLoader(self.fake_loader)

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
            (4, 4, 3, 2, 2),
            float(day),
            dtype=torch.float32,
        )

        return ERA5LoadedData(
            fields=fields,
            timestamps=timestamps,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            latitude=np.array([-1.0, 1.0]),
            longitude=np.array([0.0, 2.0]),
        )

    def make_dataset(self, days=(1, 2), **kwargs):
        indices = [day - 1 for day in days]

        return ERA5StreamingForecastDataset(
            [self.paths[index] for index in indices],
            [self.requests[index] for index in indices],
            multi_file_loader=self.multi_loader,
            **kwargs,
        )

    def test_streams_all_six_hour_forecast_pairs(self):
        dataset = self.make_dataset()
        pairs = list(dataset)

        # Four samples per day produce seven adjacent six-hour pairs.
        self.assertEqual(len(pairs), 7)

        for inputs, targets in pairs:
            self.assertEqual(inputs.shape, (4, 3, 2, 2))
            self.assertEqual(targets.shape, (4, 3, 2, 2))

    def test_pairs_cross_daily_file_boundary(self):
        pairs = list(self.make_dataset())

        # Day 1 at 18:00 -> Day 2 at 00:00.
        self.assertTrue(torch.all(pairs[3][0] == 1))
        self.assertTrue(torch.all(pairs[3][1] == 2))

    def test_files_are_processed_chronologically(self):
        dataset = ERA5StreamingForecastDataset(
            [self.paths[1], self.paths[0]],
            [self.requests[1], self.requests[0]],
            multi_file_loader=self.multi_loader,
        )

        pairs = list(dataset)

        self.assertEqual(len(pairs), 7)
        self.assertEqual(
            self.fake_loader.calls[-2:],
            ["day1.nc", "day2.nc"],
        )

    def test_separate_splits_do_not_create_cross_split_pairs(self):
        training = self.make_dataset(days=(1,))
        validation = self.make_dataset(days=(2,))

        training_pairs = list(training)
        validation_pairs = list(validation)

        self.assertEqual(len(training_pairs), 3)
        self.assertEqual(len(validation_pairs), 3)

        self.assertTrue(
            all(torch.all(targets == 1) for _, targets in training_pairs)
        )
        self.assertTrue(
            all(torch.all(targets == 2) for _, targets in validation_pairs)
        )

    def test_custom_twelve_hour_forecast_horizon(self):
        dataset = self.make_dataset(
            forecast_horizon=timedelta(hours=12),
        )

        pairs = list(dataset)

        # Four within-day pairs and two across the day boundary.
        self.assertEqual(len(pairs), 6)

        self.assertTrue(torch.all(pairs[0][0] == 1))
        self.assertTrue(torch.all(pairs[0][1] == 1))
        self.assertTrue(torch.all(pairs[2][0] == 1))
        self.assertTrue(torch.all(pairs[2][1] == 2))

    def test_twenty_four_hour_pairs_cross_daily_file_boundary(self):
        dataset = self.make_dataset(
            forecast_horizon=timedelta(hours=24),
        )

        pairs = list(dataset)

        # Each of the four day-1 timestamps has an exact day-2 target.
        self.assertEqual(len(pairs), 4)

        for inputs, targets in pairs:
            self.assertTrue(torch.all(inputs == 1))
            self.assertTrue(torch.all(targets == 2))

    def test_twenty_four_hour_horizon_does_not_bridge_missing_day(self):
        dataset = self.make_dataset(
            days=(1, 3),
            forecast_horizon=timedelta(hours=24),
            expected_interval=None,
        )

        pairs = list(dataset)

        # Day 1 and day 3 are 48 hours apart. No exact 24-hour
        # target timestamps exist in the supplied files.
        self.assertEqual(len(pairs), 0)

    def test_twenty_four_hour_pairs_do_not_cross_dataset_splits(self):
        training = self.make_dataset(
            days=(1,),
            forecast_horizon=timedelta(hours=24),
        )
        validation = self.make_dataset(
            days=(2,),
            forecast_horizon=timedelta(hours=24),
        )

        self.assertEqual(list(training), [])
        self.assertEqual(list(validation), [])

    def test_dataloader_batches_twenty_four_hour_pairs(self):
        dataset = self.make_dataset(
            forecast_horizon=timedelta(hours=24),
        )

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
            num_workers=0,
        )

        inputs, targets = next(iter(loader))

        self.assertEqual(inputs.shape, (4, 4, 3, 2, 2))
        self.assertEqual(targets.shape, (4, 4, 3, 2, 2))
        self.assertTrue(torch.all(inputs == 1))
        self.assertTrue(torch.all(targets == 2))

    def test_missing_day_does_not_create_false_boundary_pair(self):
        dataset = self.make_dataset(
            days=(1, 3),
            expected_interval=None,
        )

        pairs = list(dataset)

        # Three pairs inside each day; no pair across the 30-hour gap.
        self.assertEqual(len(pairs), 6)

        self.assertTrue(
            all(
                torch.all(inputs == targets)
                for inputs, targets in pairs
            )
        )

    def test_dataloader_batches_streamed_pairs(self):
        dataset = self.make_dataset()

        loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        inputs, targets = next(iter(loader))

        self.assertEqual(inputs.shape, (2, 4, 3, 2, 2))
        self.assertEqual(targets.shape, (2, 4, 3, 2, 2))

    def test_invalid_forecast_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_dataset(forecast_horizon=timedelta(0))

    def test_invalid_expected_interval_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_dataset(expected_interval=timedelta(0))

    def test_empty_file_list_is_rejected(self):
        with self.assertRaises(ValueError):
            ERA5StreamingForecastDataset(
                [],
                [],
                multi_file_loader=self.multi_loader,
            )


if __name__ == "__main__":
    unittest.main()
