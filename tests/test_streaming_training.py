"""Integration tests for training with streamed ERA5 forecast pairs."""

from datetime import date, datetime
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mini_pangu.era5 import (
    DEFAULT_PRESSURE_LEVELS,
    DEFAULT_TIMES,
    DEFAULT_VARIABLES,
    ERA5DailyRequest,
)
from mini_pangu.era5_loader import ERA5LoadedData
from mini_pangu.era5_multi_loader import ERA5MultiFileLoader
from mini_pangu.loss import LatitudeWeightedMSELoss
from mini_pangu.streaming_dataset import ERA5StreamingForecastDataset
from mini_pangu.trainer import ForecastTrainer


class FakeDailyLoader:
    coordinate_tolerance = 1e-4

    def __init__(self, data_by_path):
        self.data_by_path = data_by_path
        self.calls = []

    def load_file(self, path, request):
        path = Path(path)
        self.calls.append(path.name)
        return self.data_by_path[path.name]


class TinyStreamingForecastModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        x,
        pressure_hpa,
        latitude_deg,
        longitude_deg,
    ):
        return x * self.scale


class TestStreamingTrainingIntegration(unittest.TestCase):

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

        for path in self.paths:
            path.write_bytes(b"synthetic")

        self.data = {
            f"day{day}.nc": self.make_data(day)
            for day in (1, 2, 3)
        }

        self.daily_loader = FakeDailyLoader(self.data)
        self.multi_loader = ERA5MultiFileLoader(self.daily_loader)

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

    def test_trainer_fits_and_trains_with_separate_streams(self):
        # Days 1 and 2 are training data. Day 3 is held out for validation.
        train_paths = self.paths[:2]
        train_requests = self.requests[:2]

        validation_paths = self.paths[2:]
        validation_requests = self.requests[2:]

        normalization = self.multi_loader.fit_normalization(
            train_paths,
            train_requests,
        )

        self.assertTrue(normalization.fitted.item())

        # Validation data must not contribute to the training statistics.
        self.assertTrue(
            torch.allclose(
                normalization.mean,
                torch.full((4, 3), 1.5),
            )
        )
        self.assertTrue(
            torch.allclose(
                normalization.std,
                torch.full((4, 3), 0.5),
            )
        )

        train_dataset = ERA5StreamingForecastDataset(
            train_paths,
            train_requests,
            multi_file_loader=self.multi_loader,
        )
        validation_dataset = ERA5StreamingForecastDataset(
            validation_paths,
            validation_requests,
            multi_file_loader=self.multi_loader,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=2,
            num_workers=0,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=2,
            num_workers=0,
        )

        latitude = torch.tensor([-1.0, 1.0])
        pressure = torch.tensor(DEFAULT_PRESSURE_LEVELS, dtype=torch.float32)
        longitude = torch.tensor([0.0, 2.0])

        model = TinyStreamingForecastModel()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-3,
        )

        trainer = ForecastTrainer(
            model=model,
            optimizer=optimizer,
            normalization=normalization,
            loss_fn=LatitudeWeightedMSELoss(latitude),
            pressure_hpa=pressure,
            latitude_deg=latitude,
            longitude_deg=longitude,
            device="cpu",
        )

        history = trainer.fit(
            train_loader,
            validation_loader,
            epochs=1,
        )

        self.assertEqual(len(history), 1)
        self.assertEqual(trainer.completed_epochs, 1)

        record = history[0]
        self.assertEqual(record["epoch"], 1)

        for key in (
            "train_loss",
            "train_mse",
            "train_mae",
            "validation_loss",
            "validation_mse",
            "validation_mae",
            "learning_rate",
        ):
            self.assertTrue(np.isfinite(record[key]), key)

        # Training files are read once for normalization and once for
        # the training epoch. Validation is read only for validation.
        self.assertEqual(
            self.daily_loader.calls.count("day1.nc"),
            2,
        )
        self.assertEqual(
            self.daily_loader.calls.count("day2.nc"),
            2,
        )
        self.assertEqual(
            self.daily_loader.calls.count("day3.nc"),
            1,
        )


if __name__ == "__main__":
    unittest.main()
