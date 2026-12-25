"""End-to-end streaming experiment using real synthetic NetCDF4 files."""

from datetime import date
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

try:
    import netCDF4
except ImportError:
    netCDF4 = None

from mini_pangu.config import ExperimentConfig, ModelConfig, TrainingConfig
from mini_pangu.era5 import ERA5RequestConfig
from mini_pangu.era5_multi_loader import ERA5MultiFileLoader
from mini_pangu.era5_training import run_streaming_experiment


@unittest.skipIf(netCDF4 is None, "netCDF4 is not installed")
class TestRealNetCDFStreamingExperiment(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        request_config = ERA5RequestConfig(
            start_date=date(2020, 1, 1),
            end_date=date(2020, 1, 4),
            grid=(2.0, 2.0),
        )

        self.requests = tuple(request_config.daily_requests())
        self.paths = tuple(
            self.root / request.filename
            for request in self.requests
        )

        for index, (path, request) in enumerate(
            zip(self.paths, self.requests)
        ):
            self.create_netcdf_file(
                path,
                request.request_date,
                base_value=(0.0, 10.0, 100.0, 110.0)[index],
            )

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def create_netcdf_file(path, request_date, base_value):
        """Create a global 2-degree ERA5-shaped NetCDF4 daily file."""

        latitude_values = np.arange(
            90.0, -90.1, -2.0, dtype=np.float32
        )
        longitude_values = np.roll(
            np.arange(0.0, 360.0, 2.0, dtype=np.float32),
            90,
        )

        with netCDF4.Dataset(path, "w", format="NETCDF4") as dataset:
            dataset.createDimension("valid_time", 4)
            dataset.createDimension("pressure_level", 3)
            dataset.createDimension("latitude", latitude_values.size)
            dataset.createDimension("longitude", longitude_values.size)

            times = dataset.createVariable(
                "valid_time", "i4", ("valid_time",)
            )
            times.units = (
                f"hours since {request_date.isoformat()} 00:00:00"
            )
            times.calendar = "proleptic_gregorian"
            times[:] = [0, 6, 12, 18]

            levels = dataset.createVariable(
                "pressure_level", "i4", ("pressure_level",)
            )
            # Deliberately shuffled to test pressure-level reordering.
            levels[:] = [850, 500, 700]

            latitude = dataset.createVariable(
                "latitude", "f4", ("latitude",)
            )
            # Deliberately descending.
            latitude[:] = latitude_values

            longitude = dataset.createVariable(
                "longitude", "f4", ("longitude",)
            )
            # Deliberately rotated.
            longitude[:] = longitude_values

            time_component = np.arange(
                4, dtype=np.float32
            )[:, None, None, None]

            level_component = (
                np.arange(3, dtype=np.float32)[None, :, None, None] * 0.1
            )

            latitude_component = (
                np.arange(latitude_values.size, dtype=np.float32)
                [None, None, :, None] * 0.01
            )

            longitude_component = (
                np.arange(longitude_values.size, dtype=np.float32)
                [None, None, None, :] * 0.001
            )

            base = (
                base_value
                + time_component
                + level_component
                + latitude_component
                + longitude_component
            )

            for channel_index, variable_name in enumerate(
                ("t", "z", "u", "v")
            ):
                variable = dataset.createVariable(
                    variable_name,
                    "f4",
                    (
                        "valid_time",
                        "pressure_level",
                        "latitude",
                        "longitude",
                    ),
                )
                variable[:] = base + channel_index * 2.0

    @staticmethod
    def make_experiment_config(forecast_horizon_hours=6):
        return ExperimentConfig(
            model=ModelConfig(
                in_channels=4,
                out_channels=4,
                embedding_dim=4,
                patch_size=(1, 4, 4),
                num_heads=1,
                depth=1,
                window_size=(1, 4, 4),
                mlp_ratio=2.0,
                use_relative_position_bias=False,
                forecast_horizon_hours=forecast_horizon_hours,
            ),
            training=TrainingConfig(
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                weight_decay=0.0,
                seed=17,
                device="cpu",
                num_workers=0,
            ),
        )

    def test_real_netcdf_files_train_end_to_end(self):
        # Two days for training; the third day is held out.
        train_paths = self.paths[:2]
        train_requests = self.requests[:2]
        validation_paths = self.paths[2:]
        validation_requests = self.requests[2:]

        experiment, trainer = run_streaming_experiment(
            train_paths=train_paths,
            train_requests=train_requests,
            validation_paths=validation_paths,
            validation_requests=validation_requests,
            pressure_hpa=[500.0, 700.0, 850.0],
            latitude_deg=np.arange(-90.0, 90.1, 2.0).tolist(),
            longitude_deg=np.arange(0.0, 360.0, 2.0).tolist(),
            experiment_root=self.root / "experiments",
            experiment_name="real-netcdf-smoke",
            config=self.make_experiment_config(),
            multi_file_loader=ERA5MultiFileLoader(),
        )

        self.assertEqual(trainer.completed_epochs, 1)
        self.assertEqual(len(trainer.history), 1)

        record = trainer.history[0]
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

        # The held-out day has values around 100 rather than 0 and 10.
        # It must not influence the training normalization statistics.
        self.assertTrue(trainer.normalization.fitted.item())
        self.assertTrue(
            torch.all(trainer.normalization.mean < 20.0)
        )

        self.assertTrue(experiment.checkpoint_path.is_file())
        self.assertTrue(experiment.metrics_path.is_file())
        self.assertTrue(experiment.summary_path.is_file())

        self.assertEqual(
            len(experiment.metrics_path.read_text().splitlines()),
            1,
        )


    def test_real_netcdf_files_train_twenty_four_hour_forecast(self):
        # Two training days and two separate validation days.
        train_paths = self.paths[:2]
        train_requests = self.requests[:2]
        validation_paths = self.paths[2:]
        validation_requests = self.requests[2:]

        experiment, trainer = run_streaming_experiment(
            train_paths=train_paths,
            train_requests=train_requests,
            validation_paths=validation_paths,
            validation_requests=validation_requests,
            pressure_hpa=[500.0, 700.0, 850.0],
            latitude_deg=np.arange(-90.0, 90.1, 2.0).tolist(),
            longitude_deg=np.arange(0.0, 360.0, 2.0).tolist(),
            experiment_root=self.root / "experiments",
            experiment_name="real-netcdf-24h-smoke",
            config=self.make_experiment_config(
                forecast_horizon_hours=24
            ),
            multi_file_loader=ERA5MultiFileLoader(),
        )

        self.assertEqual(trainer.completed_epochs, 1)
        self.assertEqual(len(trainer.history), 1)
        self.assertEqual(trainer.model.forecast_horizon_hours, 24)

        record = trainer.history[0]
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

        # Validation values around 100 and 110 must not enter normalization.
        self.assertTrue(trainer.normalization.fitted.item())
        self.assertTrue(torch.all(trainer.normalization.mean < 20.0))

        self.assertTrue(experiment.checkpoint_path.is_file())
        self.assertTrue(experiment.metrics_path.is_file())
        self.assertTrue(experiment.summary_path.is_file())
        self.assertEqual(
            len(experiment.metrics_path.read_text().splitlines()),
            1,
        )

if __name__ == "__main__":
    unittest.main()
