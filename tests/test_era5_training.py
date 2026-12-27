import tempfile
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from unittest.mock import patch

import mini_pangu.era5_training as runner_module
from mini_pangu.config import ExperimentConfig, ModelConfig, TrainingConfig
from mini_pangu.era5 import ERA5RequestConfig
from mini_pangu.era5_loader import ERA5LoadedData
from mini_pangu.era5_multi_loader import ERA5MultiFileLoader
from mini_pangu.era5_training import run_streaming_experiment


class FakeDailyLoader:
    coordinate_tolerance = 1e-4

    def __init__(self):
        self.calls = Counter()

    def load_file(self, path, request):
        self.calls[str(path)] += 1
        timestamps = tuple(
            datetime.combine(
                request.request_date,
                datetime.strptime(value, "%H:%M").time(),
            )
            for value in request.times
        )
        offset = (request.request_date.day - 1) * 4
        time_values = torch.arange(
            len(timestamps), dtype=torch.float32
        ).reshape(-1, 1, 1, 1, 1)
        fields = time_values + float(offset) + torch.zeros(
            len(timestamps), 4, 3, 2, 2
        )
        return ERA5LoadedData(
            fields=fields,
            timestamps=timestamps,
            pressure_levels=tuple(request.pressure_levels),
            latitude=np.array([-45.0, 45.0], dtype=np.float64),
            longitude=np.array([0.0, 180.0], dtype=np.float64),
        )


class TestRunStreamingExperiment(unittest.TestCase):
    def make_config(self, workers=0, epochs=1):
        return ExperimentConfig(
            model=ModelConfig(
                in_channels=4,
                out_channels=4,
                embedding_dim=4,
                patch_size=(1, 1, 1),
                num_heads=1,
                depth=1,
                window_size=(1, 1, 1),
                mlp_ratio=2.0,
                use_relative_position_bias=False,
            ),
            training=TrainingConfig(
                epochs=epochs,
                batch_size=2,
                learning_rate=1e-3,
                weight_decay=0.0,
                seed=17,
                device="cpu",
                num_workers=workers,
            ),
        )

    def make_requests(self, start_day, number_of_days):
        from datetime import date
        config = ERA5RequestConfig(
            start_date=date(2026, 1, start_day),
            end_date=date(2026, 1, start_day + number_of_days - 1),
            grid=(2.0, 2.0),
        )
        return tuple(config.daily_requests())

    def make_arguments(self, root, loader, train, validation):
        return {
            "train_paths": tuple(
                Path(f"train-{r.request_date.isoformat()}.nc") for r in train
            ),
            "train_requests": train,
            "validation_paths": tuple(
                Path(f"validation-{r.request_date.isoformat()}.nc")
                for r in validation
            ),
            "validation_requests": validation,
            "pressure_hpa": [500.0, 700.0, 850.0],
            "latitude_deg": [-45.0, 45.0],
            "longitude_deg": [0.0, 180.0],
            "experiment_root": root,
            "experiment_name": "streaming-test",
            "config": self.make_config(),
            "multi_file_loader": ERA5MultiFileLoader(file_loader=loader),
        }

    def test_runs_training_and_saves_checkpoint_and_metrics(self):
        train = self.make_requests(1, 2)
        validation = self.make_requests(3, 1)
        loader = FakeDailyLoader()

        with tempfile.TemporaryDirectory() as root:
            args = self.make_arguments(root, loader, train, validation)
            experiment, trainer = run_streaming_experiment(**args)

            self.assertEqual(trainer.completed_epochs, 1)
            self.assertEqual(len(trainer.history), 1)
            self.assertTrue(experiment.checkpoint_path.is_file())
            self.assertTrue(experiment.metrics_path.is_file())
            self.assertTrue(experiment.summary_path.is_file())

            for key in (
                "train_loss", "train_mse", "train_mae",
                "validation_loss", "validation_mse", "validation_mae",
            ):
                self.assertTrue(
                    torch.isfinite(torch.tensor(trainer.history[0][key]))
                )

            for path in args["train_paths"]:
                self.assertEqual(loader.calls[str(path.resolve())], 2)
            for path in args["validation_paths"]:
                self.assertEqual(loader.calls[str(path.resolve())], 1)

    def test_interrupted_experiment_resumes_without_refitting_normalization(self):
        train = self.make_requests(1, 2)
        validation = self.make_requests(3, 1)
        loader = FakeDailyLoader()

        with tempfile.TemporaryDirectory() as root:
            args = self.make_arguments(root, loader, train, validation)
            args["config"] = self.make_config(epochs=2)

            original_save = runner_module.save_checkpoint
            save_calls = 0

            def save_then_interrupt(*call_args, **call_kwargs):
                nonlocal save_calls
                original_save(*call_args, **call_kwargs)
                save_calls += 1
                if save_calls == 1:
                    raise RuntimeError("simulated interruption")

            with patch.object(
                runner_module,
                "save_checkpoint",
                side_effect=save_then_interrupt,
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "simulated interruption"
                ):
                    run_streaming_experiment(**args)

            experiment_directories = list(Path(root).iterdir())
            self.assertEqual(len(experiment_directories), 1)
            experiment_directory = experiment_directories[0]
            checkpoint = experiment_directory / "latest.pt"
            metrics = experiment_directory / "metrics.jsonl"

            self.assertTrue(checkpoint.is_file())
            self.assertEqual(metrics.read_text(encoding="utf-8"), "")

            # Two training files were read once for normalization and once
            # during the interrupted first epoch. Validation was read once.
            for file_path in args["train_paths"]:
                self.assertEqual(loader.calls[str(file_path.resolve())], 2)
            for file_path in args["validation_paths"]:
                self.assertEqual(loader.calls[str(file_path.resolve())], 1)

            # A different normalization epsilon must be rejected before
            # any ERA5 files are read during resumption.
            calls_before_rejection = loader.calls.copy()
            with self.assertRaisesRegex(ValueError, "metadata does not match"):
                run_streaming_experiment(
                    **args,
                    resume_from=experiment_directory,
                    normalization_eps=2e-6,
                )
            self.assertEqual(loader.calls, calls_before_rejection)

            # Simulate interruption during the final metrics JSONL append.
            metrics.write_bytes(b'{"epoch": 1, "validation_loss":')

            experiment, trainer = run_streaming_experiment(
                **args,
                resume_from=experiment_directory,
            )

            self.assertEqual(trainer.completed_epochs, 2)
            self.assertEqual(len(trainer.history), 2)
            self.assertEqual(
                [record["epoch"] for record in trainer.history],
                [1, 2],
            )

            logged = [
                __import__("json").loads(line)
                for line in metrics.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [record["epoch"] for record in logged],
                [1, 2],
            )
            self.assertEqual(logged, trainer.history)
            self.assertTrue(experiment.summary_path.is_file())

            # Normalization was not fitted again. Only the second training
            # epoch and second validation epoch read the daily files.
            for file_path in args["train_paths"]:
                self.assertEqual(loader.calls[str(file_path.resolve())], 3)
            for file_path in args["validation_paths"]:
                self.assertEqual(loader.calls[str(file_path.resolve())], 2)

    def test_overlapping_splits_are_rejected_before_reading(self):
        train = self.make_requests(1, 1)
        validation = self.make_requests(1, 1)
        loader = FakeDailyLoader()

        with tempfile.TemporaryDirectory() as root:
            args = self.make_arguments(root, loader, train, validation)
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                run_streaming_experiment(**args)

        self.assertEqual(sum(loader.calls.values()), 0)

    def test_nonzero_workers_are_rejected(self):
        train = self.make_requests(1, 1)
        validation = self.make_requests(2, 1)
        loader = FakeDailyLoader()

        with tempfile.TemporaryDirectory() as root:
            args = self.make_arguments(root, loader, train, validation)
            args["config"] = self.make_config(workers=1)
            with self.assertRaisesRegex(ValueError, "num_workers=0"):
                run_streaming_experiment(**args)

        self.assertEqual(sum(loader.calls.values()), 0)

    def test_model_channel_mismatch_is_rejected(self):
        train = self.make_requests(1, 1)
        validation = self.make_requests(2, 1)
        loader = FakeDailyLoader()

        with tempfile.TemporaryDirectory() as root:
            args = self.make_arguments(root, loader, train, validation)
            args["config"] = ExperimentConfig(
                model=ModelConfig(in_channels=3, out_channels=4),
                training=TrainingConfig(device="cpu"),
            )
            with self.assertRaisesRegex(ValueError, "in_channels"):
                run_streaming_experiment(**args)

        self.assertEqual(sum(loader.calls.values()), 0)

    def test_pressure_coordinates_must_match_request(self):
        train = self.make_requests(1, 1)
        validation = self.make_requests(2, 1)
        loader = FakeDailyLoader()

        with tempfile.TemporaryDirectory() as root:
            args = self.make_arguments(root, loader, train, validation)
            args["pressure_hpa"] = [500.0, 850.0, 700.0]
            with self.assertRaisesRegex(ValueError, "pressure_hpa"):
                run_streaming_experiment(**args)

        self.assertEqual(sum(loader.calls.values()), 0)


    def test_longitude_coordinates_out_of_range_are_rejected_before_reading(self):
        train = self.make_requests(1, 2)
        validation = self.make_requests(3, 1)

        for longitude in (-0.1, 360.0):
            with self.subTest(longitude=longitude):
                loader = FakeDailyLoader()
                with tempfile.TemporaryDirectory() as root:
                    args = self.make_arguments(root, loader, train, validation)
                    args["longitude_deg"] = [0.0, longitude]
                    with self.assertRaisesRegex(ValueError, "longitude_deg"):
                        run_streaming_experiment(**args)
                self.assertEqual(sum(loader.calls.values()), 0)

    def test_training_schedule_without_forecast_pairs_is_rejected_early(self):
        from dataclasses import replace

        train = self.make_requests(1, 1)
        validation = self.make_requests(2, 2)
        loader = FakeDailyLoader()

        with tempfile.TemporaryDirectory() as root:
            args = self.make_arguments(root, loader, train, validation)
            args["config"] = replace(
                args["config"],
                model=replace(
                    args["config"].model,
                    forecast_horizon_hours=24,
                ),
            )
            with self.assertRaisesRegex(
                ValueError, "training split contains no forecast pairs"
            ):
                run_streaming_experiment(**args)

        self.assertEqual(sum(loader.calls.values()), 0)

    def test_validation_schedule_without_forecast_pairs_is_rejected_early(self):
        from dataclasses import replace

        train = self.make_requests(1, 2)
        validation = self.make_requests(3, 1)
        loader = FakeDailyLoader()

        with tempfile.TemporaryDirectory() as root:
            args = self.make_arguments(root, loader, train, validation)
            args["config"] = replace(
                args["config"],
                model=replace(
                    args["config"].model,
                    forecast_horizon_hours=24,
                ),
            )
            with self.assertRaisesRegex(
                ValueError, "validation split contains no forecast pairs"
            ):
                run_streaming_experiment(**args)

        self.assertEqual(sum(loader.calls.values()), 0)


if __name__ == "__main__":
    unittest.main()
