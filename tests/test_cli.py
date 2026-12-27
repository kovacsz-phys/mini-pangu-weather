"""Tests for miniature Pangu inference and verification CLI workflows."""

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import tempfile
import weakref
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mini_pangu import (
    AtmosphericNormalization,
    ModelConfig,
    export_inference_checkpoint,
)

from mini_pangu.cli import (
    _parse_checkpoint_spec,
    _parse_file_spec,
    _parse_timestamp,
    _validate_file_specs,
    build_parser,
    load_requested_era5,
    run_forecast,
    run_verification,
)
from mini_pangu.era5 import (
    DEFAULT_PRESSURE_LEVELS,
    DEFAULT_TIMES,
    DEFAULT_VARIABLES,
)
from mini_pangu.era5_loader import ERA5LoadedData
from mini_pangu.hierarchical_rollout import HierarchicalForecast
from mini_pangu.verification import save_forecast_artifact


class TestCLIArgumentParsing(unittest.TestCase):

    def test_parse_checkpoint_spec(self):
        horizon, path = _parse_checkpoint_spec("24=checkpoints/model.pt")

        self.assertEqual(horizon, 24)
        self.assertEqual(path, Path("checkpoints/model.pt"))

    def test_parse_checkpoint_spec_rejects_invalid_values(self):
        for value in ("invalid", "0=model.pt", "-6=model.pt", "6="):
            with self.subTest(value=value):
                with self.assertRaises(Exception):
                    _parse_checkpoint_spec(value)

    def test_parse_file_spec(self):
        file_date, path = _parse_file_spec(
            "2020-01-02=data/era5_20200102.nc"
        )

        self.assertEqual(file_date, date(2020, 1, 2))
        self.assertEqual(path, Path("data/era5_20200102.nc"))

    def test_parse_file_spec_rejects_invalid_values(self):
        for value in ("invalid", "2020-13-01=file.nc", "2020-01-01="):
            with self.subTest(value=value):
                with self.assertRaises(Exception):
                    _parse_file_spec(value)

    def test_parse_timestamp_accepts_naive_iso_timestamp(self):
        result = _parse_timestamp("2020-01-02T06:00:00")

        self.assertEqual(result, datetime(2020, 1, 2, 6))

    def test_parse_timestamp_rejects_timezone_aware_timestamp(self):
        with self.assertRaises(Exception):
            _parse_timestamp("2020-01-02T06:00:00+01:00")

    def test_parser_exposes_forecast_and_verify_commands(self):
        parser = build_parser()

        forecast = parser.parse_args([
            "forecast",
            "--checkpoint", "6=model.pt",
            "--era5-file", "2020-01-01=day.nc",
            "--initial-time", "2020-01-01T00:00:00",
            "--forecast-hours", "24",
            "--output", "forecast.pt",
        ])

        self.assertEqual(forecast.command, "forecast")
        self.assertEqual(forecast.checkpoint, [(6, Path("model.pt"))])
        self.assertEqual(forecast.forecast_hours, 24)
        self.assertEqual(forecast.device, "auto")

        verification = parser.parse_args([
            "verify",
            "--artifact", "forecast.pt",
            "--era5-file", "2020-01-02=day.nc",
            "--output", "verification.json",
        ])

        self.assertEqual(verification.command, "verify")
        self.assertEqual(verification.artifact, "forecast.pt")


class TestCLIFileValidation(unittest.TestCase):

    def test_file_specs_are_sorted_chronologically(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.nc"
            second = Path(directory) / "second.nc"
            first.touch()
            second.touch()

            result = _validate_file_specs([
                (date(2020, 1, 2), second),
                (date(2020, 1, 1), first),
            ])

        self.assertEqual(
            result,
            [
                (date(2020, 1, 1), first),
                (date(2020, 1, 2), second),
            ],
        )

    def test_file_specs_reject_empty_input(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            _validate_file_specs([])

    def test_file_specs_reject_duplicate_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.nc"
            second = Path(directory) / "second.nc"
            first.touch()
            second.touch()

            with self.assertRaisesRegex(ValueError, "Duplicate ERA5 date"):
                _validate_file_specs([
                    (date(2020, 1, 1), first),
                    (date(2020, 1, 1), second),
                ])

    def test_file_specs_reject_duplicate_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "day.nc"
            path.touch()

            with self.assertRaisesRegex(ValueError, "Duplicate ERA5 path"):
                _validate_file_specs([
                    (date(2020, 1, 1), path),
                    (date(2020, 1, 2), path),
                ])

    def test_file_specs_reject_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.nc"

            with self.assertRaises(FileNotFoundError):
                _validate_file_specs([(date(2020, 1, 1), path)])


class TestRequestedERA5Loading(unittest.TestCase):

    def test_load_requested_era5_selects_and_orders_exact_timestamps(self):
        timestamps = (
            datetime(2020, 1, 1, 0),
            datetime(2020, 1, 1, 6),
            datetime(2020, 1, 1, 12),
            datetime(2020, 1, 1, 18),
        )
        fields = torch.stack([
            torch.full((1, 1, 2, 2), float(index))
            for index in range(4)
        ])

        daily = ERA5LoadedData(
            fields=fields,
            timestamps=timestamps,
            pressure_levels=(500,),
            latitude=np.array([-45.0, 45.0], dtype=np.float32),
            longitude=np.array([0.0, 180.0], dtype=np.float32),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "day.nc"
            path.touch()

            with patch(
                "mini_pangu.cli.ERA5MultiFileLoader"
            ) as loader_class:
                loader_class.return_value.iter_files.return_value = iter([daily])

                result = load_requested_era5(
                    [(date(2020, 1, 1), path)],
                    (timestamps[3], timestamps[1]),
                )

        self.assertEqual(result.timestamps, (timestamps[3], timestamps[1]))
        self.assertEqual(tuple(result.fields.shape), (2, 1, 1, 2, 2))
        torch.testing.assert_close(
            result.fields[0],
            torch.full((1, 1, 2, 2), 3.0),
        )
        torch.testing.assert_close(
            result.fields[1],
            torch.full((1, 1, 2, 2), 1.0),
        )
        self.assertEqual(result.pressure_levels, (500,))

    def test_load_requested_era5_does_not_retain_previous_daily_fields(self):
        timestamps = (
            datetime(2020, 1, 1),
            datetime(2020, 1, 2),
            datetime(2020, 1, 3),
        )

        def make_daily(timestamp, value):
            return ERA5LoadedData(
                fields=torch.full((1, 1, 1, 2, 2), value),
                timestamps=(timestamp,),
                pressure_levels=(500,),
                latitude=np.array([-45.0, 45.0], dtype=np.float32),
                longitude=np.array([0.0, 180.0], dtype=np.float32),
            )

        second = make_daily(timestamps[1], 2.0)
        third = make_daily(timestamps[2], 3.0)

        def daily_files():
            first_daily = make_daily(timestamps[0], 1.0)
            first_ref_local = weakref.ref(first_daily)
            yield first_daily
            del first_daily
            yield second
            self.assertIsNone(first_ref_local())
            yield third

        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(3):
                path = Path(directory) / f"day_{index}.nc"
                path.touch()
                paths.append((timestamps[index].date(), path))

            with patch(
                "mini_pangu.cli.ERA5MultiFileLoader"
            ) as loader_class:
                loader_class.return_value.iter_files.side_effect = (
                    lambda *args, **kwargs: daily_files()
                )

                result = load_requested_era5(
                    paths,
                    (timestamps[1],),
                )

        self.assertEqual(result.timestamps, (timestamps[1],))
        self.assertEqual(result.pressure_levels, (500,))
        np.testing.assert_array_equal(
            result.latitude,
            np.array([-45.0, 45.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            result.longitude,
            np.array([0.0, 180.0], dtype=np.float32),
        )
        torch.testing.assert_close(
            result.fields,
            torch.full((1, 1, 1, 2, 2), 2.0),
        )

    def test_load_requested_era5_builds_expected_daily_requests(self):
        timestamps = (datetime(2020, 1, 1, 6),)
        daily = ERA5LoadedData(
            fields=torch.ones(4, 1, 1, 2, 2),
            timestamps=(
                datetime(2020, 1, 1, 0),
                datetime(2020, 1, 1, 6),
                datetime(2020, 1, 1, 12),
                datetime(2020, 1, 1, 18),
            ),
            pressure_levels=(500,),
            latitude=np.array([-45.0, 45.0], dtype=np.float32),
            longitude=np.array([0.0, 180.0], dtype=np.float32),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "day.nc"
            path.touch()

            with patch(
                "mini_pangu.cli.ERA5MultiFileLoader"
            ) as loader_class:
                loader = loader_class.return_value
                loader.iter_files.return_value = iter([daily])

                load_requested_era5(
                    [(date(2020, 1, 1), path)],
                    timestamps,
                )

                args, kwargs = loader.iter_files.call_args

        self.assertEqual(args[0], [path])
        self.assertEqual(kwargs["expected_interval"], None)
        request = args[1][0]
        self.assertEqual(request.request_date, date(2020, 1, 1))
        self.assertEqual(request.variables, DEFAULT_VARIABLES)
        self.assertEqual(request.pressure_levels, DEFAULT_PRESSURE_LEVELS)
        self.assertEqual(request.times, DEFAULT_TIMES)
        self.assertEqual(request.grid, (2.0, 2.0))

    def test_load_requested_era5_rejects_missing_timestamp(self):
        daily = ERA5LoadedData(
            fields=torch.ones(1, 1, 1, 2, 2),
            timestamps=(datetime(2020, 1, 1, 0),),
            pressure_levels=(500,),
            latitude=np.array([-45.0, 45.0], dtype=np.float32),
            longitude=np.array([0.0, 180.0], dtype=np.float32),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "day.nc"
            path.touch()

            with patch(
                "mini_pangu.cli.ERA5MultiFileLoader"
            ) as loader_class:
                loader_class.return_value.iter_files.return_value = iter([daily])

                with self.assertRaisesRegex(ValueError, "missing requested"):
                    load_requested_era5(
                        [(date(2020, 1, 1), path)],
                        (datetime(2020, 1, 1, 6),),
                    )

    def test_load_requested_era5_rejects_duplicate_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "day.nc"
            path.touch()

            with self.assertRaisesRegex(ValueError, "must be unique"):
                load_requested_era5(
                    [(date(2020, 1, 1), path)],
                    (
                        datetime(2020, 1, 1, 0),
                        datetime(2020, 1, 1, 0),
                    ),
                )


class TestForecastCommand(unittest.TestCase):

    def test_run_forecast_loads_initial_state_and_saves_artifact(self):
        initial_timestamp = datetime(2020, 1, 1, 0)
        data = ERA5LoadedData(
            fields=torch.ones(1, 1, 1, 2, 2),
            timestamps=(initial_timestamp,),
            pressure_levels=(500,),
            latitude=np.array([-45.0, 45.0], dtype=np.float32),
            longitude=np.array([0.0, 180.0], dtype=np.float32),
        )

        class FakeBundle:
            def __init__(self):
                self.models = {6: (object(), object())}
                self.pressure_hpa = torch.tensor([500.0])
                self.latitude_deg = torch.tensor([-45.0, 45.0])
                self.longitude_deg = torch.tensor([0.0, 180.0])
                self.received_state = None
                self.received_hours = None

            def forecast(self, initial_state, forecast_hours):
                self.received_state = initial_state
                self.received_hours = forecast_hours
                return HierarchicalForecast(
                    forecasts=torch.ones(1, 1, 1, 1, 2, 2),
                    lead_times_hours=(6,),
                )

        bundle = FakeBundle()

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "forecast.pt"

            with (
                patch(
                    "mini_pangu.cli.load_hierarchical_checkpoints",
                    return_value=bundle,
                ) as load_checkpoints,
                patch(
                    "mini_pangu.cli.load_requested_era5",
                    return_value=data,
                ) as load_era5,
                patch(
                    "mini_pangu.cli.save_forecast_artifact"
                ) as save_artifact,
            ):
                result = run_forecast(
                    checkpoints=[(6, Path("model_6h.pt"))],
                    file_specs=[(date(2020, 1, 1), Path("day.nc"))],
                    initial_timestamp=initial_timestamp,
                    forecast_hours=6,
                    output_path=output,
                    device="cpu",
                )

        self.assertEqual(result, output)
        load_checkpoints.assert_called_once_with(
            {6: Path("model_6h.pt")},
            device="cpu",
        )
        load_era5.assert_called_once_with(
            [(date(2020, 1, 1), Path("day.nc"))],
            (initial_timestamp,),
        )
        self.assertEqual(tuple(bundle.received_state.shape), (1, 1, 1, 2, 2))
        self.assertEqual(bundle.received_hours, 6)

        saved = save_artifact.call_args.kwargs
        self.assertEqual(saved["path"], output)
        self.assertEqual(saved["initial_timestamp"], initial_timestamp)
        self.assertEqual(saved["metadata"]["model_horizons_hours"], [6])
        self.assertEqual(saved["metadata"]["forecast_device"], "cpu")
        self.assertEqual(saved["metadata"]["source"], "ERA5 NetCDF")

    def test_run_forecast_rejects_empty_checkpoint_list(self):
        with self.assertRaisesRegex(ValueError, "At least one checkpoint"):
            run_forecast(
                checkpoints=[],
                file_specs=[],
                initial_timestamp=datetime(2020, 1, 1),
                forecast_hours=6,
                output_path="forecast.pt",
                device="cpu",
            )

    def test_run_forecast_rejects_non_positive_horizon(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            run_forecast(
                checkpoints=[(6, Path("model.pt"))],
                file_specs=[],
                initial_timestamp=datetime(2020, 1, 1),
                forecast_hours=0,
                output_path="forecast.pt",
                device="cpu",
            )

    def test_run_forecast_rejects_timezone_aware_initial_time(self):
        with self.assertRaisesRegex(ValueError, "naive UTC"):
            run_forecast(
                checkpoints=[(6, Path("model.pt"))],
                file_specs=[],
                initial_timestamp=datetime.fromisoformat(
                    "2020-01-01T00:00:00+01:00"
                ),
                forecast_hours=6,
                output_path="forecast.pt",
                device="cpu",
            )


class TestVerificationCommand(unittest.TestCase):

    def make_artifact(self, path):
        initial_timestamp = datetime(2020, 1, 1, 0)
        forecast = HierarchicalForecast(
            forecasts=torch.zeros(1, 2, 1, 1, 2, 2),
            lead_times_hours=(6, 12),
        )

        save_forecast_artifact(
            path=path,
            forecast=forecast,
            initial_timestamp=initial_timestamp,
            pressure_hpa=torch.tensor([500.0]),
            latitude_deg=torch.tensor([-45.0, 45.0]),
            longitude_deg=torch.tensor([0.0, 180.0]),
            metadata={"test": True},
        )

    def test_run_verification_writes_json_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact_path = root / "forecast.pt"
            report_path = root / "reports" / "verification.json"
            self.make_artifact(artifact_path)

            valid_times = (
                datetime(2020, 1, 1, 6),
                datetime(2020, 1, 1, 12),
            )
            data = ERA5LoadedData(
                fields=torch.ones(2, 1, 1, 2, 2),
                timestamps=valid_times,
                pressure_levels=(500,),
                latitude=np.array([-45.0, 45.0], dtype=np.float32),
                longitude=np.array([0.0, 180.0], dtype=np.float32),
            )

            with patch(
                "mini_pangu.cli.load_requested_era5",
                return_value=data,
            ) as load_era5:
                result = run_verification(
                    artifact_path=artifact_path,
                    file_specs=[(date(2020, 1, 1), root / "day.nc")],
                    output_path=report_path,
                )

            self.assertEqual(result, report_path)
            self.assertTrue(report_path.is_file())

            load_era5.assert_called_once_with(
                [(date(2020, 1, 1), root / "day.nc")],
                valid_times,
            )

            report = json.loads(report_path.read_text())
            self.assertEqual(report["lead_times_hours"], [6, 12])
            self.assertEqual(
                report["valid_times"],
                [
                    "2020-01-01T06:00:00",
                    "2020-01-01T12:00:00",
                ],
            )
            self.assertEqual(
                report["metric_dimensions"],
                ["lead_time", "channel", "pressure_level"],
            )
            self.assertEqual(report["rmse"], [[[1.0]], [[1.0]]])
            self.assertEqual(report["mae"], [[[1.0]], [[1.0]]])


    def test_verification_report_is_valid_json_without_non_finite_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact_path = root / "forecast.pt"
            self.make_artifact(artifact_path)

            data = ERA5LoadedData(
                fields=torch.ones(2, 1, 1, 2, 2),
                timestamps=(
                    datetime(2020, 1, 1, 6),
                    datetime(2020, 1, 1, 12),
                ),
                pressure_levels=(500,),
                latitude=np.array([-45.0, 45.0], dtype=np.float32),
                longitude=np.array([0.0, 180.0], dtype=np.float32),
            )

            report_path = root / "verification.json"

            with patch(
                "mini_pangu.cli.load_requested_era5",
                return_value=data,
            ):
                run_verification(
                    artifact_path,
                    [(date(2020, 1, 1), root / "day.nc")],
                    report_path,
                )

            parsed = json.loads(report_path.read_text())

        self.assertIn("rmse", parsed)
        self.assertIn("mae", parsed)


class TestEndToEndForecastWorkflow(unittest.TestCase):

    def test_exported_checkpoint_forecast_and_verification(self):
        initial_timestamp = datetime(2020, 1, 1, 0)
        valid_timestamp = initial_timestamp + timedelta(hours=6)

        pressure = torch.tensor([500.0, 850.0])
        latitude = torch.tensor([-60.0, 0.0, 60.0])
        longitude = torch.tensor([0.0, 90.0, 180.0, 270.0])

        config = ModelConfig(
            in_channels=2,
            out_channels=2,
            embedding_dim=4,
            patch_size=(1, 1, 1),
            num_heads=1,
            depth=1,
            window_size=(1, 2, 2),
            use_relative_position_bias=False,
            forecast_horizon_hours=6,
        )

        self.addCleanup(
            torch.random.set_rng_state,
            torch.random.get_rng_state(),
        )
        torch.manual_seed(42)
        model = config.build_model()

        normalization = AtmosphericNormalization(2, 2)
        normalization.update(torch.randn(4, 2, 2, 3, 4))
        normalization.finalize()

        initial_data = ERA5LoadedData(
            fields=torch.randn(1, 2, 2, 3, 4),
            timestamps=(initial_timestamp,),
            pressure_levels=(500, 850),
            latitude=latitude.numpy(),
            longitude=longitude.numpy(),
        )

        observation_data = ERA5LoadedData(
            fields=torch.randn(1, 2, 2, 3, 4),
            timestamps=(valid_timestamp,),
            pressure_levels=(500, 850),
            latitude=latitude.numpy(),
            longitude=longitude.numpy(),
        )

        def load_synthetic_era5(file_specs, timestamps):
            if timestamps == (initial_timestamp,):
                return initial_data
            if timestamps == (valid_timestamp,):
                return observation_data
            self.fail(f"Unexpected requested timestamps: {timestamps}")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_path = root / "model_6h.pt"
            artifact_path = root / "forecast.pt"
            report_path = root / "verification.json"

            export_inference_checkpoint(
                path=checkpoint_path,
                model=model,
                normalization=normalization,
                model_config=config,
                pressure_hpa=pressure,
                latitude_deg=latitude,
                longitude_deg=longitude,
                metadata={"source": "end-to-end-test"},
            )

            file_specs = [
                (date(2020, 1, 1), root / "day.nc"),
            ]

            with patch(
                "mini_pangu.cli.load_requested_era5",
                side_effect=load_synthetic_era5,
            ) as load_era5:
                result = run_forecast(
                    checkpoints=[(6, checkpoint_path)],
                    file_specs=file_specs,
                    initial_timestamp=initial_timestamp,
                    forecast_hours=6,
                    output_path=artifact_path,
                    device="cpu",
                )

                self.assertEqual(result, artifact_path)
                self.assertTrue(artifact_path.is_file())

                verification_result = run_verification(
                    artifact_path=artifact_path,
                    file_specs=file_specs,
                    output_path=report_path,
                )

            self.assertEqual(verification_result, report_path)
            self.assertEqual(load_era5.call_count, 2)
            self.assertTrue(report_path.is_file())

            report = json.loads(report_path.read_text())

            self.assertEqual(report["lead_times_hours"], [6])
            self.assertEqual(
                report["valid_times"],
                ["2020-01-01T06:00:00"],
            )
            self.assertEqual(
                report["metric_dimensions"],
                ["lead_time", "channel", "pressure_level"],
            )
            self.assertEqual(len(report["rmse"]), 1)
            self.assertEqual(len(report["mae"]), 1)
            self.assertTrue(
                all(
                    np.isfinite(value)
                    for metric in (report["rmse"], report["mae"])
                    for channel in metric[0]
                    for value in channel
                )
            )


if __name__ == "__main__":
    unittest.main()
