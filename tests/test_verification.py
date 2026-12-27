"""Tests for forecast persistence and timestamp-aligned verification."""

from datetime import datetime, timedelta, timezone
import tempfile
import unittest
from pathlib import Path

import torch

from mini_pangu import (
    ForecastArtifact,
    ForecastVerification,
    HierarchicalForecast,
    load_forecast_artifact,
    save_forecast_artifact,
    verify_forecast,
)


class TestForecastVerification(unittest.TestCase):

    def setUp(self):
        self.initial_timestamp = datetime(2020, 1, 1, 0, 0)

        self.pressure = torch.tensor([500.0, 850.0])
        self.latitude = torch.tensor([-60.0, 0.0, 60.0])
        self.longitude = torch.tensor([0.0, 90.0, 180.0, 270.0])

        # Two selected forecast lead times, not necessarily every
        # six-hour interval.
        predictions = torch.zeros(1, 2, 2, 2, 3, 4)

        self.forecast = HierarchicalForecast(
            forecasts=predictions,
            lead_times_hours=(6, 24),
        )

        self.artifact = ForecastArtifact(
            forecast=self.forecast,
            initial_timestamp=self.initial_timestamp,
            pressure_hpa=self.pressure,
            latitude_deg=self.latitude,
            longitude_deg=self.longitude,
            metadata={"experiment": "synthetic-test"},
        )

    def make_observations(self, values=1.0):
        return torch.full(
            (2, 1, 2, 2, 3, 4),
            values,
            dtype=torch.float32,
        )

    def make_timestamps(self):
        return (
            self.initial_timestamp + timedelta(hours=6),
            self.initial_timestamp + timedelta(hours=24),
        )

    def test_artifact_valid_times_are_calculated_correctly(self):
        self.assertEqual(
            self.artifact.valid_times,
            self.make_timestamps(),
        )

    def test_forecast_artifact_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecast.pt"

            save_forecast_artifact(
                path,
                self.forecast,
                self.initial_timestamp,
                self.pressure,
                self.latitude,
                self.longitude,
                metadata={"experiment": "synthetic-test"},
            )

            restored = load_forecast_artifact(path)

        self.assertEqual(
            restored.forecast.lead_times_hours,
            (6, 24),
        )
        self.assertEqual(
            restored.initial_timestamp,
            self.initial_timestamp,
        )
        self.assertEqual(
            restored.valid_times,
            self.make_timestamps(),
        )
        self.assertEqual(
            restored.metadata,
            {"experiment": "synthetic-test"},
        )

        torch.testing.assert_close(
            restored.forecast.forecasts,
            self.forecast.forecasts,
        )
        torch.testing.assert_close(
            restored.pressure_hpa,
            self.pressure,
        )
        torch.testing.assert_close(
            restored.latitude_deg,
            self.latitude,
        )
        torch.testing.assert_close(
            restored.longitude_deg,
            self.longitude,
        )

    def test_save_creates_parent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "forecast.pt"

            save_forecast_artifact(
                path,
                self.forecast,
                self.initial_timestamp,
                self.pressure,
                self.latitude,
                self.longitude,
            )

            self.assertTrue(path.is_file())

    def test_exact_zero_error(self):
        observations = self.make_observations(values=0.0)

        result = verify_forecast(
            self.artifact,
            observations,
            self.make_timestamps(),
            self.latitude,
            self.pressure,
            self.longitude,
        )

        self.assertEqual(result.rmse.shape, (2, 2, 2))
        self.assertEqual(result.mae.shape, (2, 2, 2))
        self.assertTrue(torch.equal(result.rmse, torch.zeros_like(result.rmse)))
        self.assertTrue(torch.equal(result.mae, torch.zeros_like(result.mae)))

    def test_constant_error_has_exact_rmse_and_mae(self):
        observations = self.make_observations(values=3.0)

        result = verify_forecast(
            self.artifact,
            observations,
            self.make_timestamps(),
            self.latitude,
            self.pressure,
            self.longitude,
        )

        torch.testing.assert_close(
            result.rmse,
            torch.full((2, 2, 2), 3.0),
        )
        torch.testing.assert_close(
            result.mae,
            torch.full((2, 2, 2), 3.0),
        )

    def test_forecast_and_observation_batch_axes_are_aligned(self):
        predictions = torch.zeros(2, 2, 2, 2, 3, 4)
        predictions[0, 0] = 1.0
        predictions[1, 0] = 3.0
        predictions[0, 1] = 2.0
        predictions[1, 1] = 4.0

        forecast = HierarchicalForecast(
            forecasts=predictions,
            lead_times_hours=(6, 24),
        )

        artifact = ForecastArtifact(
            forecast=forecast,
            initial_timestamp=self.initial_timestamp,
            pressure_hpa=self.pressure,
            latitude_deg=self.latitude,
            longitude_deg=self.longitude,
            metadata={},
        )

        observations = torch.zeros(2, 2, 2, 2, 3, 4)
        observations[0, 0] = 1.0
        observations[0, 1] = 3.0
        observations[1, 0] = 2.0
        observations[1, 1] = 4.0

        result = verify_forecast(
            artifact,
            observations,
            self.make_timestamps(),
            self.latitude,
            self.pressure,
            self.longitude,
        )

        torch.testing.assert_close(
            result.rmse,
            torch.zeros(2, 2, 2),
        )
        torch.testing.assert_close(
            result.mae,
            torch.zeros(2, 2, 2),
        )


    def test_metrics_are_calculated_per_lead_time(self):
        observations = torch.stack(
            (
                torch.ones(1, 2, 2, 3, 4),
                torch.full((1, 2, 2, 3, 4), 2.0),
            )
        )

        result = verify_forecast(
            self.artifact,
            observations,
            self.make_timestamps(),
            self.latitude,
            self.pressure,
            self.longitude,
        )

        torch.testing.assert_close(
            result.rmse[0],
            torch.ones(2, 2),
        )
        torch.testing.assert_close(
            result.rmse[1],
            torch.full((2, 2), 2.0),
        )

    def test_latitude_weighting_is_applied(self):
        observations = torch.zeros(2, 1, 2, 2, 3, 4)

        # Only the polar-most latitude row has an error of 2.
        observations[:, :, :, :, 0, :] = 2.0

        result = verify_forecast(
            self.artifact,
            observations,
            self.make_timestamps(),
            self.latitude,
            self.pressure,
            self.longitude,
        )

        # cos(-60)=0.5, cos(0)=1, cos(60)=0.5.
        # Weighted MSE = (0.5 * 4) / (0.5 + 1 + 0.5) = 1.
        torch.testing.assert_close(
            result.rmse,
            torch.ones(2, 2, 2),
        )

        torch.testing.assert_close(
            result.mae,
            torch.full((2, 2, 2), 0.5),
        )

    def test_metrics_retain_channel_and_level_dimensions(self):
        observations = torch.zeros(2, 1, 2, 2, 3, 4)

        observations[:, :, 0, 0] = 1.0
        observations[:, :, 0, 1] = 2.0
        observations[:, :, 1, 0] = 3.0
        observations[:, :, 1, 1] = 4.0

        result = verify_forecast(
            self.artifact,
            observations,
            self.make_timestamps(),
            self.latitude,
            self.pressure,
            self.longitude,
        )

        expected = torch.tensor([
            [1.0, 2.0],
            [3.0, 4.0],
        ])

        torch.testing.assert_close(result.rmse[0], expected)
        torch.testing.assert_close(result.mae[0], expected)

    def test_timestamp_mismatch_is_rejected(self):
        wrong_times = (
            self.initial_timestamp + timedelta(hours=12),
            self.initial_timestamp + timedelta(hours=24),
        )

        with self.assertRaisesRegex(ValueError, "exactly match"):
            verify_forecast(
                self.artifact,
                self.make_observations(),
                wrong_times,
                self.latitude,
                self.pressure,
                self.longitude,
            )

    def test_timestamp_order_mismatch_is_rejected(self):
        wrong_times = tuple(reversed(self.make_timestamps()))

        with self.assertRaisesRegex(ValueError, "exactly match"):
            verify_forecast(
                self.artifact,
                self.make_observations(),
                wrong_times,
                self.latitude,
                self.pressure,
                self.longitude,
            )

    def test_missing_observation_timestamp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly match"):
            verify_forecast(
                self.artifact,
                self.make_observations(),
                self.make_timestamps()[:1],
                self.latitude,
                self.pressure,
                self.longitude,
            )

    def test_observation_shape_mismatch_is_rejected(self):
        observations = torch.zeros(2, 1, 2, 2, 2, 4)

        with self.assertRaisesRegex(ValueError, "Observation shape"):
            verify_forecast(
                self.artifact,
                observations,
                self.make_timestamps(),
                self.latitude,
                self.pressure,
                self.longitude,
            )

    def test_observation_latitude_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "latitude coordinates"):
            verify_forecast(
                self.artifact,
                self.make_observations(),
                self.make_timestamps(),
                torch.tensor([-45.0, 0.0, 45.0]),
                self.pressure,
                self.longitude,
            )

    def test_observation_pressure_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pressure coordinates"):
            verify_forecast(
                self.artifact,
                self.make_observations(),
                self.make_timestamps(),
                self.latitude,
                torch.tensor([500.0, 700.0, 900.0]),
                self.longitude,
            )

    def test_observation_longitude_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "longitude coordinates"):
            verify_forecast(
                self.artifact,
                self.make_observations(),
                self.make_timestamps(),
                self.latitude,
                self.pressure,
                torch.tensor([0.0, 90.0, 181.0, 270.0]),
            )

    def test_non_finite_observations_are_rejected(self):
        observations = self.make_observations()
        observations[0, 0, 0, 0, 0, 0] = float("nan")

        with self.assertRaisesRegex(ValueError, "non-finite"):
            verify_forecast(
                self.artifact,
                observations,
                self.make_timestamps(),
                self.latitude,
                self.pressure,
                self.longitude,
            )

    def test_invalid_forecast_grid_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Latitude coordinate count"):
            ForecastArtifact(
                forecast=self.forecast,
                initial_timestamp=self.initial_timestamp,
                pressure_hpa=self.pressure,
                latitude_deg=torch.tensor([-45.0, 45.0]),
                longitude_deg=self.longitude,
                metadata={},
            )

    def test_invalid_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "JSON-compatible"):
            ForecastArtifact(
                forecast=self.forecast,
                initial_timestamp=self.initial_timestamp,
                pressure_hpa=self.pressure,
                latitude_deg=self.latitude,
                longitude_deg=self.longitude,
                metadata={"invalid": object()},
            )

    def test_invalid_timestamp_is_rejected(self):
        with self.assertRaises(TypeError):
            ForecastArtifact(
                forecast=self.forecast,
                initial_timestamp="2020-01-01",
                pressure_hpa=self.pressure,
                latitude_deg=self.latitude,
                longitude_deg=self.longitude,
                metadata={},
            )

    def test_verification_result_rejects_non_finite_metrics(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            ForecastVerification(
                rmse=torch.full((2, 2, 2), float("nan")),
                mae=torch.zeros(2, 2, 2),
                lead_times_hours=(6, 24),
                valid_times=self.make_timestamps(),
            )

    def test_timezone_aware_timestamps_are_supported(self):
        initial = datetime(
            2020, 1, 1, 0, 0, tzinfo=timezone.utc
        )

        artifact = ForecastArtifact(
            forecast=self.forecast,
            initial_timestamp=initial,
            pressure_hpa=self.pressure,
            latitude_deg=self.latitude,
            longitude_deg=self.longitude,
            metadata={},
        )

        timestamps = (
            initial + timedelta(hours=6),
            initial + timedelta(hours=24),
        )

        result = verify_forecast(
            artifact,
            self.make_observations(),
            timestamps,
            self.latitude,
            self.pressure,
            self.longitude,
        )

        self.assertEqual(result.valid_times, timestamps)




    def test_artifact_rejects_non_positive_pressure(self):
        for value in (0.0, -1.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ForecastArtifact(
                        self.forecast, self.initial_timestamp,
                        torch.tensor([value, 850.0]), self.latitude,
                        self.longitude, {},
                    )

    def test_artifact_rejects_invalid_longitude(self):
        for value in (-0.1, 360.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ForecastArtifact(
                        self.forecast, self.initial_timestamp,
                        self.pressure, self.latitude,
                        torch.tensor([0.0, 90.0, 180.0, value]), {},
                    )

    def test_artifact_rejects_empty_forecast_dimensions(self):
        forecast = HierarchicalForecast(
            forecasts=torch.zeros(0, 2, 2, 2, 3, 4),
            lead_times_hours=(6, 24),
        )
        with self.assertRaisesRegex(ValueError, "dimensions must be non-zero"):
            ForecastArtifact(
                forecast, self.initial_timestamp, self.pressure,
                self.latitude, self.longitude, {},
            )

    def test_verification_rejects_invalid_observation_coordinates(self):
        with self.assertRaises(ValueError):
            verify_forecast(
                self.artifact, self.make_observations(),
                self.make_timestamps(), self.latitude,
                torch.tensor([0.0, 850.0]), self.longitude,
            )
        with self.assertRaises(ValueError):
            verify_forecast(
                self.artifact, self.make_observations(),
                self.make_timestamps(), self.latitude, self.pressure,
                torch.tensor([0.0, 90.0, 180.0, 360.0]),
            )

    def test_verification_rejects_empty_observations(self):
        with self.assertRaisesRegex(ValueError, "dimensions must be non-zero"):
            verify_forecast(
                self.artifact, torch.zeros(2, 1, 2, 2, 0, 4),
                self.make_timestamps(), self.latitude,
                self.pressure, self.longitude,
            )

    def test_verification_metrics_require_floating_point(self):
        with self.assertRaisesRegex(TypeError, "rmse must be floating-point"):
            ForecastVerification(
                torch.zeros(2, 2, 2, dtype=torch.int64),
                torch.zeros(2, 2, 2), (6, 24), self.make_timestamps(),
            )

    def test_verification_metrics_must_be_non_negative(self):
        with self.assertRaisesRegex(ValueError, "RMSE must be non-negative"):
            ForecastVerification(
                torch.full((2, 2, 2), -1.0),
                torch.zeros(2, 2, 2), (6, 24), self.make_timestamps(),
            )

    def test_verification_rejects_invalid_lead_times(self):
        for lead_times in ((6, 6), (24, 6), (0, 24), (True, 24), ()):
            with self.subTest(lead_times=lead_times):
                with self.assertRaises((TypeError, ValueError)):
                    ForecastVerification(
                        torch.zeros(2, 2, 2), torch.zeros(2, 2, 2),
                        lead_times, self.make_timestamps(),
                    )

    def test_verification_rejects_invalid_valid_timestamps(self):
        with self.assertRaises(TypeError):
            ForecastVerification(
                torch.zeros(2, 2, 2), torch.zeros(2, 2, 2),
                (6, 24), (self.make_timestamps()[0], "invalid"),
            )

    def test_loader_rejects_boolean_artifact_version(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecast.pt"
            save_forecast_artifact(
                path, self.forecast, self.initial_timestamp,
                self.pressure, self.latitude, self.longitude,
            )
            payload = torch.load(path, weights_only=False)
            payload["version"] = True
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "version"):
                load_forecast_artifact(path)

    def test_loader_rejects_non_string_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forecast.pt"
            save_forecast_artifact(
                path, self.forecast, self.initial_timestamp,
                self.pressure, self.latitude, self.longitude,
            )
            payload = torch.load(path, weights_only=False)
            payload["initial_timestamp"] = 20200101
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "timestamp"):
                load_forecast_artifact(path)


if __name__ == "__main__":
    unittest.main()
