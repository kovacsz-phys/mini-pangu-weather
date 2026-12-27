"""Tests for portable hierarchical inference checkpoints."""

import tempfile
import unittest
from pathlib import Path

import torch

from mini_pangu import (
    AtmosphericNormalization,
    InferenceBundle,
    ModelConfig,
    MiniPanguForecastModel3D,
    export_inference_checkpoint,
    load_hierarchical_checkpoints,
)


class TestInferenceCheckpoints(unittest.TestCase):

    def setUp(self):
        self.pressure = torch.tensor([500.0, 850.0])
        self.latitude = torch.tensor([-60.0, 0.0, 60.0])
        self.longitude = torch.tensor([0.0, 90.0, 180.0, 270.0])

        self.config_6 = self.make_config(6)
        self.config_24 = self.make_config(24)

        self.norm_6 = self.make_normalization()
        self.norm_24 = self.make_normalization()

        self.model_6 = self.config_6.build_model()
        self.model_24 = self.config_24.build_model()

    @staticmethod
    def make_config(horizon):
        return ModelConfig(
            in_channels=2,
            out_channels=2,
            embedding_dim=4,
            patch_size=(1, 1, 1),
            num_heads=1,
            depth=1,
            window_size=(1, 2, 2),
            use_relative_position_bias=False,
            forecast_horizon_hours=horizon,
        )

    @staticmethod
    def make_normalization():
        normalization = AtmosphericNormalization(2, 2)
        values = torch.randn(4, 2, 2, 3, 4) * 2.0 + 10.0
        normalization.update(values)
        normalization.finalize()
        return normalization

    def export(self, path, model, normalization, config, **overrides):
        arguments = {
            "path": path,
            "model": model,
            "normalization": normalization,
            "model_config": config,
            "pressure_hpa": self.pressure,
            "latitude_deg": self.latitude,
            "longitude_deg": self.longitude,
            "metadata": {"source": "unit-test"},
        }
        arguments.update(overrides)
        export_inference_checkpoint(**arguments)

    def test_single_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_6h.pt"

            self.export(
                path,
                self.model_6,
                self.norm_6,
                self.config_6,
            )

            bundle = load_hierarchical_checkpoints({6: path})

        self.assertIsInstance(bundle, InferenceBundle)
        self.assertEqual(tuple(bundle.models), (6,))
        self.assertEqual(bundle.model_configs[6], self.config_6)
        self.assertEqual(
            bundle.metadata[6]["user_metadata"],
            {"source": "unit-test"},
        )
        self.assertTrue(bundle.models[6][1].fitted.item())
        self.assertAlmostEqual(bundle.models[6][1].eps, self.norm_6.eps)

        torch.testing.assert_close(bundle.pressure_hpa, self.pressure)
        torch.testing.assert_close(bundle.latitude_deg, self.latitude)
        torch.testing.assert_close(bundle.longitude_deg, self.longitude)

    def test_two_horizon_checkpoints_load_together(self):
        with tempfile.TemporaryDirectory() as directory:
            path_6 = Path(directory) / "model_6h.pt"
            path_24 = Path(directory) / "model_24h.pt"

            self.export(
                path_6,
                self.model_6,
                self.norm_6,
                self.config_6,
            )
            self.export(
                path_24,
                self.model_24,
                self.norm_24,
                self.config_24,
            )

            bundle = load_hierarchical_checkpoints({
                6: path_6,
                24: path_24,
            })

        self.assertEqual(tuple(bundle.models), (6, 24))
        self.assertEqual(bundle.model_configs[6].forecast_horizon_hours, 6)
        self.assertEqual(bundle.model_configs[24].forecast_horizon_hours, 24)

    def test_loaded_bundle_runs_thirty_hour_forecast(self):
        with tempfile.TemporaryDirectory() as directory:
            path_6 = Path(directory) / "model_6h.pt"
            path_24 = Path(directory) / "model_24h.pt"

            self.export(
                path_6,
                self.model_6,
                self.norm_6,
                self.config_6,
            )
            self.export(
                path_24,
                self.model_24,
                self.norm_24,
                self.config_24,
            )

            bundle = load_hierarchical_checkpoints({
                6: path_6,
                24: path_24,
            })

            initial = torch.randn(1, 2, 2, 3, 4)
            result = bundle.forecast(initial, forecast_hours=30)

        self.assertEqual(result.lead_times_hours, (24, 30))
        self.assertEqual(result.forecasts.shape, (1, 2, 2, 2, 3, 4))
        self.assertTrue(torch.isfinite(result.forecasts).all())

    def test_grid_dimension_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_6h.pt"
            self.export(
                path,
                self.model_6,
                self.norm_6,
                self.config_6,
            )
            bundle = load_hierarchical_checkpoints({6: path})

            with self.assertRaisesRegex(ValueError, "grid"):
                bundle.forecast(torch.randn(1, 2, 2, 4, 4), 6)

    def test_different_pressure_coordinates_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path_6 = Path(directory) / "model_6h.pt"
            path_24 = Path(directory) / "model_24h.pt"

            self.export(
                path_6,
                self.model_6,
                self.norm_6,
                self.config_6,
            )
            self.export(
                path_24,
                self.model_24,
                self.norm_24,
                self.config_24,
                pressure_hpa=torch.tensor([700.0, 850.0]),
            )

            with self.assertRaisesRegex(ValueError, "Pressure coordinates"):
                load_hierarchical_checkpoints({
                    6: path_6,
                    24: path_24,
                })

    def test_different_latitude_coordinates_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path_6 = Path(directory) / "model_6h.pt"
            path_24 = Path(directory) / "model_24h.pt"

            self.export(
                path_6,
                self.model_6,
                self.norm_6,
                self.config_6,
            )
            self.export(
                path_24,
                self.model_24,
                self.norm_24,
                self.config_24,
                latitude_deg=torch.tensor([-45.0, 0.0, 45.0]),
            )

            with self.assertRaisesRegex(ValueError, "Latitude coordinates"):
                load_hierarchical_checkpoints({
                    6: path_6,
                    24: path_24,
                })

    def test_different_longitude_coordinates_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path_6 = Path(directory) / "model_6h.pt"
            path_24 = Path(directory) / "model_24h.pt"

            self.export(
                path_6,
                self.model_6,
                self.norm_6,
                self.config_6,
            )
            self.export(
                path_24,
                self.model_24,
                self.norm_24,
                self.config_24,
                longitude_deg=torch.tensor([0.0, 90.0, 180.0, 260.0]),
            )

            with self.assertRaisesRegex(ValueError, "Longitude coordinates"):
                load_hierarchical_checkpoints({
                    6: path_6,
                    24: path_24,
                })

    def test_checkpoint_registered_under_wrong_horizon_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_6h.pt"
            self.export(
                path,
                self.model_6,
                self.norm_6,
                self.config_6,
            )

            with self.assertRaisesRegex(ValueError, "registered as 24 hours"):
                load_hierarchical_checkpoints({24: path})

    def test_empty_checkpoint_mapping_is_rejected(self):
        with self.assertRaises(ValueError):
            load_hierarchical_checkpoints({})

    def test_invalid_horizon_key_is_rejected(self):
        with self.assertRaises(ValueError):
            load_hierarchical_checkpoints({True: "unused.pt"})

    def test_missing_checkpoint_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            load_hierarchical_checkpoints({6: "missing-inference-checkpoint.pt"})

    def test_export_rejects_unfitted_normalization(self):
        unfitted = AtmosphericNormalization(2, 2)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"

            with self.assertRaises(ValueError):
                self.export(
                    path,
                    self.model_6,
                    unfitted,
                    self.config_6,
                )

            self.assertFalse(path.exists())

    def test_export_rejects_model_configuration_mismatch(self):
        wrong_config = self.make_config(24)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"

            with self.assertRaises(ValueError):
                self.export(
                    path,
                    self.model_6,
                    self.norm_6,
                    wrong_config,
                )

            self.assertFalse(path.exists())

    def test_export_rejects_wrong_pressure_level_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"

            with self.assertRaisesRegex(ValueError, "pressure levels"):
                self.export(
                    path,
                    self.model_6,
                    self.norm_6,
                    self.config_6,
                    pressure_hpa=torch.tensor([500.0]),
                )

            self.assertFalse(path.exists())

    def test_export_rejects_non_positive_pressure_coordinates(self):
        for pressure in (
            torch.tensor([0.0, 850.0]),
            torch.tensor([-1.0, 850.0]),
        ):
            with self.subTest(pressure=pressure.tolist()):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "invalid.pt"
                    with self.assertRaisesRegex(ValueError, "strictly positive"):
                        self.export(
                            path, self.model_6, self.norm_6, self.config_6,
                            pressure_hpa=pressure,
                        )
                    self.assertFalse(path.exists())

    def test_export_rejects_out_of_range_latitude(self):
        for latitude in (
            torch.tensor([-90.1, 0.0, 60.0]),
            torch.tensor([-60.0, 0.0, 90.1]),
        ):
            with self.subTest(latitude=latitude.tolist()):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "invalid.pt"
                    with self.assertRaisesRegex(ValueError, r"\[-90, 90\]"):
                        self.export(
                            path, self.model_6, self.norm_6, self.config_6,
                            latitude_deg=latitude,
                        )
                    self.assertFalse(path.exists())

    def test_export_rejects_out_of_range_longitude(self):
        for longitude in (
            torch.tensor([-0.1, 90.0, 180.0, 270.0]),
            torch.tensor([0.0, 90.0, 180.0, 360.0]),
        ):
            with self.subTest(longitude=longitude.tolist()):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "invalid.pt"
                    with self.assertRaisesRegex(ValueError, r"\[0, 360\)"):
                        self.export(
                            path, self.model_6, self.norm_6, self.config_6,
                            longitude_deg=longitude,
                        )
                    self.assertFalse(path.exists())

    def test_forecast_rejects_pressure_level_count_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_6h.pt"
            self.export(path, self.model_6, self.norm_6, self.config_6)
            bundle = load_hierarchical_checkpoints({6: path})

            with self.assertRaisesRegex(ValueError, "pressure levels"):
                bundle.forecast(torch.randn(1, 2, 1, 3, 4), 6)

    def test_export_rejects_non_finite_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"

            with self.assertRaisesRegex(ValueError, "finite"):
                self.export(
                    path,
                    self.model_6,
                    self.norm_6,
                    self.config_6,
                    latitude_deg=torch.tensor([-45.0, float("nan"), 45.0]),
                )

            self.assertFalse(path.exists())

    def test_export_rejects_non_json_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"

            with self.assertRaisesRegex(ValueError, "JSON-compatible"):
                self.export(
                    path,
                    self.model_6,
                    self.norm_6,
                    self.config_6,
                    metadata={"invalid": object()},
                )

            self.assertFalse(path.exists())


    def test_loader_rejects_boolean_inference_schema_version(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"
            self.export(path, self.model_6, self.norm_6, self.config_6)

            payload = torch.load(path, weights_only=False)
            payload["metadata"]["mini_pangu_inference"]["schema_version"] = True
            torch.save(payload, path)

            with self.assertRaisesRegex(ValueError, "schema"):
                load_hierarchical_checkpoints({6: path})

    def test_loader_rejects_unexpected_model_config_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"
            self.export(path, self.model_6, self.norm_6, self.config_6)

            payload = torch.load(path, weights_only=False)
            payload["metadata"]["mini_pangu_inference"]["model_config"][
                "unexpected"
            ] = 1
            torch.save(payload, path)

            with self.assertRaisesRegex(ValueError, "configuration fields"):
                load_hierarchical_checkpoints({6: path})

    def test_loader_rejects_non_dictionary_user_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"
            self.export(path, self.model_6, self.norm_6, self.config_6)

            payload = torch.load(path, weights_only=False)
            payload["metadata"]["user_metadata"] = []
            torch.save(payload, path)

            with self.assertRaisesRegex(ValueError, "user_metadata"):
                load_hierarchical_checkpoints({6: path})


if __name__ == "__main__":
    unittest.main()
