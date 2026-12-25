import unittest

import torch
from torch import nn

from mini_pangu import (
    AtmosphericNormalization,
    HierarchicalForecast,
    hierarchical_forecast,
)


class AddOneModel(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.in_channels = 2
        self.out_channels = 2
        self.forecast_horizon_hours = horizon
        self.anchor = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        x,
        pressure_hpa,
        latitude_deg,
        longitude_deg,
    ):
        return x + 1.0 + self.anchor * 0.0


class InvalidShapeModel(AddOneModel):
    def forward(
        self,
        x,
        pressure_hpa,
        latitude_deg,
        longitude_deg,
    ):
        return x[:, :1]


class FailingModel(AddOneModel):
    def forward(
        self,
        x,
        pressure_hpa,
        latitude_deg,
        longitude_deg,
    ):
        raise RuntimeError("synthetic model failure")


class TestHierarchicalForecast(unittest.TestCase):

    def setUp(self):
        self.norm_6 = self.make_normalization(offset=10.0)
        self.norm_24 = self.make_normalization(offset=100.0)

        self.model_6 = AddOneModel(6)
        self.model_24 = AddOneModel(24)

        self.models = {
            6: (self.model_6, self.norm_6),
            24: (self.model_24, self.norm_24),
        }

        self.initial_state = torch.full(
            (1, 2, 2, 3, 4),
            12.0,
        )

        self.pressure = torch.tensor([500.0, 850.0])
        self.latitude = torch.tensor([-45.0, 0.0, 45.0])
        self.longitude = torch.tensor([0.0, 90.0, 180.0, 270.0])

    @staticmethod
    def make_normalization(offset):
        normalization = AtmosphericNormalization(2, 2)

        data = torch.empty(4, 2, 2, 3, 4)

        for channel in range(2):
            for level in range(2):
                data[:, channel, level] = (
                    offset
                    + channel * 5.0
                    + level * 2.0
                    + torch.arange(4).view(4, 1, 1)
                )

        normalization.update(data)
        normalization.finalize()
        return normalization

    def forecast(self, forecast_hours, **overrides):
        arguments = {
            "models": self.models,
            "initial_state": self.initial_state,
            "pressure_hpa": self.pressure,
            "latitude_deg": self.latitude,
            "longitude_deg": self.longitude,
            "forecast_hours": forecast_hours,
        }
        arguments.update(overrides)
        return hierarchical_forecast(**arguments)

    def test_six_hour_forecast(self):
        result = self.forecast(6)

        self.assertEqual(result.lead_times_hours, (6,))
        self.assertEqual(result.forecasts.shape, (1, 1, 2, 2, 3, 4))

    def test_eighteen_hour_forecast_uses_three_six_hour_steps(self):
        result = self.forecast(18)

        self.assertEqual(result.lead_times_hours, (6, 12, 18))
        self.assertEqual(result.forecasts.shape, (1, 3, 2, 2, 3, 4))

    def test_twenty_four_hour_forecast_prefers_direct_model(self):
        result = self.forecast(24)

        self.assertEqual(result.lead_times_hours, (24,))
        self.assertEqual(result.forecasts.shape[1], 1)

    def test_thirty_hour_forecast_uses_twenty_four_then_six(self):
        result = self.forecast(30)

        self.assertEqual(result.lead_times_hours, (24, 30))
        self.assertEqual(result.forecasts.shape[1], 2)

    def test_forty_eight_hour_forecast_uses_two_direct_steps(self):
        result = self.forecast(48)

        self.assertEqual(result.lead_times_hours, (24, 48))
        self.assertEqual(result.forecasts.shape[1], 2)

    def test_short_model_can_be_used_without_long_model(self):
        result = self.forecast(18, models={6: self.models[6]})

        self.assertEqual(result.lead_times_hours, (6, 12, 18))

    def test_long_model_can_be_used_without_short_model(self):
        result = self.forecast(48, models={24: self.models[24]})

        self.assertEqual(result.lead_times_hours, (24, 48))

    def test_unrepresentable_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            self.forecast(10)

    def test_horizon_selection_finds_exact_solution_after_greedy_dead_end(self):
        models = {
            3: (AddOneModel(3), self.norm_6),
            4: (AddOneModel(4), self.norm_24),
        }

        result = self.forecast(6, models=models)

        self.assertEqual(result.lead_times_hours, (3, 6))
        self.assertEqual(result.forecasts.shape[1], 2)

    def test_distinct_normalizations_are_used(self):
        result = self.forecast(30)

        increment_24 = self.norm_24.std.clamp_min(
            self.norm_24.eps
        ).view(1, 2, 2, 1, 1)

        increment_6 = self.norm_6.std.clamp_min(
            self.norm_6.eps
        ).view(1, 2, 2, 1, 1)

        expected_first = self.initial_state + increment_24
        expected_second = expected_first + increment_6

        torch.testing.assert_close(
            result.forecasts[:, 0],
            expected_first,
        )
        torch.testing.assert_close(
            result.forecasts[:, 1],
            expected_second,
        )

    def test_output_is_in_physical_units(self):
        result = self.forecast(24)

        expected = self.initial_state + self.norm_24.std.view(
            1, 2, 2, 1, 1
        )

        torch.testing.assert_close(result.forecasts[:, 0], expected)

    def test_gradients_are_disabled(self):
        result = self.forecast(30)

        self.assertFalse(result.forecasts.requires_grad)

    def test_model_modes_are_restored(self):
        self.model_6.train()
        self.model_24.eval()

        self.forecast(30)

        self.assertTrue(self.model_6.training)
        self.assertFalse(self.model_24.training)

    def test_child_module_modes_are_restored(self):
        child = nn.Dropout()
        self.model_24.add_module("dropout", child)

        self.model_24.train()
        child.eval()

        self.forecast(24)

        self.assertTrue(self.model_24.training)
        self.assertFalse(child.training)

    def test_modes_are_restored_after_model_failure(self):
        failing = FailingModel(24)
        failing.train()

        models = {
            6: self.models[6],
            24: (failing, self.norm_24),
        }

        with self.assertRaises(RuntimeError):
            self.forecast(24, models=models)

        self.assertTrue(failing.training)
        self.assertTrue(self.model_6.training)

    def test_invalid_model_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            self.forecast(
                24,
                models={24: (self.model_6, self.norm_24)},
            )

    def test_unfitted_normalization_is_rejected(self):
        unfitted = AtmosphericNormalization(2, 2)

        with self.assertRaises(RuntimeError):
            self.forecast(
                24,
                models={24: (self.model_24, unfitted)},
            )

    def test_invalid_model_output_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            self.forecast(
                24,
                models={
                    24: (InvalidShapeModel(24), self.norm_24)
                },
            )

    def test_invalid_forecast_hours_are_rejected(self):
        for hours in (0, -6, 1.5, True):
            with self.subTest(hours=hours):
                with self.assertRaises(ValueError):
                    self.forecast(hours)

    def test_empty_model_registry_is_rejected(self):
        with self.assertRaises(ValueError):
            self.forecast(6, models={})

    def test_invalid_initial_state_is_rejected(self):
        with self.assertRaises(ValueError):
            self.forecast(
                6,
                initial_state=torch.randn(2, 2, 3, 4),
            )

    def test_non_finite_initial_state_is_rejected(self):
        invalid = self.initial_state.clone()
        invalid[0, 0, 0, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            self.forecast(6, initial_state=invalid)

    def test_result_rejects_mismatched_lead_times(self):
        with self.assertRaises(ValueError):
            HierarchicalForecast(
                forecasts=torch.zeros(1, 2, 2, 2, 3, 4),
                lead_times_hours=(6,),
            )

    def test_mps_hierarchical_forecast(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")

        models = {
            6: (
                AddOneModel(6).to("mps"),
                self.norm_6.to("mps"),
            ),
            24: (
                AddOneModel(24).to("mps"),
                self.norm_24.to("mps"),
            ),
        }

        result = hierarchical_forecast(
            models=models,
            initial_state=self.initial_state.to("mps"),
            pressure_hpa=self.pressure.to("mps"),
            latitude_deg=self.latitude.to("mps"),
            longitude_deg=self.longitude.to("mps"),
            forecast_hours=30,
        )

        torch.mps.synchronize()

        self.assertEqual(result.forecasts.device.type, "mps")
        self.assertEqual(result.lead_times_hours, (24, 30))
        self.assertTrue(torch.isfinite(result.forecasts).all().item())


if __name__ == "__main__":
    unittest.main()
