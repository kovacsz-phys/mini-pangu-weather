import unittest

import torch
from torch import nn

from mini_pangu import AtmosphericNormalization
from mini_pangu.rollout import autoregressive_forecast


class AddOneForecastModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_channels = 2
        self.out_channels = 2
        self.forecast_horizon_hours = 6
        self.anchor = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        x,
        pressure_hpa,
        latitude_deg,
        longitude_deg,
    ):
        return x + 1.0 + self.anchor * 0.0


class TestAutoregressiveForecast(unittest.TestCase):

    def setUp(self):
        self.normalization = AtmosphericNormalization(
            num_channels=2,
            num_levels=2,
        )

        training_data = torch.empty(4, 2, 2, 3, 4)

        for channel in range(2):
            for level in range(2):
                training_data[:, channel, level] = (
                    10.0 + channel * 5.0 + level * 2.0
                    + torch.arange(4).view(4, 1, 1)
                )

        self.normalization.update(training_data)
        self.normalization.finalize()

        self.model = AddOneForecastModel()

        self.initial_state = torch.empty(1, 2, 2, 3, 4)

        for channel in range(2):
            for level in range(2):
                self.initial_state[:, channel, level] = (
                    self.normalization.mean[channel, level] + 1.0
                )

        self.pressure = torch.tensor([500.0, 850.0])
        self.latitude = torch.tensor([-45.0, 0.0, 45.0])
        self.longitude = torch.tensor([0.0, 90.0, 180.0, 270.0])

    def forecast(self, **overrides):
        arguments = {
            "model": self.model,
            "initial_state": self.initial_state,
            "normalization": self.normalization,
            "pressure_hpa": self.pressure,
            "latitude_deg": self.latitude,
            "longitude_deg": self.longitude,
            "steps": 3,
        }
        arguments.update(overrides)

        return autoregressive_forecast(**arguments)

    def test_output_shape(self):
        result = self.forecast()

        self.assertEqual(result.shape, (1, 3, 2, 2, 3, 4))

    def test_predictions_are_in_physical_units(self):
        result = self.forecast()

        increment = self.normalization.std.clamp_min(
            self.normalization.eps
        ).view(1, 2, 2, 1, 1)

        expected = torch.stack(
            [
                self.initial_state + increment,
                self.initial_state + 2.0 * increment,
                self.initial_state + 3.0 * increment,
            ],
            dim=1,
        )

        torch.testing.assert_close(result, expected)

    def test_each_prediction_is_used_as_next_input(self):
        result = self.forecast(steps=4)

        increment = self.normalization.std.clamp_min(
            self.normalization.eps
        ).view(1, 2, 2, 1, 1)

        for step in range(4):
            expected = self.initial_state + (step + 1) * increment
            torch.testing.assert_close(result[:, step], expected)

    def test_single_step_shape(self):
        result = self.forecast(steps=1)

        self.assertEqual(result.shape, (1, 1, 2, 2, 3, 4))

    def test_output_is_finite(self):
        result = self.forecast()

        self.assertTrue(torch.isfinite(result).all())

    def test_gradient_tracking_is_disabled(self):
        result = self.forecast()

        self.assertFalse(result.requires_grad)

    def test_model_training_mode_is_restored(self):
        self.model.train()

        self.forecast()

        self.assertTrue(self.model.training)

    def test_model_evaluation_mode_is_preserved(self):
        self.model.eval()

        self.forecast()

        self.assertFalse(self.model.training)

    def test_child_module_mode_is_restored(self):
        child = nn.Dropout()
        self.model.add_module("dropout", child)

        self.model.train()
        child.eval()

        self.forecast()

        self.assertTrue(self.model.training)
        self.assertFalse(child.training)

    def test_unfitted_normalization_is_rejected(self):
        normalization = AtmosphericNormalization(2, 2)

        with self.assertRaises(RuntimeError):
            self.forecast(normalization=normalization)

    def test_wrong_initial_state_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            self.forecast(
                initial_state=torch.randn(2, 2, 3, 4)
            )

    def test_wrong_channel_count_is_rejected(self):
        with self.assertRaises(ValueError):
            self.forecast(
                initial_state=torch.randn(1, 3, 2, 3, 4)
            )

    def test_non_finite_initial_state_is_rejected(self):
        invalid = self.initial_state.clone()
        invalid[0, 0, 0, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            self.forecast(initial_state=invalid)

    def test_invalid_steps_are_rejected(self):
        for steps in (0, -1, 1.5, True):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    self.forecast(steps=steps)

    def test_mismatched_model_channels_are_rejected(self):
        model = AddOneForecastModel()
        model.out_channels = 1

        with self.assertRaises(ValueError):
            self.forecast(model=model)

    def test_model_output_shape_is_validated(self):
        class InvalidModel(AddOneForecastModel):
            def forward(
                self,
                x,
                pressure_hpa,
                latitude_deg,
                longitude_deg,
            ):
                return x[:, :1]

        with self.assertRaises(ValueError):
            self.forecast(model=InvalidModel())

    def test_model_output_non_finite_values_are_rejected(self):
        class InvalidModel(AddOneForecastModel):
            def forward(
                self,
                x,
                pressure_hpa,
                latitude_deg,
                longitude_deg,
            ):
                return torch.full_like(x, float("nan"))

        with self.assertRaises(ValueError):
            self.forecast(model=InvalidModel())

    def test_model_mode_is_restored_after_exception(self):
        class FailingModel(AddOneForecastModel):
            def forward(
                self,
                x,
                pressure_hpa,
                latitude_deg,
                longitude_deg,
            ):
                raise RuntimeError("synthetic model failure")

        model = FailingModel()
        model.train()

        with self.assertRaises(RuntimeError):
            self.forecast(model=model)

        self.assertTrue(model.training)

    def test_mps_rollout(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")

        model = AddOneForecastModel().to("mps")
        normalization = self.normalization.to("mps")
        initial = self.initial_state.to("mps")

        result = autoregressive_forecast(
            model=model,
            initial_state=initial,
            normalization=normalization,
            pressure_hpa=self.pressure.to("mps"),
            latitude_deg=self.latitude.to("mps"),
            longitude_deg=self.longitude.to("mps"),
            steps=2,
        )

        torch.mps.synchronize()

        self.assertEqual(result.device.type, "mps")
        self.assertEqual(result.shape, (1, 2, 2, 2, 3, 4))
        self.assertTrue(torch.isfinite(result).all().item())


if __name__ == "__main__":
    unittest.main()
