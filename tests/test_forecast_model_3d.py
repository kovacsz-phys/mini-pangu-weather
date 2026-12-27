import unittest

import torch

from mini_pangu import MiniPanguForecastModel3D


class TestMiniPanguForecastModel3D(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = MiniPanguForecastModel3D(
            in_channels=4,
            out_channels=4,
            embedding_dim=16,
            patch_size=(1, 2, 2),
            num_heads=4,
            depth=2,
            window_size=(2, 2, 2),
        )

        self.x = torch.randn(2, 4, 3, 5, 8)
        self.pressure = torch.tensor([500.0, 700.0, 850.0])
        self.latitude = torch.linspace(-90.0, 90.0, 5)
        self.longitude = torch.arange(8, dtype=torch.float32) * 45.0

    def predict(self, model=None, x=None):
        if model is None:
            model = self.model
        if x is None:
            x = self.x

        return model(
            x,
            self.pressure.to(x.device),
            self.latitude.to(x.device),
            self.longitude.to(x.device),
        )

    def test_encoder_and_decoder_share_validated_patch_size(self):
        self.assertIs(self.model.patch_size, self.model.encoder.patch_size)
        self.assertIs(self.model.patch_size, self.model.decoder.patch_size)

    def test_output_shape_matches_input_grid(self):
        output = self.predict()

        self.assertEqual(output.shape, (2, 4, 3, 5, 8))

    def test_output_is_finite(self):
        output = self.predict()

        self.assertTrue(torch.isfinite(output).all())

    def test_forecast_horizon_defaults_to_six_hours(self):
        self.assertEqual(self.model.forecast_horizon_hours, 6)

    def test_custom_forecast_horizon(self):
        model = MiniPanguForecastModel3D(
            embedding_dim=16,
            num_heads=4,
            depth=2,
            window_size=(2, 2, 2),
            forecast_horizon_hours=24,
        )

        self.assertEqual(model.forecast_horizon_hours, 24)

    def test_input_and_output_channels_are_configurable(self):
        model = MiniPanguForecastModel3D(
            in_channels=4,
            out_channels=2,
            embedding_dim=16,
            num_heads=4,
            depth=2,
            window_size=(2, 2, 2),
        )

        output = self.predict(model=model)

        self.assertEqual(output.shape, (2, 2, 3, 5, 8))

    def test_encoder_and_decoder_are_registered_modules(self):
        self.assertIsInstance(self.model.encoder, torch.nn.Module)
        self.assertIsInstance(self.model.decoder, torch.nn.Module)

        names = dict(self.model.named_modules())

        self.assertIn("encoder", names)
        self.assertIn("decoder", names)

    def test_all_parameters_are_registered(self):
        parameter_count = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        expected_count = (
            sum(
                parameter.numel()
                for parameter in self.model.encoder.parameters()
            )
            + sum(
                parameter.numel()
                for parameter in self.model.decoder.parameters()
            )
        )

        self.assertEqual(parameter_count, expected_count)
        self.assertGreater(parameter_count, 0)

    def test_backward_propagation(self):
        x = self.x.clone().requires_grad_(True)

        output = self.predict(x=x)
        loss = output.square().mean()
        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        gradients = [
            parameter.grad
            for parameter in self.model.parameters()
            if parameter.grad is not None
        ]

        self.assertTrue(gradients)
        self.assertTrue(
            all(torch.isfinite(gradient).all() for gradient in gradients)
        )

    def test_wrong_input_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            self.predict(x=torch.randn(4, 3, 5, 8))

    def test_wrong_input_channel_count_is_rejected(self):
        with self.assertRaises(ValueError):
            self.predict(x=torch.randn(2, 3, 3, 5, 8))

    def test_wrong_pressure_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                self.x,
                self.pressure[:2],
                self.latitude,
                self.longitude,
            )

    def test_invalid_forecast_horizon_is_rejected(self):
        for horizon in (0, -6, 1.5, True):
            with self.subTest(horizon=horizon):
                with self.assertRaises(ValueError):
                    MiniPanguForecastModel3D(
                        forecast_horizon_hours=horizon
                    )

    def test_mps_forward_and_backward(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")

        model = self.model.to("mps")
        x = self.x.to("mps").requires_grad_(True)

        output = self.predict(model=model, x=x)
        output.square().mean().backward()

        torch.mps.synchronize()

        self.assertEqual(output.device.type, "mps")
        self.assertEqual(output.shape, (2, 4, 3, 5, 8))
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(torch.isfinite(x.grad).all().item())


if __name__ == "__main__":
    unittest.main()
