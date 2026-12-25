import unittest

import torch

from mini_pangu import EarthSpecificRelativePositionBias


class TestEarthSpecificRelativePositionBias(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = EarthSpecificRelativePositionBias(
            num_heads=4,
            hidden_dim=32,
        )

        # Use non-zero output weights for geometry tests.
        # The separate initialisation test still checks zero bias.
        torch.nn.init.normal_(
            self.model.bias_mlp[-1].weight,
            std=0.01,
        )
        torch.nn.init.normal_(
            self.model.bias_mlp[-1].bias,
            std=0.01,
        )

        self.pressure = torch.tensor([500.0, 700.0, 850.0])
        self.latitude = torch.tensor([-60.0, 0.0, 60.0])
        self.longitude = torch.tensor([0.0, 90.0, 180.0, 270.0])

    def test_output_shape(self):
        bias = self.model(
            self.pressure,
            self.latitude,
            self.longitude,
        )

        # 3 pressure levels x 3 latitudes x 4 longitudes = 36 tokens.
        self.assertEqual(tuple(bias.shape), (4, 36, 36))

    def test_output_is_finite(self):
        bias = self.model(
            self.pressure,
            self.latitude,
            self.longitude,
        )

        self.assertTrue(torch.isfinite(bias).all().item())

    def test_initial_bias_is_zero(self):
        model = EarthSpecificRelativePositionBias(
            num_heads=4,
            hidden_dim=32,
        )

        bias = model(
            self.pressure,
            self.latitude,
            self.longitude,
        )

        self.assertTrue(torch.equal(bias, torch.zeros_like(bias)))

    def test_longitude_is_periodic(self):
        # 359 degrees and -1 degree represent the same longitude.
        longitude_a = torch.tensor([359.0, 1.0])
        longitude_b = torch.tensor([-1.0, 1.0])

        latitude = torch.tensor([30.0])
        pressure = torch.tensor([700.0])

        bias_a = self.model(pressure, latitude, longitude_a)
        bias_b = self.model(pressure, latitude, longitude_b)

        self.assertTrue(torch.allclose(bias_a, bias_b, atol=1e-6))

    def test_global_longitude_shift_does_not_change_bias(self):
        longitude_a = torch.tensor([0.0, 90.0, 180.0, 270.0])
        longitude_b = torch.tensor([45.0, 135.0, 225.0, 315.0])

        bias_a = self.model(
            self.pressure,
            self.latitude,
            longitude_a,
        )

        bias_b = self.model(
            self.pressure,
            self.latitude,
            longitude_b,
        )

        self.assertTrue(torch.allclose(bias_a, bias_b, atol=1e-6))

    def test_backward_propagation(self):
        model = EarthSpecificRelativePositionBias(
            num_heads=4,
            hidden_dim=32,
        )

        # Start with a non-zero final layer to test meaningful gradients.
        torch.nn.init.normal_(model.bias_mlp[-1].weight, std=0.01)

        bias = model(
            self.pressure,
            self.latitude,
            self.longitude,
        )

        loss = bias.square().mean()
        loss.backward()

        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(
                torch.isfinite(parameter.grad).all().item()
            )

    def test_invalid_pressure_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                torch.tensor([700.0, 0.0]),
                self.latitude,
                self.longitude,
            )

    def test_invalid_latitude_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                self.pressure,
                torch.tensor([0.0, 95.0]),
                self.longitude,
            )

    def test_non_finite_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                self.pressure,
                torch.tensor([0.0, float("nan")]),
                self.longitude,
            )

    def test_two_dimensional_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                self.pressure,
                self.latitude.reshape(1, -1),
                self.longitude,
            )

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "Apple MPS is unavailable",
    )
    def test_mps_forward_and_backward(self):
        device = torch.device("mps")

        model = EarthSpecificRelativePositionBias().to(device)

        bias = model(
            self.pressure.to(device),
            self.latitude.to(device),
            self.longitude.to(device),
        )

        bias.square().mean().backward()
        torch.mps.synchronize()

        self.assertEqual(bias.device.type, "mps")
        self.assertEqual(tuple(bias.shape), (4, 36, 36))
        self.assertTrue(torch.isfinite(bias).all().item())


if __name__ == "__main__":
    unittest.main()
