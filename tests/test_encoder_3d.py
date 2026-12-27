import math
import unittest

import torch

from mini_pangu import MiniPanguEncoder3D


class TestMiniPanguEncoder3D(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = MiniPanguEncoder3D(
            in_channels=4,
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

    def test_output_shape(self):
        output = self.model(
            self.x, self.pressure, self.latitude, self.longitude
        )
        self.assertEqual(output.shape, (2, 3, 3, 4, 16))

    def test_patch_size_matches_patch_embedding(self):
        self.assertIs(
            self.model.patch_size,
            self.model.patch_embedding.patch_size,
        )

    def test_output_is_finite(self):
        output = self.model(
            self.x, self.pressure, self.latitude, self.longitude
        )
        self.assertTrue(torch.isfinite(output).all())

    def test_output_is_normalized(self):
        output = self.model(
            self.x, self.pressure, self.latitude, self.longitude
        )
        self.assertTrue(torch.allclose(
            output.mean(dim=-1),
            torch.zeros_like(output.mean(dim=-1)),
            atol=1e-5,
        ))

    def test_patch_latitude_centres_include_replicated_padding(self):
        centres = self.model._patch_centres(
            self.latitude, 2, "replicate"
        )
        expected = torch.tensor([-67.5, 22.5, 90.0])
        self.assertTrue(torch.allclose(centres, expected))

    def test_patch_longitude_centres(self):
        centres = self.model._patch_centres(
            self.longitude, 2, "circular"
        )
        expected = torch.tensor([22.5, 112.5, 202.5, 292.5])
        self.assertTrue(torch.allclose(centres, expected, atol=1e-5))

    def test_patch_longitude_centres_across_seam(self):
        longitude = torch.tensor([270.0, 315.0, 0.0, 45.0])
        centres = self.model._patch_centres(
            longitude, 4, "circular"
        )
        self.assertTrue(
            torch.allclose(centres, torch.tensor([337.5]), atol=1e-5)
        )

    def test_patch_pressure_uses_geometric_mean(self):
        pressure = torch.tensor([400.0, 1000.0])
        centres = self.model._patch_centres(pressure, 2, "log")
        self.assertTrue(torch.allclose(
            centres,
            torch.tensor([math.sqrt(400000.0)]),
            atol=1e-4,
        ))

    def test_backward_propagation(self):
        x = self.x.clone().requires_grad_(True)
        output = self.model(
            x, self.pressure, self.latitude, self.longitude
        )
        output.square().mean().backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        gradients = [
            parameter.grad
            for parameter in self.model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_wrong_input_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                torch.randn(4, 3, 5, 8),
                self.pressure, self.latitude, self.longitude,
            )

    def test_wrong_channel_count_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                torch.randn(2, 3, 3, 5, 8),
                self.pressure, self.latitude, self.longitude,
            )

    def test_wrong_pressure_length_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                self.x, self.pressure[:2], self.latitude, self.longitude
            )

    def test_wrong_latitude_length_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                self.x, self.pressure, self.latitude[:4], self.longitude
            )

    def test_wrong_longitude_length_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(
                self.x, self.pressure, self.latitude, self.longitude[:7]
            )

    def test_non_positive_pressure_is_rejected(self):
        pressure = torch.tensor([500.0, 0.0, 850.0])
        with self.assertRaises(ValueError):
            self.model(
                self.x, pressure, self.latitude, self.longitude
            )

    def test_invalid_latitude_is_rejected(self):
        latitude = torch.tensor([-100.0, -45.0, 0.0, 45.0, 90.0])
        with self.assertRaises(ValueError):
            self.model(
                self.x, self.pressure, latitude, self.longitude
            )

    def test_non_finite_input_is_rejected(self):
        x = self.x.clone()
        x[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.model(
                x, self.pressure, self.latitude, self.longitude
            )

    def test_mps_forward_and_backward(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")

        model = self.model.to("mps")
        x = self.x.to("mps").requires_grad_(True)
        pressure = self.pressure.to("mps")
        latitude = self.latitude.to("mps")
        longitude = self.longitude.to("mps")

        output = model(x, pressure, latitude, longitude)
        output.square().mean().backward()
        torch.mps.synchronize()

        self.assertEqual(output.device.type, "mps")
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(torch.isfinite(x.grad).all().item())


if __name__ == "__main__":
    unittest.main()
