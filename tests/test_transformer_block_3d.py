"""Tests for the Earth-specific 3D Transformer block."""

import unittest

import torch

from mini_pangu.transformer_block_3d import TransformerBlock3D


class TestTransformerBlock3D(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.batch = 2
        self.depth = 3
        self.height = 5
        self.width = 7
        self.channels = 48

        self.x = torch.randn(
            self.batch,
            self.depth,
            self.height,
            self.width,
            self.channels,
        )

        self.pressure = torch.tensor([500.0, 700.0, 850.0])
        self.latitude = torch.linspace(-60.0, 60.0, self.height)
        self.longitude = torch.linspace(
            0.0, 360.0 * (self.width - 1) / self.width,
            self.width,
        )

    def make_block(self, **kwargs):
        return TransformerBlock3D(
            embedding_dim=self.channels,
            num_heads=4,
            window_size=(2, 4, 4),
            **kwargs,
        )

    def test_regular_window_output_shape(self):
        block = self.make_block()

        output = block(
            self.x,
            self.pressure,
            self.latitude,
            self.longitude,
        )

        self.assertEqual(output.shape, self.x.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_shifted_window_output_shape(self):
        block = self.make_block(shift_size=(1, 2, 2))

        output = block(
            self.x,
            self.pressure,
            self.latitude,
            self.longitude,
        )

        self.assertEqual(output.shape, self.x.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_multiple_batches(self):
        block = self.make_block()
        x = torch.randn(3, 3, 5, 7, self.channels)

        output = block(
            x,
            self.pressure,
            self.latitude,
            self.longitude,
        )

        self.assertEqual(output.shape, x.shape)

    def test_backward_propagation(self):
        block = self.make_block()
        x = self.x.clone().requires_grad_(True)

        output = block(
            x,
            self.pressure,
            self.latitude,
            self.longitude,
        )

        output.square().mean().backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        for parameter in block.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_position_bias_gradients(self):
        block = self.make_block()

        output = block(
            self.x,
            self.pressure,
            self.latitude,
            self.longitude,
        )

        output.square().mean().backward()

        gradients = [
            parameter.grad
            for parameter in block.position_bias.parameters()
        ]

        self.assertTrue(any(gradient is not None for gradient in gradients))

        for gradient in gradients:
            if gradient is not None:
                self.assertTrue(torch.isfinite(gradient).all())

    def test_missing_coordinates_are_rejected(self):
        block = self.make_block()

        with self.assertRaises(ValueError):
            block(self.x)

    def test_wrong_coordinate_length_is_rejected(self):
        block = self.make_block()

        with self.assertRaises(ValueError):
            block(
                self.x,
                self.pressure,
                self.latitude[:-1],
                self.longitude,
            )

    def test_wrong_embedding_dimension_is_rejected(self):
        block = self.make_block()

        x = torch.randn(1, 3, 5, 7, 32)

        with self.assertRaises(ValueError):
            block(
                x,
                self.pressure,
                self.latitude,
                self.longitude,
            )

    def test_positional_bias_can_be_disabled(self):
        block = self.make_block(use_relative_position_bias=False)

        output = block(self.x)

        self.assertEqual(output.shape, self.x.shape)
        self.assertIsNone(block.position_bias)

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "Apple Metal Performance Shaders is unavailable",
    )
    def test_mps_forward_and_backward(self):
        device = torch.device("mps")

        block = self.make_block().to(device)

        x = self.x.to(device).requires_grad_(True)

        output = block(
            x,
            self.pressure.to(device),
            self.latitude.to(device),
            self.longitude.to(device),
        )

        loss = output.square().mean()
        loss.backward()

        torch.mps.synchronize()

        self.assertEqual(output.device.type, "mps")
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(torch.isfinite(x.grad).all().item())



    def test_integer_parameters_reject_booleans_and_floats(self):
        invalid_configurations = (
            {"embedding_dim": True},
            {"embedding_dim": 48.0},
            {"num_heads": True},
            {"num_heads": 4.0},
            {"window_size": (True, 4, 4)},
            {"window_size": (2, 4.0, 4)},
            {"shift_size": (True, 0, 0)},
            {"shift_size": (0, 1.0, 0)},
            {"window_size": None},
            {"window_size": "244"},
            {"window_size": (2, 4)},
            {"shift_size": None},
            {"shift_size": "000"},
            {"shift_size": (0, 0)},
        )

        for configuration in invalid_configurations:
            with self.subTest(configuration=configuration):
                with self.assertRaises((TypeError, ValueError)):
                    TransformerBlock3D(**configuration)

if __name__ == "__main__":
    unittest.main()
