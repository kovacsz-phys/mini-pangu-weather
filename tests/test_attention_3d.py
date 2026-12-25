import unittest

import torch

from mini_pangu import WindowAttention3D


class TestWindowAttention3D(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = WindowAttention3D(
            embedding_dim=48,
            num_heads=4,
        )

        self.x = torch.randn(3, 32, 48)

    def test_output_shape(self):
        y = self.model(self.x)

        self.assertEqual(tuple(y.shape), (3, 32, 48))

    def test_output_is_finite(self):
        y = self.model(self.x)

        self.assertTrue(torch.isfinite(y).all().item())

    def test_relative_position_bias(self):
        bias = torch.randn(4, 32, 32) * 0.01

        y = self.model(
            self.x,
            relative_position_bias=bias,
        )

        self.assertEqual(tuple(y.shape), (3, 32, 48))
        self.assertTrue(torch.isfinite(y).all().item())

    def test_window_specific_position_bias(self):
        bias = torch.randn(3, 4, 32, 32) * 0.01

        y = self.model(
            self.x,
            relative_position_bias=bias,
        )

        self.assertEqual(tuple(y.shape), (3, 32, 48))

    def test_attention_mask(self):
        mask = torch.zeros(32, 32)
        mask[:, 16:] = float("-inf")

        # A finite mask is required by this implementation.
        # Use a large negative finite value instead.
        mask = torch.zeros(32, 32)
        mask[:, 16:] = -1e4

        y = self.model(
            self.x,
            attention_mask=mask,
        )

        self.assertEqual(tuple(y.shape), (3, 32, 48))
        self.assertTrue(torch.isfinite(y).all().item())

    def test_window_specific_attention_mask(self):
        mask = torch.zeros(3, 32, 32)
        mask[0, :, 16:] = -1e4

        y = self.model(
            self.x,
            attention_mask=mask,
        )

        self.assertEqual(tuple(y.shape), (3, 32, 48))

    def test_bias_and_mask_together(self):
        bias = torch.randn(4, 32, 32) * 0.01
        mask = torch.zeros(32, 32)
        mask[:, 16:] = -1e4

        y = self.model(
            self.x,
            relative_position_bias=bias,
            attention_mask=mask,
        )

        self.assertTrue(torch.isfinite(y).all().item())

    def test_backward_propagation(self):
        x = self.x.clone().requires_grad_(True)

        y = self.model(x)
        y.square().mean().backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(
                torch.isfinite(parameter.grad).all().item()
            )

    def test_wrong_input_rank(self):
        with self.assertRaises(ValueError):
            self.model(torch.randn(32, 48))

    def test_wrong_embedding_dimension(self):
        with self.assertRaises(ValueError):
            self.model(torch.randn(3, 32, 64))

    def test_invalid_head_configuration(self):
        with self.assertRaises(ValueError):
            WindowAttention3D(
                embedding_dim=48,
                num_heads=5,
            )

    def test_invalid_bias_shape(self):
        with self.assertRaises(ValueError):
            self.model(
                self.x,
                relative_position_bias=torch.randn(4, 16, 16),
            )

    def test_invalid_mask_shape(self):
        with self.assertRaises(ValueError):
            self.model(
                self.x,
                attention_mask=torch.zeros(16, 16),
            )

    def test_non_finite_input_is_rejected(self):
        x = self.x.clone()
        x[0, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            self.model(x)

    def test_mps_forward_and_backward(self):
        if not torch.backends.mps.is_available():
            self.skipTest("Apple MPS is unavailable")

        device = torch.device("mps")

        model = WindowAttention3D().to(device)

        x = torch.randn(
            3, 32, 48,
            device=device,
            requires_grad=True,
        )

        bias = torch.randn(
            4, 32, 32,
            device=device,
        ) * 0.01

        y = model(
            x,
            relative_position_bias=bias,
        )

        y.square().mean().backward()

        torch.mps.synchronize()

        self.assertEqual(y.device.type, "mps")
        self.assertEqual(tuple(y.shape), (3, 32, 48))
        self.assertTrue(torch.isfinite(y).all().item())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())


if __name__ == "__main__":
    unittest.main()
