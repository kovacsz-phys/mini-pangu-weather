import unittest

import torch

from mini_pangu import PatchExpansionDecoder3D


class TestPatchExpansionDecoder3D(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.model = PatchExpansionDecoder3D(
            embedding_dim=16,
            output_channels=4,
            patch_size=(1, 2, 2),
        )

        self.tokens = torch.randn(2, 3, 3, 4, 16)

    def test_output_shape(self):
        output = self.model(self.tokens, (3, 5, 7))

        self.assertEqual(output.shape, (2, 4, 3, 5, 7))

    def test_output_is_finite(self):
        output = self.model(self.tokens, (3, 5, 7))

        self.assertTrue(torch.isfinite(output).all())

    def test_output_is_linear(self):
        output = self.model(self.tokens, (3, 5, 7))

        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.any(output < 0))
        self.assertTrue(torch.any(output > 0))

    def test_exact_multiple_output_dimensions(self):
        output = self.model(self.tokens, (3, 6, 8))

        self.assertEqual(output.shape, (2, 4, 3, 6, 8))

    def test_crops_latitude_padding(self):
        output = self.model(self.tokens, (3, 5, 8))

        self.assertEqual(output.shape[-2:], (5, 8))

    def test_crops_longitude_padding(self):
        output = self.model(self.tokens, (3, 6, 7))

        self.assertEqual(output.shape[-2:], (6, 7))

    def test_backward_propagation(self):
        tokens = self.tokens.clone().requires_grad_(True)

        output = self.model(tokens, (3, 5, 7))
        output.square().mean().backward()

        self.assertIsNotNone(tokens.grad)
        self.assertTrue(torch.isfinite(tokens.grad).all())

        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_wrong_input_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(torch.randn(2, 3, 4, 16), (3, 5, 7))

    def test_wrong_embedding_dimension_is_rejected(self):
        tokens = torch.randn(2, 3, 3, 4, 32)

        with self.assertRaises(ValueError):
            self.model(tokens, (3, 5, 7))

    def test_integer_input_is_rejected(self):
        tokens = torch.ones(2, 3, 3, 4, 16, dtype=torch.int32)

        with self.assertRaises(TypeError):
            self.model(tokens, (3, 5, 7))

    def test_zero_sized_input_is_rejected(self):
        tokens = torch.randn(2, 0, 3, 4, 16)

        with self.assertRaises(ValueError):
            self.model(tokens, (3, 5, 7))

    def test_wrong_number_of_output_dimensions_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(self.tokens, (3, 5))

    def test_non_positive_output_dimension_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model(self.tokens, (3, 0, 7))

    def test_incompatible_output_shape_is_rejected(self):
        # Expanded latitude size is 6. With patch size 2,
        # the original size must be either 5 or 6.
        with self.assertRaises(ValueError):
            self.model(self.tokens, (3, 4, 7))

    def test_wrong_patch_size_is_rejected(self):
        with self.assertRaises(ValueError):
            PatchExpansionDecoder3D(patch_size=(1, 0, 2))

    def test_mps_forward_and_backward(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")

        model = self.model.to("mps")
        tokens = self.tokens.to("mps").requires_grad_(True)

        output = model(tokens, (3, 5, 7))
        output.square().mean().backward()

        torch.mps.synchronize()

        self.assertEqual(output.device.type, "mps")
        self.assertEqual(output.shape, (2, 4, 3, 5, 7))
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(torch.isfinite(tokens.grad).all().item())


if __name__ == "__main__":
    unittest.main()
