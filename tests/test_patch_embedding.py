import unittest

import torch

from mini_pangu import PatchEmbedding3D


class TestPatchEmbedding3D(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

    def test_expected_atmospheric_output_shape(self):
        model = PatchEmbedding3D(
            in_channels=4,
            embedding_dim=48,
            patch_size=(1, 4, 4),
        )

        x = torch.randn(2, 4, 3, 91, 180)
        y = model(x)

        self.assertEqual(tuple(y.shape), (2, 48, 3, 23, 45))
        self.assertTrue(torch.isfinite(y).all().item())

    def test_non_divisible_longitude_is_padded(self):
        model = PatchEmbedding3D(
            in_channels=4,
            embedding_dim=16,
            patch_size=(1, 4, 4),
        )

        x = torch.randn(1, 4, 3, 8, 179)
        y = model(x)

        self.assertEqual(tuple(y.shape), (1, 16, 3, 2, 45))

    def test_vertical_and_latitude_padding(self):
        model = PatchEmbedding3D(
            in_channels=4,
            embedding_dim=16,
            patch_size=(2, 4, 4),
        )

        x = torch.randn(1, 4, 3, 9, 16)
        y = model(x)

        self.assertEqual(tuple(y.shape), (1, 16, 2, 3, 4))

    def test_backward_propagation(self):
        model = PatchEmbedding3D()
        x = torch.randn(1, 4, 3, 16, 16, requires_grad=True)

        y = model(x)
        loss = y.square().mean()
        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_wrong_input_rank_is_rejected(self):
        model = PatchEmbedding3D()

        with self.assertRaises(ValueError):
            model(torch.randn(1, 4, 16, 16))

    def test_wrong_channel_count_is_rejected(self):
        model = PatchEmbedding3D(in_channels=4)

        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 3, 16, 16))

    def test_integer_input_is_rejected(self):
        model = PatchEmbedding3D()

        with self.assertRaises(TypeError):
            model(torch.ones(1, 4, 3, 16, 16, dtype=torch.int32))

    def test_integer_parameters_reject_booleans_and_floats(self):
        invalid_configurations = (
            {"in_channels": True},
            {"in_channels": 4.0},
            {"embedding_dim": True},
            {"embedding_dim": 48.0},
            {"patch_size": (True, 4, 4)},
            {"patch_size": (1, 2.5, 4)},
            {"patch_size": None},
            {"patch_size": "144"},
            {"patch_size": (1, 4)},
        )
        for configuration in invalid_configurations:
            with self.subTest(configuration=configuration):
                with self.assertRaises((TypeError, ValueError)):
                    PatchEmbedding3D(**configuration)

    def test_patch_size_is_stored_as_validated_integer_tuple(self):
        model = PatchEmbedding3D(patch_size=[1, 4, 4])
        self.assertEqual(model.patch_size, (1, 4, 4))

    def test_invalid_patch_size_is_rejected(self):
        with self.assertRaises(ValueError):
            PatchEmbedding3D(patch_size=(1, 0, 4))

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "Apple MPS is unavailable",
    )
    def test_mps_forward_and_backward(self):
        device = torch.device("mps")
        model = PatchEmbedding3D().to(device)

        x = torch.randn(
            1, 4, 3, 91, 180,
            device=device,
            requires_grad=True,
        )

        y = model(x)
        y.square().mean().backward()
        torch.mps.synchronize()

        self.assertEqual(tuple(y.shape), (1, 48, 3, 23, 45))
        self.assertEqual(y.device.type, "mps")
        self.assertTrue(torch.isfinite(y).all().item())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())


if __name__ == "__main__":
    unittest.main()
