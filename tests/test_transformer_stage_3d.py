import unittest

import torch

from mini_pangu.transformer_stage_3d import TransformerStage3D


class TestTransformerStage3D(unittest.TestCase):

    def setUp(self):
        self.embedding_dim = 48

        self.x = torch.randn(
            1, 3, 5, 7, self.embedding_dim
        )

        self.pressure = torch.tensor(
            [500.0, 700.0, 850.0]
        )

        self.latitude = torch.linspace(-60.0, 60.0, 5)

        self.longitude = torch.linspace(
            0.0, 360.0 * 6.0 / 7.0, 7
        )

    def make_stage(self, **kwargs):
        defaults = {
            "embedding_dim": 48,
            "num_heads": 4,
            "depth": 4,
            "window_size": (2, 4, 4),
        }
        defaults.update(kwargs)
        return TransformerStage3D(**defaults)

    def test_default_stage_configuration(self):
        stage = self.make_stage()

        self.assertEqual(len(stage.blocks), 4)

        expected_shifts = [
            (0, 0, 0),
            (1, 2, 2),
            (0, 0, 0),
            (1, 2, 2),
        ]

        actual_shifts = [
            block.shift_size for block in stage.blocks
        ]

        self.assertEqual(actual_shifts, expected_shifts)

    def test_output_shape_is_preserved(self):
        stage = self.make_stage()

        output = stage(
            self.x,
            self.pressure,
            self.latitude,
            self.longitude,
        )

        self.assertEqual(output.shape, self.x.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_configurable_depth(self):
        stage = self.make_stage(depth=3)

        self.assertEqual(len(stage.blocks), 3)

        output = stage(
            self.x,
            self.pressure,
            self.latitude,
            self.longitude,
        )

        self.assertEqual(output.shape, self.x.shape)

    def test_custom_shift_size(self):
        stage = self.make_stage(
            depth=2,
            shift_size=(1, 1, 1),
        )

        self.assertEqual(
            stage.blocks[0].shift_size,
            (0, 0, 0),
        )

        self.assertEqual(
            stage.blocks[1].shift_size,
            (1, 1, 1),
        )

    def test_alternating_shift_can_be_disabled(self):
        stage = self.make_stage(
            depth=4,
            alternate_shift=False,
        )

        for block in stage.blocks:
            self.assertEqual(
                block.shift_size,
                (0, 0, 0),
            )

    def test_backward_propagation(self):
        stage = self.make_stage(depth=2)

        x = self.x.clone().requires_grad_(True)

        output = stage(
            x,
            self.pressure,
            self.latitude,
            self.longitude,
        )

        loss = output.square().mean()
        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        for parameter in stage.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_parameters_are_independent_between_blocks(self):
        stage = self.make_stage(depth=2)

        first = stage.blocks[0].attention.qkv.weight
        second = stage.blocks[1].attention.qkv.weight

        self.assertIsNot(first, second)
        self.assertFalse(torch.equal(first, second))

    def test_missing_coordinates_are_rejected(self):
        stage = self.make_stage(depth=1)

        with self.assertRaises(ValueError):
            stage(self.x)

    def test_wrong_coordinate_length_is_rejected(self):
        stage = self.make_stage(depth=1)

        with self.assertRaises(ValueError):
            stage(
                self.x,
                self.pressure[:2],
                self.latitude,
                self.longitude,
            )

    def test_wrong_embedding_dimension_is_rejected(self):
        stage = self.make_stage(depth=1)

        invalid_x = torch.randn(1, 3, 5, 7, 32)

        with self.assertRaises(ValueError):
            stage(
                invalid_x,
                self.pressure,
                self.latitude,
                self.longitude,
            )

    def test_invalid_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_stage(depth=0)

    def test_invalid_shift_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_stage(
                depth=2,
                shift_size=(2, 4, 4),
            )

    def test_positional_bias_can_be_disabled(self):
        stage = self.make_stage(
            depth=2,
            use_relative_position_bias=False,
        )

        output = stage(self.x)

        self.assertEqual(output.shape, self.x.shape)
        self.assertTrue(torch.isfinite(output).all())

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "Apple Metal Performance Shaders is unavailable",
    )
    def test_mps_forward_and_backward(self):
        device = torch.device("mps")

        stage = self.make_stage(depth=2).to(device)

        x = self.x.to(device).requires_grad_(True)

        output = stage(
            x,
            self.pressure.to(device),
            self.latitude.to(device),
            self.longitude.to(device),
        )

        self.assertEqual(output.device.type, "mps")
        self.assertEqual(output.shape, x.shape)
        self.assertTrue(torch.isfinite(output).all())

        output.square().mean().backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())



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
            {"shift_size": "000"},
            {"shift_size": (0, 0)},
        )

        for configuration in invalid_configurations:
            with self.subTest(configuration=configuration):
                with self.assertRaises((TypeError, ValueError)):
                    self.make_stage(**configuration)

if __name__ == "__main__":
    unittest.main()
