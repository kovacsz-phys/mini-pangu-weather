import unittest

import torch

from mini_pangu import (
    shifted_window_partition_3d,
    shifted_window_reverse_3d,
)


class TestShiftedWindow3D(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

    def test_partition_output_shapes(self):
        x = torch.randn(1, 4, 8, 8, 48)

        windows, valid, mask, info = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
            shift_size=(1, 2, 2),
        )

        self.assertEqual(tuple(windows.shape), (8, 32, 48))
        self.assertEqual(tuple(valid.shape), (8, 32))
        self.assertEqual(tuple(mask.shape), (8, 32, 32))
        self.assertEqual(info.shift_size, (1, 2, 2))

    def test_default_shift_is_half_window(self):
        x = torch.randn(1, 4, 8, 8, 8)

        _, _, _, info = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
        )

        self.assertEqual(info.shift_size, (1, 2, 2))

    def test_roundtrip_without_shift(self):
        x = torch.randn(1, 3, 23, 45, 8)

        windows, _, _, info = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
            shift_size=(0, 0, 0),
        )

        restored = shifted_window_reverse_3d(windows, info)

        self.assertEqual(tuple(restored.shape), tuple(x.shape))
        self.assertTrue(torch.allclose(restored, x, atol=1e-6))

    def test_roundtrip_with_shift_and_padding(self):
        x = torch.randn(1, 3, 23, 45, 8)

        windows, _, _, info = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
            shift_size=(1, 2, 2),
        )

        restored = shifted_window_reverse_3d(windows, info)

        self.assertEqual(tuple(restored.shape), tuple(x.shape))
        self.assertTrue(torch.allclose(restored, x, atol=1e-6))

    def test_roundtrip_with_different_shift(self):
        x = torch.randn(2, 5, 7, 9, 4)

        windows, _, _, info = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
            shift_size=(1, 1, 1),
        )

        restored = shifted_window_reverse_3d(windows, info)

        self.assertTrue(torch.allclose(restored, x, atol=1e-6))

    def test_vertical_boundary_is_masked(self):
        # The shifted depth order is [1, 2, 3, 0].
        # The second window contains the artificial 3 -> 0 boundary.
        x = torch.randn(1, 4, 1, 1, 2)

        _, _, mask, _ = shifted_window_partition_3d(
            x,
            window_size=(2, 1, 1),
            shift_size=(1, 0, 0),
        )

        blocked = torch.finfo(mask.dtype).min

        self.assertEqual(mask[1, 0, 1].item(), blocked)
        self.assertEqual(mask[1, 1, 0].item(), blocked)

    def test_latitude_boundary_is_masked(self):
        x = torch.randn(1, 1, 4, 1, 2)

        _, _, mask, _ = shifted_window_partition_3d(
            x,
            window_size=(1, 2, 1),
            shift_size=(0, 1, 0),
        )

        blocked = torch.finfo(mask.dtype).min

        self.assertEqual(mask[1, 0, 1].item(), blocked)
        self.assertEqual(mask[1, 1, 0].item(), blocked)

    def test_longitude_seam_remains_connected(self):
        # After a shift of two, the second window contains:
        # [6, 7, 0, 1].
        # Longitude 7 and longitude 0 must remain connected.
        x = torch.randn(1, 1, 1, 8, 2)

        _, _, mask, _ = shifted_window_partition_3d(
            x,
            window_size=(1, 1, 4),
            shift_size=(0, 0, 2),
        )

        self.assertEqual(mask[1, 1, 2].item(), 0.0)
        self.assertEqual(mask[1, 2, 1].item(), 0.0)

    def test_invalid_padding_is_masked_as_keys(self):
        x = torch.randn(1, 3, 5, 5, 4)

        _, valid, mask, _ = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
            shift_size=(1, 2, 2),
        )

        blocked = torch.finfo(mask.dtype).min

        self.assertTrue((~valid).any().item())

        invalid_keys = ~valid[:, None, :].expand_as(mask)

        self.assertTrue(
            (mask[invalid_keys] == blocked).all().item()
        )

    def test_mask_is_finite(self):
        x = torch.randn(1, 3, 7, 9, 4)

        _, _, mask, _ = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
            shift_size=(1, 2, 2),
        )

        self.assertTrue(torch.isfinite(mask).all().item())

    def test_invalid_shift_size(self):
        x = torch.randn(1, 4, 8, 8, 4)

        with self.assertRaises(ValueError):
            shifted_window_partition_3d(
                x,
                window_size=(2, 4, 4),
                shift_size=(2, 0, 0),
            )

        with self.assertRaises(ValueError):
            shifted_window_partition_3d(
                x,
                window_size=(2, 4, 4),
                shift_size=(-1, 0, 0),
            )

        with self.assertRaises(ValueError):
            shifted_window_partition_3d(
                x,
                window_size=(2, 4, 4),
                shift_size=(0, 0),
            )

    def test_invalid_input_rank(self):
        with self.assertRaises(ValueError):
            shifted_window_partition_3d(torch.randn(1, 3, 8, 8))

    def test_integer_input_is_rejected(self):
        with self.assertRaises(TypeError):
            shifted_window_partition_3d(
                torch.ones(1, 3, 8, 8, 4, dtype=torch.int32)
            )

    def test_non_finite_input_is_rejected(self):
        x = torch.randn(1, 3, 8, 8, 4)
        x[0, 0, 0, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            shifted_window_partition_3d(x)

    def test_wrong_window_count_is_rejected(self):
        x = torch.randn(1, 4, 8, 8, 4)

        windows, _, _, info = shifted_window_partition_3d(x)

        with self.assertRaises(ValueError):
            shifted_window_reverse_3d(windows[:-1], info)

    def test_backward_propagation(self):
        x = torch.randn(
            1, 3, 7, 9, 8,
            requires_grad=True,
        )

        windows, _, _, _ = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
            shift_size=(1, 2, 2),
        )

        loss = windows.square().mean()
        loss.backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "Apple MPS is unavailable",
    )
    def test_mps_forward_backward_and_roundtrip(self):
        device = torch.device("mps")

        x = torch.randn(
            1, 3, 23, 45, 8,
            device=device,
            requires_grad=True,
        )

        windows, valid, mask, info = shifted_window_partition_3d(
            x,
            window_size=(2, 4, 4),
            shift_size=(1, 2, 2),
        )

        restored = shifted_window_reverse_3d(windows, info)

        loss = windows.square().mean() + restored.square().mean()
        loss.backward()

        torch.mps.synchronize()

        self.assertEqual(windows.device.type, "mps")
        self.assertEqual(valid.device.type, "mps")
        self.assertEqual(mask.device.type, "mps")
        self.assertEqual(restored.device.type, "mps")

        self.assertTrue(
            torch.allclose(restored, x.detach(), atol=1e-5)
        )

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())


if __name__ == "__main__":
    unittest.main()
