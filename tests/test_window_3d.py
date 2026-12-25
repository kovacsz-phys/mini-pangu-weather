import unittest

import torch

from mini_pangu import (
    window_partition_3d,
    window_reverse_3d,
    window_validity_to_attention_mask,
)


class TestWindowPartition3D(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

    def test_partition_divisible_grid(self):
        x = torch.randn(2, 4, 8, 8, 48)

        windows, valid, info = window_partition_3d(
            x,
            (2, 4, 4),
        )

        self.assertEqual(tuple(windows.shape), (16, 32, 48))
        self.assertEqual(tuple(valid.shape), (16, 32))
        self.assertTrue(valid.all().item())

        self.assertEqual(info.original_shape, (4, 8, 8))
        self.assertEqual(info.padded_shape, (4, 8, 8))

    def test_partition_non_divisible_global_grid(self):
        x = torch.randn(1, 3, 23, 45, 48)

        windows, valid, info = window_partition_3d(
            x,
            (2, 4, 4),
        )

        self.assertEqual(tuple(windows.shape), (144, 32, 48))
        self.assertEqual(tuple(valid.shape), (144, 32))

        self.assertEqual(info.original_shape, (3, 23, 45))
        self.assertEqual(info.padded_shape, (4, 24, 48))

        # Longitude padding is periodic and remains valid.
        self.assertEqual(valid.sum().item(), 3 * 23 * 48)

    def test_roundtrip_divisible_grid(self):
        x = torch.randn(2, 4, 8, 8, 16)

        windows, _, info = window_partition_3d(
            x,
            (2, 4, 4),
        )

        restored = window_reverse_3d(windows, info)

        self.assertEqual(tuple(restored.shape), tuple(x.shape))
        self.assertTrue(torch.allclose(restored, x))

    def test_roundtrip_non_divisible_grid(self):
        x = torch.randn(1, 3, 23, 45, 16)

        windows, _, info = window_partition_3d(
            x,
            (2, 4, 4),
        )

        restored = window_reverse_3d(windows, info)

        self.assertEqual(tuple(restored.shape), tuple(x.shape))
        self.assertTrue(torch.allclose(restored, x, atol=1e-6))

    def test_periodic_longitude_seam(self):
        # Longitude values: 0, 1, 2, 3, 4.
        x = torch.arange(5, dtype=torch.float32).reshape(
            1, 1, 1, 5, 1
        )

        windows, valid, _ = window_partition_3d(
            x,
            (1, 1, 4),
        )

        self.assertEqual(tuple(windows.shape), (2, 4, 1))

        # The final window must wrap around:
        # [4, 0, 1, 2].
        expected = torch.tensor([4.0, 0.0, 1.0, 2.0])

        self.assertTrue(
            torch.equal(windows[1, :, 0], expected)
        )

        self.assertTrue(valid.all().item())

    def test_validity_mask_excludes_latitude_and_vertical_padding(self):
        x = torch.randn(1, 1, 3, 5, 8)

        windows, valid, _ = window_partition_3d(
            x,
            (2, 4, 4),
        )

        self.assertTrue((~valid).any().item())

        mask = window_validity_to_attention_mask(
            valid,
            dtype=torch.float32,
        )

        self.assertEqual(
            tuple(mask.shape),
            (windows.shape[0], windows.shape[1], windows.shape[1]),
        )

        expanded_valid = valid[:, None, :].expand_as(mask)

        self.assertTrue(
            (mask[expanded_valid] == 0).all().item()
        )

        self.assertTrue(
            (
                mask[~expanded_valid]
                == torch.finfo(torch.float32).min
            ).all().item()
        )

    def test_invalid_input_rank(self):
        with self.assertRaises(ValueError):
            window_partition_3d(torch.randn(1, 3, 8, 8))

    def test_integer_input_is_rejected(self):
        with self.assertRaises(TypeError):
            window_partition_3d(
                torch.ones(1, 3, 8, 8, 4, dtype=torch.int32)
            )

    def test_invalid_window_size(self):
        with self.assertRaises(ValueError):
            window_partition_3d(
                torch.randn(1, 3, 8, 8, 4),
                (2, 0, 4),
            )

    def test_wrong_window_count_is_rejected(self):
        x = torch.randn(1, 3, 8, 8, 16)

        windows, _, info = window_partition_3d(
            x,
            (2, 4, 4),
        )

        with self.assertRaises(ValueError):
            window_reverse_3d(windows[:-1], info)

    def test_invalid_validity_tensor_is_rejected(self):
        with self.assertRaises(TypeError):
            window_validity_to_attention_mask(
                torch.ones(2, 8)
            )

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "Apple MPS is unavailable",
    )
    def test_mps_partition_reverse_and_backward(self):
        device = torch.device("mps")

        x = torch.randn(
            1, 3, 7, 9, 8,
            device=device,
            requires_grad=True,
        )

        windows, valid, info = window_partition_3d(
            x,
            (2, 4, 4),
        )

        mask = window_validity_to_attention_mask(
            valid,
            dtype=torch.float32,
        )

        restored = window_reverse_3d(windows, info)

        loss = windows.square().mean() + restored.square().mean()
        loss.backward()

        torch.mps.synchronize()

        self.assertEqual(windows.device.type, "mps")
        self.assertEqual(restored.device.type, "mps")
        self.assertEqual(mask.device.type, "mps")

        self.assertTrue(
            torch.allclose(restored, x.detach(), atol=1e-6)
        )

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())


if __name__ == "__main__":
    unittest.main()
