import io
import unittest

import torch

from mini_pangu import AtmosphericNormalization


class TestAtmosphericNormalization(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.data = torch.randn(8, 4, 3, 5, 7)

        self.normalizer = AtmosphericNormalization(
            num_channels=4,
            num_levels=3,
        )

    def test_statistics_are_initially_unfitted(self):
        self.assertFalse(self.normalizer.fitted.item())

    def test_forward_before_finalization_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.normalizer(self.data)

    def test_finalize_without_data_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.normalizer.finalize()

    def test_streaming_statistics_match_direct_statistics(self):
        self.normalizer.update(self.data[:3])
        self.normalizer.update(self.data[3:6])
        self.normalizer.update(self.data[6:])
        self.normalizer.finalize()

        expected_mean = self.data.mean(dim=(0, 3, 4))
        expected_std = self.data.std(
            dim=(0, 3, 4),
            correction=0,
        )

        self.assertTrue(
            torch.allclose(
                self.normalizer.mean,
                expected_mean,
                atol=1e-6,
                rtol=1e-6,
            )
        )

        self.assertTrue(
            torch.allclose(
                self.normalizer.std,
                expected_std,
                atol=1e-6,
                rtol=1e-6,
            )
        )

    def test_normalized_values_have_zero_mean_and_unit_std(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        normalized = self.normalizer(self.data)

        means = normalized.mean(dim=(0, 3, 4))
        stds = normalized.std(dim=(0, 3, 4), correction=0)

        self.assertTrue(torch.allclose(
            means,
            torch.zeros_like(means),
            atol=1e-5,
        ))

        self.assertTrue(torch.allclose(
            stds,
            torch.ones_like(stds),
            atol=1e-5,
        ))

    def test_each_variable_and_level_has_independent_statistics(self):
        data = torch.zeros(4, 2, 3, 2, 2)

        for channel in range(2):
            for level in range(3):
                data[:, channel, level] = (
                    10.0 * channel + 100.0 * level
                    + torch.arange(4).view(4, 1, 1)
                )

        normalizer = AtmosphericNormalization(2, 3)
        normalizer.update(data)
        normalizer.finalize()

        expected_mean = data.mean(dim=(0, 3, 4))

        self.assertTrue(torch.allclose(
            normalizer.mean,
            expected_mean,
            atol=1e-6,
        ))

        self.assertFalse(torch.allclose(
            normalizer.mean[0],
            normalizer.mean[1],
        ))

    def test_inverse_recovers_original_values(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        normalized = self.normalizer(self.data)
        recovered = self.normalizer.inverse(normalized)

        self.assertTrue(torch.allclose(
            recovered,
            self.data,
            atol=1e-5,
            rtol=1e-5,
        ))

    def test_constant_fields_remain_finite(self):
        data = torch.ones(3, 2, 2, 4, 5) * 17.0

        normalizer = AtmosphericNormalization(2, 2)
        normalizer.update(data)
        normalizer.finalize()

        normalized = normalizer(data)
        recovered = normalizer.inverse(normalized)

        self.assertTrue(torch.isfinite(normalized).all())
        self.assertTrue(torch.equal(
            normalizer.std,
            torch.zeros_like(normalizer.std),
        ))
        self.assertTrue(torch.allclose(recovered, data))

    def test_constant_fields_normalize_to_zero(self):
        data = torch.full((2, 2, 2, 3, 3), 5.0)

        normalizer = AtmosphericNormalization(2, 2)
        normalizer.update(data)
        normalizer.finalize()

        self.assertTrue(torch.equal(
            normalizer(data),
            torch.zeros_like(data),
        ))

    def test_statistics_are_finite(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        self.assertTrue(torch.isfinite(self.normalizer.mean).all())
        self.assertTrue(torch.isfinite(self.normalizer.std).all())

    def test_buffers_are_registered(self):
        self.assertIn("mean", dict(self.normalizer.named_buffers()))
        self.assertIn("std", dict(self.normalizer.named_buffers()))
        self.assertIn("fitted", dict(self.normalizer.named_buffers()))

    def test_state_dict_preserves_statistics(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        buffer = io.BytesIO()
        torch.save(self.normalizer.state_dict(), buffer)
        buffer.seek(0)

        restored = AtmosphericNormalization(4, 3)
        restored.load_state_dict(
            torch.load(buffer, map_location="cpu", weights_only=True)
        )

        self.assertTrue(restored.fitted.item())
        self.assertTrue(torch.equal(restored.mean, self.normalizer.mean))
        self.assertTrue(torch.equal(restored.std, self.normalizer.std))

        original_output = self.normalizer(self.data)
        restored_output = restored(self.data)

        self.assertTrue(torch.equal(original_output, restored_output))

    def test_update_after_finalization_is_rejected(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        with self.assertRaises(RuntimeError):
            self.normalizer.update(self.data)

    def test_repeated_finalization_is_rejected(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        with self.assertRaises(RuntimeError):
            self.normalizer.finalize()

    def test_wrong_input_rank_is_rejected(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        with self.assertRaises(ValueError):
            self.normalizer(torch.randn(2, 3, 4, 5))

    def test_wrong_channel_count_is_rejected(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        with self.assertRaises(ValueError):
            self.normalizer(torch.randn(2, 5, 3, 5, 7))

    def test_wrong_level_count_is_rejected(self):
        self.normalizer.update(self.data)
        self.normalizer.finalize()

        with self.assertRaises(ValueError):
            self.normalizer(torch.randn(2, 4, 2, 5, 7))

    def test_integer_input_is_rejected(self):
        with self.assertRaises(TypeError):
            self.normalizer.update(
                torch.ones(2, 4, 3, 5, 7, dtype=torch.int32)
            )

    def test_non_finite_input_is_rejected(self):
        data = self.data.clone()
        data[0, 0, 0, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            self.normalizer.update(data)

    def test_invalid_epsilon_is_rejected(self):
        with self.assertRaises(ValueError):
            AtmosphericNormalization(eps=0)

        with self.assertRaises(ValueError):
            AtmosphericNormalization(eps=float("inf"))

    def test_invalid_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            AtmosphericNormalization(num_channels=0)

        with self.assertRaises(ValueError):
            AtmosphericNormalization(num_levels=-1)

    def test_mps_forward_and_backward(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")

        self.normalizer.update(self.data)
        self.normalizer.finalize()
        self.normalizer = self.normalizer.to("mps")

        data = self.data.to("mps").requires_grad_(True)

        normalized = self.normalizer(data)
        normalized.square().mean().backward()

        torch.mps.synchronize()

        self.assertEqual(normalized.device.type, "mps")
        self.assertTrue(torch.isfinite(normalized).all().item())
        self.assertTrue(torch.isfinite(data.grad).all().item())

        recovered = self.normalizer.inverse(normalized.detach())

        self.assertTrue(torch.allclose(
            recovered,
            data.detach(),
            atol=1e-5,
            rtol=1e-5,
        ))


if __name__ == "__main__":
    unittest.main()
