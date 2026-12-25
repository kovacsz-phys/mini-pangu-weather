import unittest

import torch

from mini_pangu import LatitudeWeightedMSELoss


class TestLatitudeWeightedMSELoss(unittest.TestCase):
    def setUp(self):
        self.latitude = torch.tensor([-60.0, -30.0, 0.0, 30.0, 60.0])
        self.prediction = torch.ones(2, 4, 3, 5, 8)
        self.target = torch.zeros_like(self.prediction)

    def test_uniform_error_returns_unweighted_mse(self):
        loss = LatitudeWeightedMSELoss(self.latitude)
        self.assertAlmostEqual(loss(self.prediction, self.target).item(), 1.0, places=6)

    def test_output_is_scalar(self):
        loss = LatitudeWeightedMSELoss(self.latitude)
        self.assertEqual(loss(self.prediction, self.target).ndim, 0)

    def test_equatorial_error_has_greater_weight_than_high_latitude(self):
        prediction = torch.zeros(1, 1, 1, 5, 1)
        prediction[0, 0, 0, 2, 0] = 1.0
        prediction[0, 0, 0, 0, 0] = 1.0

        loss = LatitudeWeightedMSELoss(self.latitude)
        weights = loss.latitude_weights

        self.assertGreater(weights[2].item(), weights[0].item())

        expected = (weights[2] + weights[0]) / 5.0
        self.assertAlmostEqual(loss(prediction, torch.zeros_like(prediction)).item(),
                               expected.item(), places=6)

    def test_longitude_cells_have_equal_weight(self):
        prediction = torch.zeros(1, 1, 1, 5, 4)
        prediction[0, 0, 0, 2, 0] = 1.0
        prediction[0, 0, 0, 2, 3] = 1.0

        loss = LatitudeWeightedMSELoss(self.latitude)
        expected = 2.0 * loss.latitude_weights[2] / 20.0

        self.assertAlmostEqual(
            loss(prediction, torch.zeros_like(prediction)).item(),
            expected.item(),
            places=6,
        )

    def test_channel_weights_are_normalized(self):
        loss = LatitudeWeightedMSELoss(
            self.latitude,
            channel_weights=[1.0, 2.0, 3.0, 4.0],
        )
        self.assertAlmostEqual(loss(self.prediction, self.target).item(), 1.0, places=6)

    def test_level_weights_are_normalized(self):
        loss = LatitudeWeightedMSELoss(
            self.latitude,
            level_weights=[1.0, 2.0, 3.0],
        )
        self.assertAlmostEqual(loss(self.prediction, self.target).item(), 1.0, places=6)

    def test_combined_channel_and_level_weights(self):
        loss = LatitudeWeightedMSELoss(
            self.latitude,
            channel_weights=[1.0, 2.0, 3.0, 4.0],
            level_weights=[1.0, 2.0, 3.0],
        )
        self.assertAlmostEqual(loss(self.prediction, self.target).item(), 1.0, places=6)

    def test_channel_weights_change_relative_contribution(self):
        prediction = torch.zeros(1, 2, 1, 5, 1)
        prediction[:, 1] = 1.0
        weights = [1.0, 3.0]

        loss = LatitudeWeightedMSELoss(
            self.latitude,
            channel_weights=weights,
        )

        self.assertAlmostEqual(loss(prediction, torch.zeros_like(prediction)).item(),
                               0.75, places=6)

    def test_level_weights_change_relative_contribution(self):
        prediction = torch.zeros(1, 1, 2, 5, 1)
        prediction[:, :, 0] = 1.0

        loss = LatitudeWeightedMSELoss(
            self.latitude,
            level_weights=[3.0, 1.0],
        )

        self.assertAlmostEqual(loss(prediction, torch.zeros_like(prediction)).item(),
                               0.75, places=6)

    def test_backward_produces_finite_gradients(self):
        prediction = self.prediction.clone().requires_grad_(True)
        loss = LatitudeWeightedMSELoss(self.latitude)(prediction, self.target)
        loss.backward()

        self.assertIsNotNone(prediction.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_input_shape_mismatch_is_rejected(self):
        loss = LatitudeWeightedMSELoss(self.latitude)
        with self.assertRaises(ValueError):
            loss(self.prediction, torch.zeros(1))

    def test_wrong_latitude_dimension_is_rejected(self):
        loss = LatitudeWeightedMSELoss(self.latitude)
        with self.assertRaises(ValueError):
            loss(torch.ones(1, 1, 1, 4, 8), torch.zeros(1, 1, 1, 4, 8))

    def test_wrong_channel_weight_count_is_rejected(self):
        loss = LatitudeWeightedMSELoss(self.latitude, channel_weights=[1.0, 2.0])
        with self.assertRaises(ValueError):
            loss(self.prediction, self.target)

    def test_wrong_level_weight_count_is_rejected(self):
        loss = LatitudeWeightedMSELoss(self.latitude, level_weights=[1.0, 2.0])
        with self.assertRaises(ValueError):
            loss(self.prediction, self.target)

    def test_integer_prediction_is_rejected(self):
        loss = LatitudeWeightedMSELoss(self.latitude)
        with self.assertRaises(TypeError):
            loss(torch.ones(1, 1, 1, 5, 2, dtype=torch.int32),
                 torch.zeros(1, 1, 1, 5, 2, dtype=torch.int32))

    def test_mismatched_prediction_dtype_is_rejected(self):
        loss = LatitudeWeightedMSELoss(self.latitude)
        with self.assertRaises(TypeError):
            loss(torch.ones(1, 1, 1, 5, 2),
                 torch.zeros(1, 1, 1, 5, 2, dtype=torch.float64))

    def test_invalid_latitude_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            LatitudeWeightedMSELoss([[0.0, 30.0]])

    def test_non_finite_latitude_is_rejected(self):
        with self.assertRaises(ValueError):
            LatitudeWeightedMSELoss([0.0, float("nan")])

    def test_out_of_range_latitude_is_rejected(self):
        with self.assertRaises(ValueError):
            LatitudeWeightedMSELoss([-91.0, 0.0])

    def test_invalid_channel_weights_are_rejected(self):
        for weights in ([], [1.0, -1.0], [0.0, 0.0], [1.0, float("inf")]):
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    LatitudeWeightedMSELoss(self.latitude, channel_weights=weights)

    def test_invalid_level_weights_are_rejected(self):
        for weights in ([], [1.0, -1.0], [0.0, 0.0], [1.0, float("nan")]):
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    LatitudeWeightedMSELoss(self.latitude, level_weights=weights)

    def test_mps_forward_and_backward(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")

        loss_function = LatitudeWeightedMSELoss(self.latitude).to("mps")
        prediction = torch.randn(2, 4, 3, 5, 8, device="mps", requires_grad=True)
        target = torch.randn_like(prediction)

        loss = loss_function(prediction, target)
        loss.backward()
        torch.mps.synchronize()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(prediction.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())


if __name__ == "__main__":
    unittest.main()
