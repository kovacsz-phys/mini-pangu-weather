"""Tests for timestamp-aligned atmospheric forecast datasets."""

import unittest
from datetime import datetime, timedelta, timezone

import torch

from mini_pangu.dataset import AtmosphericForecastDataset


class TestAtmosphericForecastDataset(unittest.TestCase):

    def setUp(self):
        self.start = datetime(2020, 1, 1)
        self.interval = timedelta(hours=1)
        self.timestamps = [
            self.start + index * self.interval
            for index in range(13)
        ]
        self.fields = torch.arange(
            13 * 4 * 3 * 2 * 2,
            dtype=torch.float32,
        ).reshape(13, 4, 3, 2, 2)

    def make_dataset(self, **kwargs):
        return AtmosphericForecastDataset(
            self.fields,
            self.timestamps,
            **kwargs,
        )

    def test_six_hour_forecast_pairs(self):
        dataset = self.make_dataset(
            forecast_horizon=timedelta(hours=6),
            expected_interval=timedelta(hours=1),
        )

        self.assertEqual(len(dataset), 7)

        for input_index, target_index in dataset.pairs:
            self.assertEqual(
                self.timestamps[target_index] - self.timestamps[input_index],
                timedelta(hours=6),
            )

    def test_input_and_target_shapes(self):
        dataset = self.make_dataset()
        inputs, targets = dataset[0]

        self.assertEqual(inputs.shape, (4, 3, 2, 2))
        self.assertEqual(targets.shape, (4, 3, 2, 2))

    def test_target_is_six_hours_after_input(self):
        dataset = self.make_dataset()
        inputs, targets = dataset[0]

        self.assertTrue(torch.equal(inputs, self.fields[0]))
        self.assertTrue(torch.equal(targets, self.fields[6]))

    def test_six_hourly_sampling(self):
        timestamps = [
            self.start + index * timedelta(hours=6)
            for index in range(5)
        ]

        fields = torch.randn(5, 4, 3, 2, 2)

        dataset = AtmosphericForecastDataset(
            fields,
            timestamps,
            forecast_horizon=timedelta(hours=6),
            expected_interval=timedelta(hours=6),
        )

        self.assertEqual(len(dataset), 4)

    def test_custom_forecast_horizon(self):
        dataset = self.make_dataset(
            forecast_horizon=timedelta(hours=3),
        )

        self.assertEqual(len(dataset), 10)
        self.assertEqual(dataset.pairs[0], (0, 3))

    def test_missing_target_is_not_paired(self):
        timestamps = [
            value for index, value in enumerate(self.timestamps)
            if index != 6
        ]
        fields = self.fields[torch.tensor(
            [index for index in range(13) if index != 6]
        )]

        dataset = AtmosphericForecastDataset(
            fields,
            timestamps,
            forecast_horizon=timedelta(hours=6),
        )

        self.assertNotIn((0, 5), dataset.pairs)
        self.assertNotIn((0, 6), dataset.pairs)

    def test_missing_timestamp_is_rejected_when_interval_is_required(self):
        timestamps = [
            value for index, value in enumerate(self.timestamps)
            if index != 4
        ]
        fields = self.fields[torch.tensor(
            [index for index in range(13) if index != 4]
        )]

        with self.assertRaisesRegex(ValueError, "missing or irregular"):
            AtmosphericForecastDataset(
                fields,
                timestamps,
                expected_interval=timedelta(hours=1),
            )

    def test_irregular_timestamps_are_allowed_without_interval_constraint(self):
        timestamps = [
            self.start,
            self.start + timedelta(hours=1),
            self.start + timedelta(hours=3),
            self.start + timedelta(hours=9),
        ]
        fields = torch.randn(4, 4, 3, 2, 2)

        dataset = AtmosphericForecastDataset(
            fields,
            timestamps,
            forecast_horizon=timedelta(hours=2),
        )

        self.assertEqual(dataset.pairs, [(1, 2)])

    def test_training_boundary_excludes_crossing_pairs(self):
        boundary = self.start + timedelta(hours=6)

        dataset = self.make_dataset(
            start_time=self.start,
            end_time=boundary,
        )

        self.assertEqual(dataset.pairs, [(0, 6)])
        self.assertTrue(
            all(
                self.timestamps[target] <= boundary
                for _, target in dataset.pairs
            )
        )

    def test_validation_boundary_excludes_earlier_inputs(self):
        boundary = self.start + timedelta(hours=6)

        dataset = self.make_dataset(
            start_time=boundary,
            end_time=self.timestamps[-1],
        )

        self.assertEqual(dataset.pairs, [(6, 12)])

    def test_both_input_and_target_must_be_inside_boundaries(self):
        lower = self.start + timedelta(hours=2)
        upper = self.start + timedelta(hours=10)

        dataset = self.make_dataset(
            start_time=lower,
            end_time=upper,
        )

        self.assertEqual(dataset.pairs, [(2, 8), (3, 9), (4, 10)])

    def test_no_valid_pairs_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No valid forecast pairs"):
            self.make_dataset(
                start_time=self.timestamps[10],
                end_time=self.timestamps[11],
            )

    def test_duplicate_timestamps_are_rejected(self):
        timestamps = list(self.timestamps)
        timestamps[5] = timestamps[4]

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            AtmosphericForecastDataset(self.fields, timestamps)

    def test_unordered_timestamps_are_rejected(self):
        timestamps = list(self.timestamps)
        timestamps[5], timestamps[6] = timestamps[6], timestamps[5]

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            AtmosphericForecastDataset(self.fields, timestamps)

    def test_timestamp_count_must_match_data(self):
        with self.assertRaisesRegex(ValueError, "Expected 13 timestamps"):
            AtmosphericForecastDataset(self.fields, self.timestamps[:-1])

    def test_non_datetime_timestamp_is_rejected(self):
        timestamps = list(self.timestamps)
        timestamps[3] = "2020-01-01 03:00"

        with self.assertRaises(TypeError):
            AtmosphericForecastDataset(self.fields, timestamps)

    def test_mixed_timezone_awareness_is_rejected(self):
        timestamps = list(self.timestamps)
        timestamps[0] = timestamps[0].replace(tzinfo=timezone.utc)

        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            AtmosphericForecastDataset(self.fields, timestamps)

    def test_timezone_aware_timestamps_are_supported(self):
        timestamps = [
            (self.start + index * self.interval).replace(
                tzinfo=timezone.utc
            )
            for index in range(13)
        ]

        dataset = AtmosphericForecastDataset(
            self.fields,
            timestamps,
            expected_interval=timedelta(hours=1),
        )

        self.assertEqual(len(dataset), 7)

    def test_invalid_forecast_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_dataset(forecast_horizon=timedelta(0))

    def test_invalid_expected_interval_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_dataset(expected_interval=timedelta(0))

    def test_invalid_boundary_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "start_time"):
            self.make_dataset(
                start_time=self.timestamps[8],
                end_time=self.timestamps[4],
            )

    def test_negative_index_is_supported(self):
        dataset = self.make_dataset()

        inputs, targets = dataset[-1]

        self.assertTrue(torch.equal(inputs, self.fields[6]))
        self.assertTrue(torch.equal(targets, self.fields[12]))

    def test_out_of_range_index_is_rejected(self):
        dataset = self.make_dataset()

        with self.assertRaises(IndexError):
            _ = dataset[len(dataset)]

    def test_non_integer_index_is_rejected(self):
        dataset = self.make_dataset()

        with self.assertRaises(TypeError):
            _ = dataset[1.5]

    def test_underlying_tensor_is_not_copied(self):
        dataset = self.make_dataset()

        self.assertIs(dataset.fields, self.fields)
        self.assertEqual(dataset.fields.data_ptr(), self.fields.data_ptr())

    def test_dataloader_batches_forecast_pairs(self):
        from torch.utils.data import DataLoader

        dataset = self.make_dataset()
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        inputs, targets = next(iter(loader))

        self.assertEqual(inputs.shape, (2, 4, 3, 2, 2))
        self.assertEqual(targets.shape, (2, 4, 3, 2, 2))


if __name__ == "__main__":
    unittest.main()
