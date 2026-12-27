"""Tests for the atmospheric forecast training pipeline."""

import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mini_pangu.loss import LatitudeWeightedMSELoss
from mini_pangu.normalization import AtmosphericNormalization
from mini_pangu.trainer import ForecastTrainer, select_device, set_seed


class TinyForecastModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.grad_modes = []

    def forward(
        self,
        x,
        pressure_hpa,
        latitude_deg,
        longitude_deg,
    ):
        self.grad_modes.append(torch.is_grad_enabled())
        return x * self.scale


class ControlledTrainer(ForecastTrainer):
    """Deterministic trainer for testing early stopping."""

    def __init__(self, *args, validation_losses, **kwargs):
        super().__init__(*args, **kwargs)
        self.validation_losses = iter(validation_losses)

    def train_epoch(self, loader):
        with torch.no_grad():
            self.model.scale.add_(1.0)
        return {"loss": 1.0, "mse": 1.0, "mae": 1.0}

    def validate_epoch(self, loader):
        loss = next(self.validation_losses)
        return {"loss": loss, "mse": loss, "mae": loss}


class TestForecastTrainer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

        self.fields = torch.randn(8, 1, 1, 2, 2)
        self.targets = self.fields * 0.8

        self.normalization = AtmosphericNormalization(
            num_channels=1,
            num_levels=1,
        )
        self.normalization.update(self.fields)
        self.normalization.finalize()

        self.latitude = torch.tensor([-45.0, 45.0])
        self.pressure = torch.tensor([850.0])
        self.longitude = torch.tensor([0.0, 180.0])

        self.model = TinyForecastModel()
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=0.01,
        )
        self.loss_fn = LatitudeWeightedMSELoss(self.latitude)

        self.dataset = TensorDataset(self.fields, self.targets)
        self.loader = DataLoader(
            self.dataset,
            batch_size=3,
            shuffle=False,
        )

    def make_trainer(self, **kwargs):
        arguments = {
            "model": self.model,
            "optimizer": self.optimizer,
            "normalization": self.normalization,
            "loss_fn": self.loss_fn,
            "pressure_hpa": self.pressure,
            "latitude_deg": self.latitude,
            "longitude_deg": self.longitude,
            "device": "cpu",
        }
        arguments.update(kwargs)
        return ForecastTrainer(**arguments)

    def test_device_selection_returns_torch_device(self):
        self.assertIsInstance(select_device(), torch.device)

    def test_seed_reproduces_random_numbers(self):
        set_seed(123)
        first = torch.rand(5)

        set_seed(123)
        second = torch.rand(5)

        self.assertTrue(torch.equal(first, second))

    def test_negative_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            set_seed(-1)

    def test_unfitted_normalization_is_rejected(self):
        normalization = AtmosphericNormalization(1, 1)

        with self.assertRaises(ValueError):
            ForecastTrainer(
                self.model,
                self.optimizer,
                normalization,
                self.loss_fn,
                self.pressure,
                self.latitude,
                self.longitude,
                device="cpu",
            )

    def test_training_updates_model_parameters(self):
        trainer = self.make_trainer()
        initial = self.model.scale.detach().clone()

        metrics = trainer.train_epoch(self.loader)

        self.assertFalse(torch.equal(initial, self.model.scale.detach()))
        self.assertEqual(set(metrics), {"loss", "mse", "mae"})
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))

    def test_validation_does_not_update_parameters(self):
        trainer = self.make_trainer()
        initial = self.model.scale.detach().clone()

        trainer.validate_epoch(self.loader)

        self.assertTrue(torch.equal(initial, self.model.scale.detach()))

    def test_validation_disables_gradient_tracking(self):
        trainer = self.make_trainer()

        trainer.validate_epoch(self.loader)

        self.assertTrue(self.model.grad_modes)
        self.assertTrue(all(mode is False for mode in self.model.grad_modes))

    def test_training_enables_gradient_tracking(self):
        trainer = self.make_trainer()

        trainer.train_epoch(self.loader)

        self.assertTrue(self.model.grad_modes)
        self.assertTrue(all(mode is True for mode in self.model.grad_modes))

    def test_validation_leaves_model_in_evaluation_mode(self):
        trainer = self.make_trainer()

        trainer.validate_epoch(self.loader)

        self.assertFalse(self.model.training)

    def test_training_leaves_model_in_training_mode(self):
        trainer = self.make_trainer()

        trainer.train_epoch(self.loader)

        self.assertTrue(self.model.training)

    def test_partial_final_batch_is_supported(self):
        trainer = self.make_trainer()

        metrics = trainer.train_epoch(self.loader)

        self.assertEqual(len(self.dataset), 8)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))

    def test_empty_loader_is_rejected(self):
        trainer = self.make_trainer()
        empty_loader = DataLoader(
            TensorDataset(
                torch.empty(0, 1, 1, 2, 2),
                torch.empty(0, 1, 1, 2, 2),
            ),
            batch_size=2,
        )

        with self.assertRaises(ValueError):
            trainer.train_epoch(empty_loader)

    def test_invalid_batch_structure_is_rejected(self):
        trainer = self.make_trainer()
        loader = DataLoader(
            TensorDataset(self.fields),
            batch_size=2,
        )

        with self.assertRaises(ValueError):
            trainer.train_epoch(loader)

    def test_batch_rank_is_validated(self):
        trainer = self.make_trainer()
        batch = (torch.randn(2, 1, 2, 2), torch.randn(2, 1, 2, 2))
        with self.assertRaisesRegex(ValueError, "shape"):
            trainer.train_epoch([batch])

    def test_input_and_target_shapes_must_match(self):
        trainer = self.make_trainer()
        batch = (torch.randn(2, 1, 1, 2, 2), torch.randn(2, 1, 1, 2, 3))
        with self.assertRaisesRegex(ValueError, "shapes must match"):
            trainer.train_epoch([batch])

    def test_empty_batch_dimensions_are_rejected(self):
        trainer = self.make_trainer()
        batch = (torch.empty(0, 1, 1, 2, 2), torch.empty(0, 1, 1, 2, 2))
        with self.assertRaisesRegex(ValueError, "non-zero"):
            trainer.train_epoch([batch])

    def test_zero_spatial_batch_dimension_is_rejected(self):
        trainer = self.make_trainer()
        inputs = torch.empty(2, 1, 1, 0, 2)
        with self.assertRaisesRegex(ValueError, "Batch dimensions"):
            trainer.train_epoch([(inputs, inputs.clone())])

    def test_invalid_model_channel_metadata_is_rejected(self):
        trainer = self.make_trainer()
        for name, value, error in (
            ("in_channels", 0, ValueError),
            ("in_channels", True, TypeError),
            ("in_channels", 1.5, TypeError),
            ("out_channels", 0, ValueError),
            ("out_channels", False, TypeError),
            ("out_channels", 1.5, TypeError),
        ):
            with self.subTest(name=name, value=value):
                setattr(trainer.model, name, value)
                with self.assertRaises(error):
                    trainer.train_epoch([(self.fields[:2], self.targets[:2])])
                delattr(trainer.model, name)

    def test_batch_grid_must_match_coordinates(self):
        trainer = self.make_trainer()
        cases = (
            (torch.randn(2, 1, 1, 3, 2), "latitude"),
            (torch.randn(2, 1, 1, 2, 3), "longitude"),
            (torch.randn(2, 1, 2, 2, 2), "pressure"),
        )
        for inputs, dimension in cases:
            with self.subTest(dimension=dimension):
                with self.assertRaisesRegex(ValueError, dimension):
                    trainer.train_epoch([(inputs, inputs.clone())])

    def test_non_finite_batch_values_are_rejected(self):
        trainer = self.make_trainer()
        inputs = self.fields[:2].clone()
        inputs[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            trainer.train_epoch([(inputs, self.targets[:2])])

        targets = self.targets[:2].clone()
        targets[0, 0, 0, 0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            trainer.train_epoch([(self.fields[:2], targets)])

    def test_latitude_out_of_range_is_rejected(self):
        for latitude in (torch.tensor([-91.0, 45.0]), torch.tensor([-45.0, 91.0])):
            with self.subTest(latitude=latitude):
                with self.assertRaisesRegex(ValueError, "latitude_deg"):
                    self.make_trainer(latitude_deg=latitude)

    def test_longitude_out_of_range_is_rejected(self):
        for longitude in (torch.tensor([-1.0, 180.0]), torch.tensor([0.0, 360.0])):
            with self.subTest(longitude=longitude):
                with self.assertRaisesRegex(ValueError, "longitude_deg"):
                    self.make_trainer(longitude_deg=longitude)

    def test_fit_returns_epoch_metrics(self):
        trainer = self.make_trainer()

        history = trainer.fit(
            self.loader,
            self.loader,
            epochs=2,
        )

        self.assertEqual(len(history), 2)

        expected_keys = {
            "epoch",
            "train_loss",
            "train_mse",
            "train_mae",
            "validation_loss",
            "validation_mse",
            "validation_mae",
            "learning_rate",
        }

        self.assertEqual(set(history[0]), expected_keys)
        self.assertEqual(history[0]["epoch"], 1.0)
        self.assertEqual(history[1]["epoch"], 2.0)

    def test_invalid_epoch_count_is_rejected(self):
        trainer = self.make_trainer()

        for epochs in (0, -1, 1.5, True):
            with self.subTest(epochs=epochs):
                with self.assertRaises(ValueError):
                    trainer.fit(self.loader, self.loader, epochs)

    def test_learning_rate_scheduler_is_used(self):
        scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=1,
            gamma=0.5,
        )
        trainer = self.make_trainer(scheduler=scheduler)

        history = trainer.fit(
            self.loader,
            self.loader,
            epochs=2,
        )

        self.assertAlmostEqual(history[0]["learning_rate"], 0.005)
        self.assertAlmostEqual(history[1]["learning_rate"], 0.0025)

    def test_early_stopping_restores_best_model(self):
        trainer = ControlledTrainer(
            model=self.model,
            optimizer=self.optimizer,
            normalization=self.normalization,
            loss_fn=self.loss_fn,
            pressure_hpa=self.pressure,
            latitude_deg=self.latitude,
            longitude_deg=self.longitude,
            device="cpu",
            patience=1,
            validation_losses=[1.0, 2.0, 3.0],
        )

        history = trainer.fit(
            self.loader,
            self.loader,
            epochs=10,
        )

        self.assertEqual(len(history), 2)
        self.assertAlmostEqual(self.model.scale.item(), 1.5)

    def test_min_delta_controls_improvement(self):
        trainer = ControlledTrainer(
            model=self.model,
            optimizer=self.optimizer,
            normalization=self.normalization,
            loss_fn=self.loss_fn,
            pressure_hpa=self.pressure,
            latitude_deg=self.latitude,
            longitude_deg=self.longitude,
            device="cpu",
            patience=1,
            min_delta=0.1,
            validation_losses=[1.0, 0.95],
        )

        history = trainer.fit(
            self.loader,
            self.loader,
            epochs=10,
        )

        self.assertEqual(len(history), 2)

    def test_invalid_patience_is_rejected(self):
        for patience in (0, -1, 1.5, True):
            with self.subTest(patience=patience):
                with self.assertRaises(ValueError):
                    self.make_trainer(patience=patience)

    def test_invalid_min_delta_is_rejected(self):
        for min_delta in (-1.0, float("nan"), float("inf")):
            with self.subTest(min_delta=min_delta):
                with self.assertRaises(ValueError):
                    self.make_trainer(min_delta=min_delta)

    def test_invalid_coordinate_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            ForecastTrainer(
                self.model,
                self.optimizer,
                self.normalization,
                self.loss_fn,
                self.pressure,
                torch.zeros(2, 2),
                self.longitude,
                device="cpu",
            )

    def test_non_finite_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            ForecastTrainer(
                self.model,
                self.optimizer,
                self.normalization,
                self.loss_fn,
                self.pressure,
                torch.tensor([-45.0, float("nan")]),
                self.longitude,
                device="cpu",
            )

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "Apple MPS is not available",
    )
    def test_mps_training_and_validation(self):
        model = TinyForecastModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        trainer = ForecastTrainer(
            model=model,
            optimizer=optimizer,
            normalization=self.normalization,
            loss_fn=self.loss_fn,
            pressure_hpa=self.pressure,
            latitude_deg=self.latitude,
            longitude_deg=self.longitude,
            device="mps",
        )

        train_metrics = trainer.train_epoch(self.loader)
        validation_metrics = trainer.validate_epoch(self.loader)

        self.assertTrue(torch.isfinite(torch.tensor(train_metrics["loss"])))
        self.assertTrue(torch.isfinite(torch.tensor(validation_metrics["loss"])))
        self.assertEqual(next(model.parameters()).device.type, "mps")


if __name__ == "__main__":
    unittest.main()
