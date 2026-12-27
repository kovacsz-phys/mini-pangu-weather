"""Tests for complete and inference-only atmospheric checkpoints."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mini_pangu.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    load_checkpoint_normalization,
    load_inference_checkpoint,
    restore_rng_state,
    save_checkpoint,
    save_inference_checkpoint,
)
from mini_pangu.loss import LatitudeWeightedMSELoss
from mini_pangu.normalization import AtmosphericNormalization
from mini_pangu.trainer import ForecastTrainer, set_seed


class StochasticForecastModel(nn.Module):
    """Small stochastic model for testing reproducible training."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.dropout = nn.Dropout(p=0.25)

    def forward(self, x, pressure_hpa, latitude_deg, longitude_deg):
        return self.dropout(x) * self.scale


class TestCheckpoint(unittest.TestCase):

    def setUp(self):
        self.fields = torch.linspace(
            -1.0,
            1.0,
            steps=32,
        ).reshape(8, 1, 1, 2, 2)

        self.targets = self.fields * 0.8 + 0.1

        self.pressure = torch.tensor([850.0])
        self.latitude = torch.tensor([-45.0, 45.0])
        self.longitude = torch.tensor([0.0, 180.0])

    def make_normalization(self):
        normalization = AtmosphericNormalization(
            num_channels=1,
            num_levels=1,
        )
        normalization.update(self.fields)
        normalization.finalize()
        return normalization

    def make_trainer(self, scheduler=True):
        model = StochasticForecastModel()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.01,
        )

        lr_scheduler = (
            torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=2,
                gamma=0.5,
            )
            if scheduler
            else None
        )

        trainer = ForecastTrainer(
            model=model,
            optimizer=optimizer,
            normalization=self.make_normalization(),
            loss_fn=LatitudeWeightedMSELoss(self.latitude),
            pressure_hpa=self.pressure,
            latitude_deg=self.latitude,
            longitude_deg=self.longitude,
            device="cpu",
            scheduler=lr_scheduler,
        )

        return trainer

    def make_loaders(self):
        dataset = TensorDataset(self.fields, self.targets)

        train_generator = torch.Generator()
        train_generator.manual_seed(101)

        validation_generator = torch.Generator()
        validation_generator.manual_seed(202)

        train_loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=True,
            generator=train_generator,
        )

        validation_loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=True,
            generator=validation_generator,
        )

        return train_loader, validation_loader

    def assert_model_states_equal(self, first, second):
        first_state = first.state_dict()
        second_state = second.state_dict()

        self.assertEqual(first_state.keys(), second_state.keys())

        for key in first_state:
            self.assertTrue(
                torch.equal(first_state[key], second_state[key]),
                msg=f"Model parameter differs: {key}",
            )

    def assert_optimizer_states_equal(self, first, second):
        first_state = first.state_dict()
        second_state = second.state_dict()

        self.assertEqual(
            first_state["param_groups"],
            second_state["param_groups"],
        )

        self.assertEqual(
            first_state["state"].keys(),
            second_state["state"].keys(),
        )

        for parameter_id in first_state["state"]:
            first_parameters = first_state["state"][parameter_id]
            second_parameters = second_state["state"][parameter_id]

            self.assertEqual(
                first_parameters.keys(),
                second_parameters.keys(),
            )

            for key in first_parameters:
                first_value = first_parameters[key]
                second_value = second_parameters[key]

                if isinstance(first_value, torch.Tensor):
                    self.assertTrue(
                        torch.equal(first_value, second_value),
                        msg=f"Optimizer state differs: {key}",
                    )
                else:
                    self.assertEqual(first_value, second_value)

    def test_rng_validation_rejects_malformed_accelerator_states(self):
        original_state = capture_rng_state()

        invalid_states = (
            ("CUDA", "torch_cuda", [torch.empty(0, dtype=torch.uint8)]),
            ("CUDA dtype", "torch_cuda", [torch.ones(4, dtype=torch.int64)]),
            (
                "CUDA dimensions",
                "torch_cuda",
                [torch.ones(2, 2, dtype=torch.uint8)],
            ),
            ("MPS", "torch_mps", torch.empty(0, dtype=torch.uint8)),
            ("MPS dtype", "torch_mps", torch.ones(4, dtype=torch.int64)),
            (
                "MPS dimensions",
                "torch_mps",
                torch.ones(2, 2, dtype=torch.uint8),
            ),
        )

        for case, key, invalid_value in invalid_states:
            with self.subTest(case=case):
                state = dict(original_state)
                state[key] = invalid_value

                with self.assertRaisesRegex(ValueError, "RNG state"):
                    restore_rng_state(state)

    def test_rng_capture_and_restore(self):
        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)

        state = capture_rng_state()

        expected_python = random.random()
        expected_numpy = np.random.random()
        expected_torch = torch.rand(5)

        restore_rng_state(state)

        self.assertEqual(random.random(), expected_python)
        self.assertEqual(np.random.random(), expected_numpy)
        self.assertTrue(
            torch.equal(torch.rand(5), expected_torch)
        )

        if torch.backends.mps.is_available():
            expected_mps = torch.rand(5, device="mps")

            restore_rng_state(state)

            actual_mps = torch.rand(5, device="mps")

            self.assertTrue(
                torch.equal(actual_mps, expected_mps)
            )

    def test_invalid_rng_state_is_rejected(self):
        with self.assertRaises(ValueError):
            restore_rng_state({})

        state = capture_rng_state()
        state["unexpected"] = True

        with self.assertRaises(ValueError):
            restore_rng_state(state)

    def test_checkpoint_normalization_can_be_restored_before_trainer(self):
        trainer = self.make_trainer()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"
            save_checkpoint(path, trainer)

            restored = AtmosphericNormalization(
                num_channels=1,
                num_levels=1,
            )
            metadata = load_checkpoint_normalization(path, restored)

        self.assertEqual(metadata, {})
        self.assertTrue(restored.fitted.item())
        self.assertTrue(torch.equal(restored.mean, trainer.normalization.mean))
        self.assertTrue(torch.equal(restored.std, trainer.normalization.std))

    def test_checkpoint_normalization_rejects_incompatible_dimensions(self):
        trainer = self.make_trainer()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"
            save_checkpoint(path, trainer)

            incompatible = AtmosphericNormalization(
                num_channels=2,
                num_levels=1,
            )
            with self.assertRaises(RuntimeError):
                load_checkpoint_normalization(path, incompatible)

    def test_training_checkpoint_round_trip(self):
        set_seed(42)

        trainer = self.make_trainer()
        train_loader, validation_loader = self.make_loaders()

        trainer.fit(
            train_loader,
            validation_loader,
            epochs=2,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"

            save_checkpoint(
                path,
                trainer,
                train_loader,
                validation_loader,
                metadata={"experiment": "checkpoint-test"},
            )

            restored = self.make_trainer()
            restored_train, restored_validation = self.make_loaders()

            metadata = load_checkpoint(
                path,
                restored,
                restored_train,
                restored_validation,
                map_location="cpu",
            )

        self.assertEqual(
            metadata,
            {"experiment": "checkpoint-test"},
        )

        self.assertEqual(restored.completed_epochs, 2)
        self.assertEqual(restored.history, trainer.history)
        self.assertEqual(restored.best_loss, trainer.best_loss)

        self.assert_model_states_equal(
            trainer.model,
            restored.model,
        )

        self.assert_optimizer_states_equal(
            trainer.optimizer,
            restored.optimizer,
        )

        self.assertEqual(
            trainer.scheduler.state_dict(),
            restored.scheduler.state_dict(),
        )

        self.assertTrue(
            torch.equal(
                trainer.normalization.mean,
                restored.normalization.mean,
            )
        )

        self.assertTrue(
            torch.equal(
                trainer.normalization.std,
                restored.normalization.std,
            )
        )

    def test_interrupted_training_matches_uninterrupted_training(self):
        set_seed(9876)

        continuous = self.make_trainer()
        continuous_train, continuous_validation = self.make_loaders()

        continuous.fit(
            continuous_train,
            continuous_validation,
            epochs=4,
        )

        expected_history = continuous.history

        set_seed(9876)

        interrupted = self.make_trainer()
        interrupted_train, interrupted_validation = self.make_loaders()

        interrupted.fit(
            interrupted_train,
            interrupted_validation,
            epochs=2,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"

            save_checkpoint(
                path,
                interrupted,
                interrupted_train,
                interrupted_validation,
            )

            resumed = self.make_trainer()
            resumed_train, resumed_validation = self.make_loaders()

            load_checkpoint(
                path,
                resumed,
                resumed_train,
                resumed_validation,
                map_location="cpu",
            )

            resumed.fit(
                resumed_train,
                resumed_validation,
                epochs=4,
            )

        self.assertEqual(resumed.completed_epochs, 4)
        self.assertEqual(resumed.history, expected_history)

        self.assert_model_states_equal(
            continuous.model,
            resumed.model,
        )

        self.assert_optimizer_states_equal(
            continuous.optimizer,
            resumed.optimizer,
        )

        self.assertEqual(
            continuous.scheduler.state_dict(),
            resumed.scheduler.state_dict(),
        )

    def test_loader_mismatch_is_rejected_before_restoring_trainer(self):
        set_seed(123)

        trainer = self.make_trainer()
        train_loader, validation_loader = self.make_loaders()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"

            save_checkpoint(
                path,
                trainer,
                train_loader,
                validation_loader,
            )

            restored = self.make_trainer()
            original_state = {
                key: value.clone()
                for key, value in restored.model.state_dict().items()
            }

            mismatched_train = DataLoader(
                TensorDataset(self.fields, self.targets),
                batch_size=2,
                shuffle=False,
            )

            with self.assertRaisesRegex(ValueError, "generator configuration"):
                load_checkpoint(
                    path,
                    restored,
                    mismatched_train,
                    validation_loader,
                    map_location="cpu",
                )

            for key, value in restored.model.state_dict().items():
                self.assertTrue(torch.equal(value, original_state[key]))

            self.assertEqual(restored.completed_epochs, 0)

    def test_malformed_history_is_rejected_transactionally(self):
        trainer = self.make_trainer()
        train_loader, validation_loader = self.make_loaders()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malformed-history.pt"
            save_checkpoint(path, trainer, train_loader, validation_loader)

            payload = torch.load(path, weights_only=False)
            payload["training"]["completed_epochs"] = 1
            payload["training"]["history"] = [{}]
            torch.save(payload, path)

            restored = self.make_trainer()
            restored_train, restored_validation = self.make_loaders()
            original_state = {
                key: value.clone()
                for key, value in restored.model.state_dict().items()
            }

            with self.assertRaisesRegex(ValueError, "History"):
                load_checkpoint(
                    path,
                    restored,
                    restored_train,
                    restored_validation,
                    map_location="cpu",
                )

            for key, value in restored.model.state_dict().items():
                self.assertTrue(torch.equal(value, original_state[key]))

            self.assertEqual(restored.completed_epochs, 0)
            self.assertEqual(restored.history, [])

    def test_invalid_loader_generator_state_is_rejected_transactionally(self):
        trainer = self.make_trainer()
        train_loader, validation_loader = self.make_loaders()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-generator.pt"
            save_checkpoint(path, trainer, train_loader, validation_loader)

            payload = torch.load(path, weights_only=False)
            generator_key = next(iter(payload["loader_generators"]["train"]))
            payload["loader_generators"]["train"][generator_key] = torch.empty(
                0, dtype=torch.uint8
            )
            torch.save(payload, path)

            restored = self.make_trainer()
            restored_train, restored_validation = self.make_loaders()
            original_model = {
                key: value.clone()
                for key, value in restored.model.state_dict().items()
            }
            train_state = restored_train.generator.get_state().clone()
            validation_state = restored_validation.generator.get_state().clone()

            with self.assertRaisesRegex(ValueError, "generator state"):
                load_checkpoint(
                    path,
                    restored,
                    restored_train,
                    restored_validation,
                    map_location="cpu",
                )

            for key, value in restored.model.state_dict().items():
                self.assertTrue(torch.equal(value, original_model[key]))

            self.assertEqual(restored.completed_epochs, 0)
            self.assertEqual(restored.history, [])
            self.assertTrue(
                torch.equal(restored_train.generator.get_state(), train_state)
            )
            self.assertTrue(
                torch.equal(
                    restored_validation.generator.get_state(),
                    validation_state,
                )
            )

    def test_invalid_rng_state_is_rejected_transactionally(self):
        trainer = self.make_trainer()
        train_loader, validation_loader = self.make_loaders()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-rng.pt"
            save_checkpoint(path, trainer, train_loader, validation_loader)

            payload = torch.load(path, weights_only=False)
            payload["rng"]["torch_cpu"] = torch.empty(0, dtype=torch.uint8)
            torch.save(payload, path)

            restored = self.make_trainer()
            restored_train, restored_validation = self.make_loaders()
            original_model = {
                key: value.clone()
                for key, value in restored.model.state_dict().items()
            }
            train_state = restored_train.generator.get_state().clone()
            validation_state = restored_validation.generator.get_state().clone()

            python_state = random.getstate()
            numpy_state = np.random.get_state()
            torch_state = torch.get_rng_state().clone()

            with self.assertRaisesRegex(ValueError, "RNG state"):
                load_checkpoint(
                    path,
                    restored,
                    restored_train,
                    restored_validation,
                    map_location="cpu",
                )

            self.assertEqual(random.getstate(), python_state)

            current_numpy_state = np.random.get_state()
            self.assertEqual(current_numpy_state[0], numpy_state[0])
            np.testing.assert_array_equal(
                current_numpy_state[1], numpy_state[1]
            )
            self.assertEqual(current_numpy_state[2:], numpy_state[2:])
            self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

            for key, value in restored.model.state_dict().items():
                self.assertTrue(torch.equal(value, original_model[key]))

            self.assertEqual(restored.completed_epochs, 0)
            self.assertEqual(restored.history, [])
            self.assertTrue(
                torch.equal(restored_train.generator.get_state(), train_state)
            )
            self.assertTrue(
                torch.equal(
                    restored_validation.generator.get_state(),
                    validation_state,
                )
            )

    def test_training_checkpoint_loaders_reject_invalid_version_and_metadata(self):
        trainer = self.make_trainer()
        train_loader, validation_loader = self.make_loaders()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-metadata.pt"
            save_checkpoint(path, trainer, train_loader, validation_loader)

            original_payload = torch.load(path, weights_only=False)

            invalid_cases = (
                ("boolean version", "version", True, "version"),
                ("non-dictionary metadata", "metadata", [], "metadata"),
            )

            for case, field, invalid_value, message in invalid_cases:
                with self.subTest(case=case):
                    payload = dict(original_payload)
                    payload[field] = invalid_value
                    torch.save(payload, path)

                    restored = self.make_trainer()
                    restored_train, restored_validation = self.make_loaders()

                    with self.assertRaisesRegex(ValueError, message):
                        load_checkpoint(
                            path,
                            restored,
                            restored_train,
                            restored_validation,
                            map_location="cpu",
                        )

                    normalization = self.make_normalization()
                    original_mean = normalization.mean.clone()

                    with self.assertRaisesRegex(ValueError, message):
                        load_checkpoint_normalization(path, normalization)

                    self.assertTrue(
                        torch.equal(normalization.mean, original_mean)
                    )

                    self.assertEqual(restored.completed_epochs, 0)
                    self.assertEqual(restored.history, [])

    def test_invalid_best_loss_is_rejected(self):
        trainer = self.make_trainer()

        for invalid_loss in (float("-inf"), float("nan")):
            with self.subTest(best_loss=invalid_loss):
                state = trainer.training_state_dict()
                state["best_loss"] = invalid_loss

                with self.assertRaisesRegex(ValueError, "best_loss"):
                    trainer.load_training_state_dict(state)

        valid_state = trainer.training_state_dict()
        valid_state["best_loss"] = float("inf")
        trainer.load_training_state_dict(valid_state)
        self.assertEqual(trainer.best_loss, float("inf"))

    def test_inference_checkpoint_round_trip(self):
        set_seed(42)

        model = StochasticForecastModel()
        normalization = self.make_normalization()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inference.pt"

            save_inference_checkpoint(
                path,
                model,
                normalization,
                metadata={"purpose": "inference"},
            )

            restored_model = StochasticForecastModel()
            restored_normalization = AtmosphericNormalization(
                num_channels=1,
                num_levels=1,
            )

            metadata = load_inference_checkpoint(
                path,
                restored_model,
                restored_normalization,
            )

        self.assertEqual(metadata, {"purpose": "inference"})

        self.assert_model_states_equal(model, restored_model)

        self.assertTrue(
            torch.equal(
                normalization.mean,
                restored_normalization.mean,
            )
        )

        self.assertTrue(
            torch.equal(
                normalization.std,
                restored_normalization.std,
            )
        )

        model.eval()
        restored_model.eval()

        with torch.no_grad():
            expected = model(
                self.fields,
                self.pressure,
                self.latitude,
                self.longitude,
            )

            actual = restored_model(
                self.fields,
                self.pressure,
                self.latitude,
                self.longitude,
            )

        self.assertTrue(torch.equal(expected, actual))

    def test_inference_loader_rejects_boolean_checkpoint_version(self):
        model = StochasticForecastModel()
        normalization = self.make_normalization()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"
            save_inference_checkpoint(path, model, normalization)

            payload = torch.load(path, weights_only=False)
            payload["version"] = True
            torch.save(payload, path)

            with self.assertRaisesRegex(ValueError, "checkpoint version"):
                load_inference_checkpoint(path, model, normalization)

    def test_inference_loader_rejects_non_dictionary_metadata(self):
        model = StochasticForecastModel()
        normalization = self.make_normalization()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"
            save_inference_checkpoint(path, model, normalization)

            payload = torch.load(path, weights_only=False)
            payload["metadata"] = []
            torch.save(payload, path)

            with self.assertRaisesRegex(ValueError, "metadata"):
                load_inference_checkpoint(path, model, normalization)

    def test_unfitted_normalization_cannot_be_saved(self):
        trainer = self.make_trainer()

        trainer.normalization = AtmosphericNormalization(
            num_channels=1,
            num_levels=1,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"

            with self.assertRaises(ValueError):
                save_checkpoint(path, trainer)

            self.assertFalse(path.exists())

    def test_inference_checkpoint_rejects_unfitted_normalization(self):
        model = StochasticForecastModel()
        normalization = AtmosphericNormalization(
            num_channels=1,
            num_levels=1,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pt"

            with self.assertRaises(ValueError):
                save_inference_checkpoint(
                    path,
                    model,
                    normalization,
                )

            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
