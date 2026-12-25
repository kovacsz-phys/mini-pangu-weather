"""Tests for model and experiment configuration."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from mini_pangu.config import ModelConfig, TrainingConfig, ExperimentConfig
from mini_pangu.forecast_model_3d import MiniPanguForecastModel3D


class TestModelConfig(unittest.TestCase):
    def test_default_configuration(self):
        config = ModelConfig()
        self.assertEqual(config.embedding_dim, 48)
        self.assertEqual(config.patch_size, (1, 4, 4))
        self.assertEqual(config.forecast_horizon_hours, 6)

    def test_list_dimensions_are_normalized_to_tuples(self):
        config = ModelConfig(patch_size=[1, 2, 2], window_size=[2, 4, 4])
        self.assertEqual(config.patch_size, (1, 2, 2))
        self.assertEqual(config.window_size, (2, 4, 4))

    def test_invalid_positive_integer_is_rejected(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ModelConfig(depth=value)

    def test_invalid_patch_size_is_rejected(self):
        for value in ((1, 4), (1, 4, 0), (1, True, 4)):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ModelConfig(patch_size=value)

    def test_embedding_dimension_must_divide_by_heads(self):
        with self.assertRaises(ValueError):
            ModelConfig(embedding_dim=48, num_heads=5)

    def test_invalid_dropout_is_rejected(self):
        for value in (-0.1, 1.0, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ModelConfig(dropout=value)

    def test_invalid_boolean_is_rejected(self):
        with self.assertRaises(TypeError):
            ModelConfig(alternate_shift=1)

    def test_build_model_uses_configuration(self):
        config = ModelConfig(
            embedding_dim=32,
            num_heads=4,
            depth=2,
            forecast_horizon_hours=3,
        )
        model = config.build_model()
        self.assertIsInstance(model, MiniPanguForecastModel3D)
        self.assertEqual(model.embedding_dim, 32)
        self.assertEqual(model.forecast_horizon_hours, 3)


class TestTrainingConfig(unittest.TestCase):
    def test_default_configuration(self):
        config = TrainingConfig()
        self.assertEqual(config.epochs, 10)
        self.assertEqual(config.batch_size, 2)
        self.assertEqual(config.device, "auto")
        self.assertIsNone(config.trainer_device)

    def test_explicit_device_is_preserved(self):
        self.assertEqual(TrainingConfig(device="cpu").trainer_device, "cpu")

    def test_invalid_epochs_and_batch_size_are_rejected(self):
        for field in ("epochs", "batch_size"):
            for value in (0, -1, True, 1.5):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        TrainingConfig(**{field: value})

    def test_invalid_learning_rate_is_rejected(self):
        for value in (0, -0.1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TrainingConfig(learning_rate=value)

    def test_invalid_weight_decay_is_rejected(self):
        with self.assertRaises(ValueError):
            TrainingConfig(weight_decay=-1.0)

    def test_invalid_device_is_rejected(self):
        with self.assertRaises(ValueError):
            TrainingConfig(device="tpu")

    def test_optimizer_factory(self):
        model = torch.nn.Linear(2, 1)
        config = TrainingConfig(learning_rate=0.002, weight_decay=0.01)
        optimizer = config.build_optimizer(model)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.002)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.01)


class TestExperimentConfig(unittest.TestCase):
    def test_json_round_trip(self):
        config = ExperimentConfig(
            model=ModelConfig(depth=2, patch_size=(1, 2, 2)),
            training=TrainingConfig(epochs=5, batch_size=3, device="cpu"),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config.save_json(path)
            restored = ExperimentConfig.load_json(path)

        self.assertEqual(restored, config)

    def test_to_dict_is_json_serializable(self):
        config = ExperimentConfig()
        encoded = json.dumps(config.to_dict(), allow_nan=False)
        self.assertIsInstance(encoded, str)

    def test_unknown_top_level_key_is_rejected(self):
        with self.assertRaises(ValueError):
            ExperimentConfig.from_dict(
                {"model": {}, "training": {}, "extra": 1}
            )

    def test_missing_model_field_is_rejected(self):
        payload = ExperimentConfig().to_dict()
        del payload["model"]["depth"]
        with self.assertRaises(ValueError):
            ExperimentConfig.from_dict(payload)

    def test_invalid_json_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{"invalid": true}', encoding="utf-8")
            with self.assertRaises(ValueError):
                ExperimentConfig.load_json(path)


if __name__ == "__main__":
    unittest.main()
