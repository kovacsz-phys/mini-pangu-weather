"""Tests for filesystem-based experiment management."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from mini_pangu.config import ExperimentConfig, ModelConfig, TrainingConfig
from mini_pangu.experiment import ExperimentManager


class TestExperimentManager(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.config = ExperimentConfig(
            model=ModelConfig(depth=2),
            training=TrainingConfig(epochs=3, device="cpu"),
        )

    def make_manager(self, name="baseline", metadata=None):
        return ExperimentManager(
            root=self.root,
            name=name,
            config=self.config,
            metadata=metadata,
        )

    def test_creates_experiment_files(self):
        manager = self.make_manager(metadata={"dataset": "synthetic"})
        self.assertTrue(manager.directory.is_dir())
        self.assertTrue(manager.config_path.is_file())
        self.assertTrue(manager.metadata_path.is_file())
        self.assertTrue(manager.metrics_path.is_file())
        self.assertFalse(manager.summary_path.exists())
        self.assertEqual(
            json.loads(manager.config_path.read_text())["model"]["depth"],
            2,
        )
        metadata = json.loads(manager.metadata_path.read_text())
        self.assertEqual(metadata["metadata"]["dataset"], "synthetic")

    def test_experiment_directories_are_unique(self):
        first = self.make_manager()
        second = self.make_manager()
        self.assertNotEqual(first.directory, second.directory)

    def test_invalid_experiment_name_is_rejected(self):
        for name in ("", "../escape", "a/b", ".hidden", "a b"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.make_manager(name=name)

    def test_metadata_must_be_json_compatible(self):
        with self.assertRaises(ValueError):
            self.make_manager(metadata={"bad": object()})

    def test_appends_epoch_metrics(self):
        manager = self.make_manager()
        manager.log_epoch(
            {
                "epoch": 1,
                "train_loss": 1.2,
                "validation_loss": 1.1,
                "learning_rate": 0.001,
            }
        )
        manager.log_epoch(
            {
                "epoch": 2,
                "train_loss": 0.9,
                "validation_loss": 0.8,
                "learning_rate": 0.001,
            }
        )

        lines = manager.metrics_path.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["epoch"], 1)
        self.assertEqual(json.loads(lines[1])["validation_loss"], 0.8)

    def test_epoch_sequence_must_be_contiguous(self):
        manager = self.make_manager()
        with self.assertRaises(ValueError):
            manager.log_epoch({"epoch": 2, "validation_loss": 1.0})

    def test_invalid_epoch_is_rejected(self):
        manager = self.make_manager()
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    manager.log_epoch({"epoch": value})

    def test_non_finite_metric_is_rejected(self):
        manager = self.make_manager()
        with self.assertRaises(ValueError):
            manager.log_epoch(
                {"epoch": 1, "validation_loss": float("nan")}
            )
        self.assertEqual(manager.metrics_path.read_text(), "")

    def test_history_can_be_logged_after_resume(self):
        manager = self.make_manager()
        history = [
            {"epoch": 1, "validation_loss": 1.0},
            {"epoch": 2, "validation_loss": 0.8},
            {"epoch": 3, "validation_loss": 0.7},
        ]
        manager.log_history(history, start_epoch=1)
        records = [
            json.loads(line)
            for line in manager.metrics_path.read_text().splitlines()
        ]
        self.assertEqual([record["epoch"] for record in records], [2, 3])

    def test_invalid_later_history_record_does_not_partially_write(self):
        manager = self.make_manager()
        history = [
            {"epoch": 1, "validation_loss": 1.0},
            {"epoch": 2, "validation_loss": float("nan")},
        ]

        with self.assertRaises(ValueError):
            manager.log_history(history)

        self.assertEqual(manager.metrics_path.read_text(), "")
        self.assertEqual(manager._last_epoch, 0)

    def test_non_contiguous_history_does_not_partially_write(self):
        manager = self.make_manager()
        history = [
            {"epoch": 1, "validation_loss": 1.0},
            {"epoch": 3, "validation_loss": 0.7},
        ]

        with self.assertRaises(ValueError):
            manager.log_history(history)

        self.assertEqual(manager.metrics_path.read_text(), "")
        self.assertEqual(manager._last_epoch, 0)

    def test_reopen_restores_existing_experiment_and_epoch(self):
        manager = self.make_manager()
        manager.log_epoch({"epoch": 1, "validation_loss": 1.0})
        manager.log_epoch({"epoch": 2, "validation_loss": 0.8})

        reopened = ExperimentManager.reopen(manager.directory, self.config)

        self.assertEqual(reopened.directory, manager.directory)
        self.assertEqual(reopened._last_epoch, 2)
        self.assertEqual(reopened.name, manager.name)
        self.assertEqual(reopened.config.to_dict(), self.config.to_dict())

        reopened.log_history(
            [
                {"epoch": 1, "validation_loss": 1.0},
                {"epoch": 2, "validation_loss": 0.8},
                {"epoch": 3, "validation_loss": 0.7},
            ],
            start_epoch=2,
        )

        records = [
            json.loads(line)
            for line in reopened.metrics_path.read_text().splitlines()
        ]
        self.assertEqual([item["epoch"] for item in records], [1, 2, 3])

    def test_reopen_discards_incomplete_final_metric_record(self):
        manager = self.make_manager()
        manager.log_epoch({"epoch": 1, "validation_loss": 1.0})
        complete_log = manager.metrics_path.read_bytes()
        with manager.metrics_path.open("ab") as stream:
            stream.write(b'{"epoch": 2, "validation_loss":')

        reopened = ExperimentManager.reopen(manager.directory, self.config)

        self.assertEqual(reopened._last_epoch, 1)
        self.assertEqual(manager.metrics_path.read_bytes(), complete_log)

    def test_reopen_restores_missing_newline_on_complete_final_record(self):
        manager = self.make_manager()
        manager.log_epoch({"epoch": 1, "validation_loss": 1.0})
        manager.metrics_path.write_bytes(
            manager.metrics_path.read_bytes().rstrip(b"\n")
        )

        reopened = ExperimentManager.reopen(manager.directory, self.config)

        self.assertEqual(reopened._last_epoch, 1)
        self.assertTrue(manager.metrics_path.read_bytes().endswith(b"\n"))

    def test_reopen_rejects_configuration_mismatch(self):
        manager = self.make_manager()
        other_config = ExperimentConfig(
            model=ModelConfig(depth=3),
            training=TrainingConfig(epochs=3, device="cpu"),
        )
        with self.assertRaisesRegex(ValueError, "configuration"):
            ExperimentManager.reopen(manager.directory, other_config)

    def test_reopen_rejects_finalized_experiment(self):
        manager = self.make_manager()
        from types import SimpleNamespace
        manager.finalize(
            SimpleNamespace(
                history=[],
                completed_epochs=0,
                best_loss=float("inf"),
                stopped=False,
            ),
            elapsed_seconds=0,
        )
        with self.assertRaisesRegex(RuntimeError, "finalized"):
            ExperimentManager.reopen(manager.directory, self.config)

    def test_reopen_rejects_non_contiguous_metric_log(self):
        manager = self.make_manager()
        manager.metrics_path.write_text(
            '{"epoch": 1, "validation_loss": 1.0}\n'
            '{"epoch": 3, "validation_loss": 0.7}\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "metric log"):
            ExperimentManager.reopen(manager.directory, self.config)

    def test_finalize_writes_summary(self):
        manager = self.make_manager()
        history = [
            {
                "epoch": 1,
                "train_loss": 1.2,
                "validation_loss": 1.1,
                "validation_mse": 1.1,
                "validation_mae": 0.8,
                "learning_rate": 0.001,
            },
            {
                "epoch": 2,
                "train_loss": 0.9,
                "validation_loss": 0.7,
                "validation_mse": 0.7,
                "validation_mae": 0.6,
                "learning_rate": 0.001,
            },
        ]
        trainer = SimpleNamespace(
            history=history,
            completed_epochs=2,
            best_loss=0.7,
            stopped=False,
        )

        summary = manager.finalize(trainer, elapsed_seconds=12.5)

        self.assertEqual(summary["completed_epochs"], 2)
        self.assertEqual(summary["best_validation_loss"], 0.7)
        self.assertEqual(summary["final_metrics"]["epoch"], 2)
        self.assertEqual(summary["elapsed_seconds"], 12.5)
        self.assertTrue(manager.summary_path.is_file())

        stored = json.loads(manager.summary_path.read_text())
        self.assertEqual(stored, summary)

    def test_finalize_supports_empty_history(self):
        manager = self.make_manager()
        trainer = SimpleNamespace(
            history=[],
            completed_epochs=0,
            best_loss=float("inf"),
            stopped=False,
        )
        summary = manager.finalize(trainer, elapsed_seconds=0)
        self.assertIsNone(summary["best_validation_loss"])
        self.assertIsNone(summary["final_metrics"])

    def test_finalize_rejects_inconsistent_history(self):
        manager = self.make_manager()
        trainer = SimpleNamespace(
            history=[{"epoch": 1}],
            completed_epochs=2,
            best_loss=1.0,
            stopped=False,
        )
        with self.assertRaises(ValueError):
            manager.finalize(trainer)

    def test_cannot_log_after_finalization(self):
        manager = self.make_manager()
        trainer = SimpleNamespace(
            history=[],
            completed_epochs=0,
            best_loss=float("inf"),
            stopped=False,
        )
        manager.finalize(trainer, elapsed_seconds=0)
        with self.assertRaises(RuntimeError):
            manager.log_epoch({"epoch": 1})

    def test_cannot_finalize_twice(self):
        manager = self.make_manager()
        trainer = SimpleNamespace(
            history=[],
            completed_epochs=0,
            best_loss=float("inf"),
            stopped=False,
        )
        manager.finalize(trainer, elapsed_seconds=0)
        with self.assertRaises(RuntimeError):
            manager.finalize(trainer, elapsed_seconds=0)


if __name__ == "__main__":
    unittest.main()
