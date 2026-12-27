"""Filesystem-based experiment tracking for miniature Pangu training."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
from uuid import uuid4

from .config import ExperimentConfig


def _json_safe(value: Any, name: str) -> Any:
    try:
        encoded = json.dumps(value, allow_nan=False)
        return json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain finite JSON-compatible values") from error


def _atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            text=True,
        )
        temporary_path = Path(temporary_name)

        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class ExperimentManager:
    """Create and manage one experiment directory.

    The manager is deliberately separate from ForecastTrainer. Call
    log_epoch() with records returned by trainer.fit(), then call
    finalize() when the run finishes.
    """

    def __init__(
        self,
        root: str | Path,
        name: str,
        config: ExperimentConfig,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", name
        ):
            raise ValueError(
                "name must be 1-80 safe characters: letters, digits, dot, "
                "underscore, or hyphen"
            )

        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary or None")

        safe_metadata = _json_safe(metadata or {}, "metadata")
        self.config = config
        self.name = name
        self.started_at = datetime.now(timezone.utc)
        self._start_time = time.perf_counter()
        self._last_epoch = 0
        self._finalized = False

        root_path = Path(root).expanduser()
        root_path.mkdir(parents=True, exist_ok=True)

        timestamp = self.started_at.strftime("%Y%m%dT%H%M%S.%fZ")
        while True:
            directory = root_path / f"{name}_{timestamp}_{uuid4().hex[:8]}"
            try:
                directory.mkdir()
                break
            except FileExistsError:
                continue

        self.directory = directory
        self.config_path = directory / "config.json"
        self.metadata_path = directory / "metadata.json"
        self.metrics_path = directory / "metrics.jsonl"
        self.summary_path = directory / "summary.json"
        self.checkpoint_path = directory / "latest.pt"

        self.config.save_json(self.config_path)

        _atomic_json_save(
            {
                "name": name,
                "created_at": self.started_at.isoformat(),
                "metadata": safe_metadata,
            },
            self.metadata_path,
        )

        self.metrics_path.touch(exist_ok=False)

    @classmethod
    def reopen(
        cls,
        directory: str | Path,
        config: ExperimentConfig,
    ) -> "ExperimentManager":
        """Reopen an unfinished experiment directory for checkpoint resumption."""
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")

        directory = Path(directory).expanduser().absolute()
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Experiment directory does not exist: {directory}"
            )

        manager = cls.__new__(cls)
        manager.directory = directory
        manager.config_path = directory / "config.json"
        manager.metadata_path = directory / "metadata.json"
        manager.metrics_path = directory / "metrics.jsonl"
        manager.summary_path = directory / "summary.json"
        manager.checkpoint_path = directory / "latest.pt"

        required_files = (
            manager.config_path,
            manager.metadata_path,
            manager.metrics_path,
        )
        missing = [str(item) for item in required_files if not item.is_file()]
        if missing:
            raise FileNotFoundError(
                "Experiment is missing required files: " + ", ".join(missing)
            )

        if manager.summary_path.exists():
            raise RuntimeError("Cannot resume a finalized experiment")

        saved_config = ExperimentConfig.load_json(manager.config_path)
        if saved_config.to_dict() != config.to_dict():
            raise ValueError("Experiment configuration does not match")

        try:
            stored_metadata = json.loads(
                manager.metadata_path.read_text(encoding="utf-8")
            )
            if not isinstance(stored_metadata, dict):
                raise ValueError
            name = stored_metadata["name"]
            created_at = stored_metadata["created_at"]
            datetime.fromisoformat(created_at)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Experiment metadata is invalid") from error

        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", name
        ):
            raise ValueError("Experiment metadata contains an invalid name")

        manager.name = name
        manager.config = config
        manager.started_at = datetime.fromisoformat(created_at)
        manager._start_time = time.perf_counter()
        manager._finalized = False
        manager._last_epoch = 0

        # Recover only an incomplete, unterminated final JSONL record.
        try:
            metric_data = manager.metrics_path.read_bytes()
            if metric_data and not metric_data.endswith(b"\n"):
                final_line_start = metric_data.rfind(b"\n") + 1
                final_fragment = metric_data[final_line_start:]
                try:
                    json.loads(final_fragment.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    with manager.metrics_path.open("r+b") as stream:
                        stream.truncate(final_line_start)
                        stream.flush()
                        os.fsync(stream.fileno())
                else:
                    with manager.metrics_path.open("ab") as stream:
                        stream.write(b"\n")
                        stream.flush()
                        os.fsync(stream.fileno())

            with manager.metrics_path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        raise ValueError(
                            f"Metric log contains an empty line at {line_number}"
                        )
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError
                    record = _json_safe(record, "metrics")
                    epoch = record.get("epoch")
                    expected = manager._last_epoch + 1
                    if (
                        not isinstance(epoch, int)
                        or isinstance(epoch, bool)
                        or epoch != expected
                    ):
                        raise ValueError(
                            f"Metric log must contain contiguous epochs; "
                            f"expected {expected} at line {line_number}"
                        )
                    manager._last_epoch = epoch
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            raise ValueError("Experiment metric log is invalid") from error

        return manager

    def log_epoch(self, metrics: dict[str, Any]) -> None:
        """Append one completed epoch record to the JSONL metric log."""
        if self._finalized:
            raise RuntimeError("Cannot log metrics after finalization")

        if not isinstance(metrics, dict):
            raise TypeError("metrics must be a dictionary")

        if "epoch" not in metrics:
            raise ValueError("metrics must contain an epoch field")

        epoch = metrics["epoch"]
        if (
            not isinstance(epoch, int)
            or isinstance(epoch, bool)
            or epoch <= 0
        ):
            raise ValueError("epoch must be a positive integer")

        if epoch != self._last_epoch + 1:
            raise ValueError(
                f"Expected epoch {self._last_epoch + 1}, received {epoch}"
            )

        record = _json_safe(metrics, "metrics")
        with self.metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

        self._last_epoch = epoch

    def log_history(
        self,
        history: list[dict[str, Any]],
        start_epoch: int = 0,
    ) -> None:
        """Append validated history records after the last logged epoch.

        For a resumed run, start_epoch identifies the last epoch completed
        before this history segment.
        """
        if self._finalized:
            raise RuntimeError("Cannot log metrics after finalization")
        if not isinstance(history, list):
            raise TypeError("history must be a list")
        if (
            not isinstance(start_epoch, int)
            or isinstance(start_epoch, bool)
            or start_epoch < 0
        ):
            raise ValueError("start_epoch must be a non-negative integer")

        if self._last_epoch == 0:
            if self.metrics_path.stat().st_size != 0:
                raise RuntimeError("Metric log and epoch tracker are inconsistent")
            expected_start = start_epoch
        else:
            if start_epoch != self._last_epoch:
                raise ValueError(
                    f"start_epoch ({start_epoch}) does not match the "
                    f"last logged epoch ({self._last_epoch})"
                )
            expected_start = self._last_epoch

        # Validate every record before changing state or writing anything.
        validated_records = []
        for record in history:
            if not isinstance(record, dict):
                raise TypeError("every history entry must be a dictionary")

            epoch = record.get("epoch")
            if (
                not isinstance(epoch, int)
                or isinstance(epoch, bool)
                or epoch <= 0
            ):
                raise ValueError(
                    "every history entry must have a positive integer epoch"
                )

            safe_record = _json_safe(record, "history record")
            validated_records.append((epoch, safe_record))

        new_records = [
            (epoch, record)
            for epoch, record in validated_records
            if epoch > start_epoch
        ]

        expected_epoch = expected_start + 1
        for epoch, _ in new_records:
            if epoch != expected_epoch:
                raise ValueError(
                    f"Expected epoch {expected_epoch} in history, received {epoch}"
                )
            expected_epoch += 1

        # Only update the tracker after the entire batch has passed validation.
        if self._last_epoch == 0:
            self._last_epoch = start_epoch

        for _, record in new_records:
            self.log_epoch(record)

    def finalize(
        self,
        trainer,
        elapsed_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Write and return a summary of the completed training run."""
        if self._finalized:
            raise RuntimeError("Experiment has already been finalized")

        if elapsed_seconds is None:
            elapsed_seconds = time.perf_counter() - self._start_time

        if (
            not isinstance(elapsed_seconds, (int, float))
            or isinstance(elapsed_seconds, bool)
            or not math.isfinite(float(elapsed_seconds))
            or elapsed_seconds < 0
        ):
            raise ValueError("elapsed_seconds must be finite and non-negative")

        history = getattr(trainer, "history", None)
        completed_epochs = getattr(trainer, "completed_epochs", None)
        best_loss = getattr(trainer, "best_loss", None)
        stopped = getattr(trainer, "stopped", None)

        if not isinstance(history, list):
            raise TypeError("trainer must expose a history list")
        if (
            not isinstance(completed_epochs, int)
            or isinstance(completed_epochs, bool)
            or completed_epochs < 0
        ):
            raise ValueError("trainer completed_epochs is invalid")
        if len(history) != completed_epochs:
            raise ValueError("trainer history length does not match completed_epochs")

        final_metrics = history[-1] if history else None
        validation_losses = [
            record["validation_loss"]
            for record in history
            if isinstance(record, dict)
            and isinstance(record.get("validation_loss"), (int, float))
            and math.isfinite(float(record["validation_loss"]))
        ]

        summary = {
            "name": self.name,
            "created_at": self.started_at.isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "completed_epochs": completed_epochs,
            "best_validation_loss": (
                min(validation_losses) if validation_losses else None
            ),
            "trainer_best_loss": (
                float(best_loss)
                if isinstance(best_loss, (int, float))
                and math.isfinite(float(best_loss))
                else None
            ),
            "final_metrics": final_metrics,
            "elapsed_seconds": float(elapsed_seconds),
            "stopped_early": bool(stopped),
            "experiment_directory": str(self.directory),
        }

        summary = _json_safe(summary, "summary")
        _atomic_json_save(summary, self.summary_path)
        self._finalized = True
        return summary
