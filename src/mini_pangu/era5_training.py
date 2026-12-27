"""End-to-end orchestration for streaming ERA5 forecast experiments."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, time as datetime_time, timedelta
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader

from .checkpoint import (
    load_checkpoint,
    load_checkpoint_normalization,
    save_checkpoint,
)
from .config import ExperimentConfig
from .experiment import ExperimentManager
from .loss import LatitudeWeightedMSELoss
from .normalization import AtmosphericNormalization
from .era5_multi_loader import ERA5MultiFileLoader
from .streaming_dataset import ERA5StreamingForecastDataset
from .trainer import ForecastTrainer, set_seed


def _validate_request_schemas(train_requests, validation_requests) -> None:
    if not train_requests:
        raise ValueError("training requests must not be empty")
    if not validation_requests:
        raise ValueError("validation requests must not be empty")

    reference = train_requests[0]
    attributes = (
        "variables",
        "pressure_levels",
        "times",
        "grid",
        "data_format",
        "download_format",
    )

    for request in (*train_requests, *validation_requests):
        for attribute in attributes:
            if getattr(request, attribute) != getattr(reference, attribute):
                raise ValueError(
                    f"training and validation ERA5 requests must use "
                    f"consistent {attribute}"
                )


def _validate_forecast_schedule(requests, horizon, split_name: str) -> None:
    timestamps = {
        datetime.combine(
            request.request_date,
            datetime_time.fromisoformat(request_time),
        )
        for request in requests
        for request_time in request.times
    }

    if not any(timestamp + horizon in timestamps for timestamp in timestamps):
        raise ValueError(
            f"{split_name} split contains no forecast pairs "
            "for the configured horizon"
        )


def _validate_coordinate_vector(name: str, values) -> torch.Tensor:
    try:
        result = torch.as_tensor(values, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a one-dimensional numeric vector") from exc

    if result.ndim != 1 or result.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector")
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def run_streaming_experiment(
    *,
    train_paths: Sequence[str | Path],
    train_requests,
    validation_paths: Sequence[str | Path],
    validation_requests,
    pressure_hpa,
    latitude_deg,
    longitude_deg,
    experiment_root: str | Path,
    experiment_name: str,
    config: ExperimentConfig,
    multi_file_loader: ERA5MultiFileLoader | None = None,
    expected_interval: timedelta | None = timedelta(hours=6),
    normalization_eps: float = 1e-6,
    metadata: dict | None = None,
    resume_from: str | Path | None = None,
) -> tuple[ExperimentManager, ForecastTrainer]:
    """Run or resume a checkpointed experiment over streamed ERA5 files.

    Fresh experiments fit normalization exclusively on the training split.
    Resumed experiments restore normalization and training state from the
    existing checkpoint without refitting it.

    A checkpoint is saved after every completed epoch, before its metrics
    record is appended. On resumption, missing metric records are recovered
    from checkpoint history.

    Streaming DataLoaders currently require num_workers=0.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")

    if config.training.num_workers != 0:
        raise ValueError(
            "ERA5 streaming currently requires training.num_workers=0"
        )

    if (
        isinstance(normalization_eps, bool)
        or not isinstance(normalization_eps, (int, float))
        or not math.isfinite(normalization_eps)
        or normalization_eps <= 0
    ):
        raise ValueError("normalization_eps must be a positive finite number")

    train_paths = tuple(train_paths)
    train_requests = tuple(train_requests)
    validation_paths = tuple(validation_paths)
    validation_requests = tuple(validation_requests)

    _validate_request_schemas(train_requests, validation_requests)

    train_dates = [request.request_date for request in train_requests]
    validation_dates = [request.request_date for request in validation_requests]
    overlap = set(train_dates).intersection(validation_dates)
    if overlap:
        dates = ", ".join(sorted(date.isoformat() for date in overlap))
        raise ValueError(
            f"training and validation splits must not overlap: {dates}"
        )

    variable_count = len(train_requests[0].variables)
    if config.model.in_channels != variable_count:
        raise ValueError(
            "model.in_channels must equal the number of requested ERA5 variables"
        )
    if config.model.out_channels != variable_count:
        raise ValueError(
            "model.out_channels must equal the number of requested ERA5 variables"
        )

    pressure = _validate_coordinate_vector("pressure_hpa", pressure_hpa)
    latitude = _validate_coordinate_vector("latitude_deg", latitude_deg)
    longitude = _validate_coordinate_vector("longitude_deg", longitude_deg)

    expected_pressure = torch.tensor(
        train_requests[0].pressure_levels, dtype=torch.float32
    )
    if pressure.shape != expected_pressure.shape or not torch.allclose(
        pressure, expected_pressure, rtol=0.0, atol=1e-4
    ):
        raise ValueError(
            "pressure_hpa must match the requested pressure levels and their order"
        )

    if not torch.all((latitude >= -90.0) & (latitude <= 90.0)):
        raise ValueError("latitude_deg values must be between -90 and 90")

    if not torch.all((longitude >= 0.0) & (longitude < 360.0)):
        raise ValueError("longitude_deg values must be within [0, 360)")

    if multi_file_loader is None:
        multi_file_loader = ERA5MultiFileLoader()

    if not callable(getattr(multi_file_loader, "iter_files", None)):
        raise TypeError("multi_file_loader must provide iter_files")

    if resume_from is None and not callable(
        getattr(multi_file_loader, "fit_normalization", None)
    ):
        raise TypeError("multi_file_loader must provide fit_normalization")

    horizon = timedelta(hours=config.model.forecast_horizon_hours)
    _validate_forecast_schedule(train_requests, horizon, "training")
    _validate_forecast_schedule(
        validation_requests,
        horizon,
        "validation",
    )

    train_dataset = ERA5StreamingForecastDataset(
        train_paths,
        train_requests,
        multi_file_loader=multi_file_loader,
        forecast_horizon=horizon,
        expected_interval=expected_interval,
    )
    validation_dataset = ERA5StreamingForecastDataset(
        validation_paths,
        validation_requests,
        multi_file_loader=multi_file_loader,
        forecast_horizon=horizon,
        expected_interval=expected_interval,
    )

    run_metadata = {
        "training_dates": sorted(date.isoformat() for date in train_dates),
        "validation_dates": sorted(date.isoformat() for date in validation_dates),
        "forecast_horizon_hours": config.model.forecast_horizon_hours,
        "expected_interval_seconds": (
            expected_interval.total_seconds()
            if expected_interval is not None
            else None
        ),
        "normalization_fit": "training_split_only",
        "normalization_eps": float(normalization_eps),
        "num_workers": 0,
        "user_metadata": metadata or {},
    }

    try:
        run_metadata = json.loads(
            json.dumps(run_metadata, allow_nan=False)
        )
    except (TypeError, ValueError) as error:
        raise ValueError("experiment metadata must be JSON-safe") from error

    if resume_from is None:
        experiment = None
        normalization = multi_file_loader.fit_normalization(
            train_paths,
            train_requests,
            expected_interval=expected_interval,
            eps=normalization_eps,
        )
        checkpoint_metadata = None
    else:
        experiment = ExperimentManager.reopen(resume_from, config)

        if not experiment.checkpoint_path.is_file():
            raise FileNotFoundError(
                "Resumable experiment is missing latest.pt checkpoint"
            )

        try:
            stored_metadata = json.loads(
                experiment.metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("Experiment metadata is invalid") from error

        if (
            not isinstance(stored_metadata, dict)
            or stored_metadata.get("metadata") != run_metadata
        ):
            raise ValueError("Experiment run metadata does not match")

        normalization = AtmosphericNormalization(
            num_channels=variable_count,
            num_levels=len(train_requests[0].pressure_levels),
            eps=normalization_eps,
        )
        checkpoint_metadata = load_checkpoint_normalization(
            experiment.checkpoint_path,
            normalization,
        )

        expected_checkpoint_metadata = {
            "experiment_directory": str(experiment.directory.absolute()),
            "config": config.to_dict(),
            "run_metadata": run_metadata,
        }
        if checkpoint_metadata != expected_checkpoint_metadata:
            raise ValueError("Checkpoint metadata does not match the experiment")

    # Fresh runs fit on training files; resumed runs use checkpoint statistics.
    if not isinstance(normalization, AtmosphericNormalization):
        raise TypeError(
            "fit_normalization must return an AtmosphericNormalization"
        )
    if not normalization.fitted:
        raise ValueError("training normalization must be fitted")
    if normalization.mean.shape != (
        variable_count,
        len(train_requests[0].pressure_levels),
    ):
        raise ValueError("normalization statistics have incompatible dimensions")

    set_seed(config.training.seed)
    model = config.model.build_model()
    optimizer = config.training.build_optimizer(model)
    loss_fn = LatitudeWeightedMSELoss(latitude)

    train_generator = torch.Generator()
    train_generator.manual_seed(config.training.seed)
    validation_generator = torch.Generator()
    validation_generator.manual_seed(config.training.seed + 1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        num_workers=0,
        shuffle=False,
        generator=train_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.training.batch_size,
        num_workers=0,
        shuffle=False,
        generator=validation_generator,
    )

    trainer = ForecastTrainer(
        model=model,
        optimizer=optimizer,
        normalization=normalization,
        loss_fn=loss_fn,
        pressure_hpa=pressure,
        latitude_deg=latitude,
        longitude_deg=longitude,
        device=config.training.trainer_device,
        patience=config.training.patience,
        min_delta=config.training.min_delta,
    )

    if resume_from is None:
        experiment = ExperimentManager(
            root=experiment_root,
            name=experiment_name,
            config=config,
            metadata=run_metadata,
        )
    else:
        restored_metadata = load_checkpoint(
            experiment.checkpoint_path,
            trainer,
            train_loader=train_loader,
            validation_loader=validation_loader,
        )
        if restored_metadata != checkpoint_metadata:
            raise ValueError("Checkpoint metadata changed during restoration")

        if trainer.completed_epochs > config.training.epochs:
            raise ValueError(
                "Checkpoint completed_epochs exceeds configured epochs"
            )

        try:
            with experiment.metrics_path.open("r", encoding="utf-8") as stream:
                logged_records = [json.loads(line) for line in stream]
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("Experiment metric log is invalid") from error

        if len(logged_records) > len(trainer.history):
            raise ValueError("Metric log is ahead of checkpoint history")

        for logged, saved in zip(logged_records, trainer.history):
            if logged != saved:
                raise ValueError(
                    "Metric log conflicts with checkpoint history"
                )

        # Recover an epoch whose checkpoint was saved before metrics logging.
        experiment.log_history(
            trainer.history,
            start_epoch=experiment._last_epoch,
        )

    started = time.perf_counter()

    while (
        trainer.completed_epochs < config.training.epochs
        and not trainer.stopped
    ):
        previous_epochs = trainer.completed_epochs
        trainer.fit(
            train_loader,
            validation_loader,
            epochs=trainer.completed_epochs + 1,
        )

        if trainer.completed_epochs == previous_epochs:
            break

        # Save first: the checkpoint contains the full trainer history.
        # This makes it possible to reconstruct metrics if logging is interrupted.
        save_checkpoint(
            experiment.checkpoint_path,
            trainer,
            train_loader=train_loader,
            validation_loader=validation_loader,
            metadata={
                "experiment_directory": str(experiment.directory.absolute()),
                "config": config.to_dict(),
                "run_metadata": run_metadata,
            },
        )

        experiment.log_epoch(trainer.history[-1])

        if trainer.stopped:
            break

    elapsed = time.perf_counter() - started
    experiment.finalize(trainer, elapsed_seconds=elapsed)

    return experiment, trainer
