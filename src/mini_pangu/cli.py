"""Command-line inference and verification for miniature Pangu forecasts."""

from __future__ import annotations

import argparse
from datetime import date, datetime
import json
import os
from pathlib import Path
import tempfile

import torch

from .era5 import (
    DEFAULT_PRESSURE_LEVELS,
    DEFAULT_TIMES,
    DEFAULT_VARIABLES,
    ERA5DailyRequest,
)
from .era5_loader import ERA5LoadedData
from .era5_multi_loader import ERA5MultiFileLoader
from .inference import load_hierarchical_checkpoints
from .verification import (
    load_forecast_artifact,
    save_forecast_artifact,
    verify_forecast,
)


def _parse_checkpoint_spec(value: str) -> tuple[int, Path]:
    try:
        horizon_text, path_text = value.split("=", 1)
        horizon = int(horizon_text)
    except (ValueError, AttributeError) as error:
        raise argparse.ArgumentTypeError(
            "Checkpoint must use HORIZON_HOURS=PATH"
        ) from error

    if horizon <= 0 or not path_text:
        raise argparse.ArgumentTypeError(
            "Checkpoint horizon and path must be valid"
        )

    return horizon, Path(path_text).expanduser()


def _parse_file_spec(value: str) -> tuple[date, Path]:
    try:
        date_text, path_text = value.split("=", 1)
        file_date = date.fromisoformat(date_text)
    except (ValueError, AttributeError) as error:
        raise argparse.ArgumentTypeError(
            "ERA5 file must use YYYY-MM-DD=PATH"
        ) from error

    if not path_text:
        raise argparse.ArgumentTypeError("ERA5 file path cannot be empty")

    return file_date, Path(path_text).expanduser()


def _parse_timestamp(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Timestamp must be ISO 8601, e.g. 2020-01-01T00:00:00"
        ) from error

    if result.tzinfo is not None and result.utcoffset() is not None:
        raise argparse.ArgumentTypeError(
            "ERA5 timestamps must be naive UTC timestamps"
        )

    return result


def _validate_file_specs(file_specs) -> list[tuple[date, Path]]:
    if not file_specs:
        raise ValueError("At least one --era5-file is required")

    entries = []
    seen_dates = set()
    seen_paths = set()

    for item in file_specs:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError("Invalid ERA5 file specification")

        file_date, path = item
        path = Path(path).expanduser()

        if not isinstance(file_date, date) or isinstance(file_date, datetime):
            raise TypeError("ERA5 file dates must be datetime.date values")

        if file_date in seen_dates:
            raise ValueError(f"Duplicate ERA5 date: {file_date}")

        resolved = path.resolve(strict=False)
        if resolved in seen_paths:
            raise ValueError(f"Duplicate ERA5 path: {path}")

        if not path.is_file():
            raise FileNotFoundError(f"ERA5 file not found: {path}")

        seen_dates.add(file_date)
        seen_paths.add(resolved)
        entries.append((file_date, path))

    return sorted(entries, key=lambda item: item[0])


def load_requested_era5(
    file_specs,
    requested_timestamps,
) -> ERA5LoadedData:
    """Load only requested timestamps while streaming daily NetCDF files."""
    entries = _validate_file_specs(file_specs)

    timestamps = tuple(requested_timestamps)
    if not timestamps:
        raise ValueError("At least one timestamp must be requested")

    if len(set(timestamps)) != len(timestamps):
        raise ValueError("Requested timestamps must be unique")

    if any(not isinstance(item, datetime) for item in timestamps):
        raise TypeError("Requested timestamps must be datetime objects")

    if any(
        item.tzinfo is not None and item.utcoffset() is not None
        for item in timestamps
    ):
        raise ValueError("Requested timestamps must be naive UTC")

    requested = set(timestamps)
    selected = {}

    paths = [path for _, path in entries]
    requests = [
        ERA5DailyRequest(
            request_date=file_date,
            variables=DEFAULT_VARIABLES,
            pressure_levels=DEFAULT_PRESSURE_LEVELS,
            times=DEFAULT_TIMES,
            grid=(2.0, 2.0),
        )
        for file_date, _ in entries
    ]

    reference = None
    loader = ERA5MultiFileLoader()

    # Missing calendar days are permitted here. Every supplied daily file
    # is still validated internally and against the other files.
    for daily in loader.iter_files(
        paths,
        requests,
        expected_interval=None,
    ):
        if reference is None:
            reference = (
                daily.pressure_levels,
                daily.latitude.copy(),
                daily.longitude.copy(),
            )

        for index, timestamp in enumerate(daily.timestamps):
            if timestamp in requested:
                if timestamp in selected:
                    raise ValueError(
                        f"Duplicate observation timestamp: {timestamp}"
                    )
                selected[timestamp] = daily.fields[index].detach().cpu()

    missing = [item for item in timestamps if item not in selected]
    if missing:
        formatted = ", ".join(item.isoformat() for item in missing)
        raise ValueError(f"ERA5 files are missing requested timestamps: {formatted}")

    if reference is None:
        raise ValueError("No ERA5 data was loaded")

    return ERA5LoadedData(
        fields=torch.stack([selected[item] for item in timestamps]),
        timestamps=timestamps,
        pressure_levels=reference[0],
        latitude=reference[1],
        longitude=reference[2],
    )


def _check_checkpoint_grid(bundle, data: ERA5LoadedData) -> None:
    pressure = torch.tensor(data.pressure_levels, dtype=torch.float32)
    latitude = torch.as_tensor(data.latitude, dtype=torch.float32)
    longitude = torch.as_tensor(data.longitude, dtype=torch.float32)

    if not torch.equal(pressure, bundle.pressure_hpa.cpu()):
        raise ValueError("ERA5 pressure levels do not match checkpoint coordinates")

    if not torch.equal(latitude, bundle.latitude_deg.cpu()):
        raise ValueError("ERA5 latitude coordinates do not match checkpoint coordinates")

    if not torch.equal(longitude, bundle.longitude_deg.cpu()):
        raise ValueError("ERA5 longitude coordinates do not match checkpoint coordinates")


def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")

    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")

    return device


def run_forecast(
    checkpoints,
    file_specs,
    initial_timestamp: datetime,
    forecast_hours: int,
    output_path: str | Path,
    device: str = "auto",
) -> Path:
    """Generate and save a hierarchical forecast from ERA5 initial conditions."""
    if not isinstance(forecast_hours, int) or isinstance(forecast_hours, bool):
        raise TypeError("forecast_hours must be an integer")

    if forecast_hours <= 0:
        raise ValueError("forecast_hours must be positive")

    if not isinstance(initial_timestamp, datetime):
        raise TypeError("initial_timestamp must be a datetime")

    if initial_timestamp.tzinfo is not None and initial_timestamp.utcoffset() is not None:
        raise ValueError("initial_timestamp must be a naive UTC datetime")

    checkpoint_map = {}
    for horizon, path in checkpoints:
        if horizon in checkpoint_map:
            raise ValueError(f"Duplicate checkpoint horizon: {horizon}")
        checkpoint_map[horizon] = path

    if not checkpoint_map:
        raise ValueError("At least one checkpoint is required")

    target_device = _resolve_device(device)

    bundle = load_hierarchical_checkpoints(
        checkpoint_map,
        device=target_device,
    )

    data = load_requested_era5(
        file_specs,
        (initial_timestamp,),
    )

    _check_checkpoint_grid(bundle, data)

    initial_state = data.fields[0].unsqueeze(0)

    result = bundle.forecast(
        initial_state,
        forecast_hours=forecast_hours,
    )

    output_path = Path(output_path).expanduser()

    save_forecast_artifact(
        path=output_path,
        forecast=result,
        initial_timestamp=initial_timestamp,
        pressure_hpa=bundle.pressure_hpa,
        latitude_deg=bundle.latitude_deg,
        longitude_deg=bundle.longitude_deg,
        metadata={
            "model_horizons_hours": sorted(bundle.models),
            "forecast_device": target_device,
            "checkpoint_paths": {
                str(horizon): str(path)
                for horizon, path in checkpoint_map.items()
            },
            "source": "ERA5 NetCDF",
        },
    )

    return output_path


def _write_verification_report(path: str | Path, verification) -> Path:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "lead_times_hours": list(verification.lead_times_hours),
        "valid_times": [
            item.isoformat() for item in verification.valid_times
        ],
        "rmse": verification.rmse.detach().cpu().tolist(),
        "mae": verification.mae.detach().cpu().tolist(),
        "metric_dimensions": ["lead_time", "channel", "pressure_level"],
    }

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary_path, destination)
        temporary_path = None

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return destination


def run_verification(
    artifact_path: str | Path,
    file_specs,
    output_path: str | Path,
) -> Path:
    """Verify a saved forecast against exact ERA5 valid-time observations."""
    artifact = load_forecast_artifact(artifact_path)

    data = load_requested_era5(
        file_specs,
        artifact.valid_times,
    )

    pressure = torch.tensor(data.pressure_levels, dtype=torch.float32)
    latitude = torch.as_tensor(data.latitude, dtype=torch.float32)
    longitude = torch.as_tensor(data.longitude, dtype=torch.float32)

    verification = verify_forecast(
        artifact=artifact,
        observations=data.fields.unsqueeze(1),
        observation_timestamps=data.timestamps,
        latitude_deg=latitude,
        pressure_hpa=pressure,
        longitude_deg=longitude,
    )

    return _write_verification_report(output_path, verification)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-pangu",
        description="Miniature Pangu-Weather inference and verification",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    forecast_parser = subparsers.add_parser(
        "forecast",
        help="Generate and save a hierarchical forecast",
    )
    forecast_parser.add_argument(
        "--checkpoint",
        action="append",
        type=_parse_checkpoint_spec,
        required=True,
        metavar="HOURS=PATH",
    )
    forecast_parser.add_argument(
        "--era5-file",
        action="append",
        type=_parse_file_spec,
        required=True,
        metavar="DATE=PATH",
    )
    forecast_parser.add_argument(
        "--initial-time",
        type=_parse_timestamp,
        required=True,
    )
    forecast_parser.add_argument(
        "--forecast-hours",
        type=int,
        required=True,
    )
    forecast_parser.add_argument("--output", required=True)
    forecast_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )

    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify a saved forecast against ERA5 observations",
    )
    verify_parser.add_argument("--artifact", required=True)
    verify_parser.add_argument(
        "--era5-file",
        action="append",
        type=_parse_file_spec,
        required=True,
        metavar="DATE=PATH",
    )
    verify_parser.add_argument("--output", required=True)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "forecast":
            output = run_forecast(
                checkpoints=args.checkpoint,
                file_specs=args.era5_file,
                initial_timestamp=args.initial_time,
                forecast_hours=args.forecast_hours,
                output_path=args.output,
                device=args.device,
            )
        else:
            output = run_verification(
                artifact_path=args.artifact,
                file_specs=args.era5_file,
                output_path=args.output,
            )

    except (ValueError, TypeError, RuntimeError, FileNotFoundError) as error:
        parser.exit(2, f"mini-pangu: error: {error}\n")

    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
