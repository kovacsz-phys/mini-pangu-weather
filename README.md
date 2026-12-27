# Mini Pangu Weather

A miniature Pangu-Weather-inspired atmospheric forecasting project implemented in PyTorch.

The project includes a 3D transformer-based forecasting architecture, ERA5 data loading and streaming, model training, checkpoint management, hierarchical autoregressive inference, and forecast verification.

## Features

- 3D patch embedding and hierarchical transformer components.
- Earth-specific relative position bias and 3D window attention.
- Atmospheric normalization and latitude-weighted loss.
- ERA5 NetCDF loading, multi-file loading, and streaming datasets.
- Training and experiment management.
- Autoregressive and hierarchical forecasting.
- Training and inference checkpoint management.
- Forecast artifact storage and verification using RMSE and MAE.
- ERA5 retrieval through the Copernicus Climate Data Store (CDS).
- An alternative public ERA5 data source through Google's ARCO archive.

## Requirements and installation

- Python 3.13 or newer.
- PyTorch, NumPy, and netCDF4 (core package dependencies).

Install PyTorch using the instructions appropriate for your operating system and hardware:

https://pytorch.org/get-started/locally/

Install the package from the repository root:

    python3 -m pip install -e .

Optional dependencies:

    python3 -m pip install -e ".[dev]"
    python3 -m pip install -e ".[cds]"
    python3 -m pip install -e ".[arco]"

To install all optional dependencies:

    python3 -m pip install -e ".[dev,cds,arco]"

The development extra includes xarray for offline tests. The ARCO extra also installs Zarr and Google Cloud Storage support.

## ARCO ERA5 data source

The project supports retrieving ERA5 pressure-level data from Google's public ARCO Zarr archive.

Unlike the CDS retrieval route, the public ARCO archive can be accessed anonymously and does not require a Copernicus account.

### Install ARCO dependencies

Install the ARCO extra from the repository root:

    python3 -m pip install -e ".[arco]"

This extra provides xarray for data selection, Zarr for archive access, and gcsfs for Google Cloud Storage. The ARCO dependencies are imported lazily. The core package dependency netCDF4 is used to write NetCDF output files.

### Basic usage

The data source is available through the package API:
```python
from datetime import date
from pathlib import Path

from mini_pangu import ARCOERA5DataSource, ERA5RequestConfig

config = ERA5RequestConfig(
    start_date=date(2020, 1, 1),
    end_date=date(2020, 1, 1),
)

request = next(config.daily_requests())

destination = (
    Path("data/era5")
    / f"era5-{request.request_date.isoformat()}.nc"
)

def report_progress(completed, total, message):
    print(f"[{completed}/{total}] {message}")

source = ARCOERA5DataSource(
    max_attempts=3,
    retry_delay_seconds=5,
    progress_callback=report_progress,
)

try:
    output_path = source.retrieve(request, destination)
    print(f"ERA5 file saved to: {output_path}")
finally:
    source.close()
```

The example uses the standard ERA5 request defaults:
- Variables: temperature, geopotential, and horizontal wind components.
- Pressure levels: 500, 700, and 850 hPa.
- Analysis times: 00:00, 06:00, 12:00, and 18:00 UTC.
- Output grid: 2° latitude and longitude spacing.
Dates in ERA5RequestConfig are inclusive. The configuration produces one daily request per calendar day.

### ARCO retrieval behaviour

The source retrieves data from:
`gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`

The archive is opened lazily and reused by the data source instance.

The implementation:
- Selects only the requested dates, variables, pressure levels, and geographic grid.
- Loads all requested levels for each variable together.
- Checks the returned coordinates and data values.
- Writes NetCDF output to a temporary file before atomically replacing the destination.
- Reuses an existing output file only if it is a valid NetCDF file compatible with the requested date, variables, pressure levels, times, and grid.
- Retries recognized transient network errors.
- Discards the cached dataset before retrying a failed lazy read.
- Removes temporary output files when retrieval fails.

The source grid has 0.25° spacing. Requested ARCO grid spacing must be an integer multiple of 0.25° and must produce a valid global grid. The implementation uses grid subsampling rather than spatial averaging.

### Retrieval options

ARCOERA5DataSource accepts these optional settings:
| Parameter | Default | Description |
|---|---:|---|
| `max_attempts` | `3` | Maximum retrieval attempts. |
| `retry_delay_seconds` | `5.0` | Delay between retry attempts. |
| `overwrite` | `False` | Replace an existing destination file without reusing its contents. |
| `progress_callback` | `None` | Callback receiving `(completed, total, message)`. |
| `dataset_opener` | `None` | Optional dataset opener, useful for testing. |
Call close() when finished to release the cached remote dataset.

## ERA5 data and forecasting

The package also provides CDSERA5DataSource for retrieving ERA5 data through the Copernicus Climate Data Store.

ERA5RequestConfig plans daily retrieval requests. The resulting NetCDF files can be loaded using the project's ERA5 loaders and used by the training and inference workflows.

The ARCO source is a retrieval API; it is not a separate command-line subcommand.

## Command-line inference

The package provides a command-line interface for hierarchical forecasting and verification.

Show available commands:
```bash
python -m mini_pangu --help
```

### Generate a forecast

The forecast command requires one or more trained inference checkpoints and the daily ERA5 files containing the initial observation.

Checkpoint arguments use HOURS=PATH. ERA5 file arguments use YYYY-MM-DD=PATH.

Example:
```bash
python -m mini_pangu forecast \
    --checkpoint 6=checkpoints/6h.pt \
    --checkpoint 24=checkpoints/24h.pt \
    --era5-file 2020-01-01=data/era5/era5-2020-01-01.nc \
    --initial-time 2020-01-01T00:00:00 \
    --forecast-hours 24 \
    --output forecasts/forecast-2020-01-01.nc \
    --device auto
```

Available devices are auto, cpu, mps, and cuda. The default is auto.

Timestamps must be naive UTC timestamps.

### Verify a forecast

The verify command compares a saved forecast against ERA5 observations at the forecast valid times.

Example:
```bash
python -m mini_pangu verify \
    --artifact forecasts/forecast-2020-01-01.nc \
    --era5-file 2020-01-01=data/era5/era5-2020-01-01.nc \
    --era5-file 2020-01-02=data/era5/era5-2020-01-02.nc \
    --output reports/verification-2020-01-01.json
```

The verification report contains lead times, valid timestamps, RMSE, and MAE.

## Running tests

From the repository root, activate the virtual environment and run:
```bash
python -m pytest -q
```

Run the ARCO and CDS data-source tests separately:
```bash
python -m pytest tests/test_arco.py tests/test_cds.py -q
```

## Project layout

```text
src/mini_pangu/
    attention_3d.py
    arco.py
    checkpoint.py
    cli.py
    config.py
    dataset.py
    decoder_3d.py
    earth_specific_bias.py
    encoder_3d.py
    era5.py
    era5_loader.py
    era5_multi_loader.py
    era5_training.py
    experiment.py
    forecast_model_3d.py
    hierarchical_rollout.py
    inference.py
    loss.py
    normalization.py
    patch_embedding.py
    rollout.py
    shifted_window_3d.py
    streaming_dataset.py
    trainer.py
    transformer_block_3d.py
    transformer_stage_3d.py
    verification.py
    window_3d.py

tests/
```
