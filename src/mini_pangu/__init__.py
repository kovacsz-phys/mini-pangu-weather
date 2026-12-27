"""Miniature Pangu-Weather-inspired forecasting architecture."""

from .patch_embedding import PatchEmbedding3D

__all__ = ["PatchEmbedding3D"]

from .earth_specific_bias import EarthSpecificRelativePositionBias

__all__.append("EarthSpecificRelativePositionBias")

from .attention_3d import WindowAttention3D

__all__.append("WindowAttention3D")

from .window_3d import WindowPartitionInfo
from .window_3d import window_partition_3d
from .window_3d import window_reverse_3d
from .window_3d import window_validity_to_attention_mask
__all__.append("WindowPartitionInfo")
__all__.append("window_partition_3d")
__all__.append("window_reverse_3d")
__all__.append("window_validity_to_attention_mask")

from .shifted_window_3d import ShiftedWindowPartitionInfo
from .shifted_window_3d import shifted_window_partition_3d
from .shifted_window_3d import shifted_window_reverse_3d

__all__.append("ShiftedWindowPartitionInfo")
__all__.append("shifted_window_partition_3d")
__all__.append("shifted_window_reverse_3d")

from .transformer_block_3d import TransformerBlock3D
__all__.append("TransformerBlock3D")

from .transformer_stage_3d import TransformerStage3D
__all__.append("TransformerStage3D")

from .encoder_3d import MiniPanguEncoder3D
__all__.append("MiniPanguEncoder3D")

from .decoder_3d import PatchExpansionDecoder3D
__all__.append("PatchExpansionDecoder3D")

from .forecast_model_3d import MiniPanguForecastModel3D
__all__.append("MiniPanguForecastModel3D")

from .normalization import AtmosphericNormalization
__all__.append("AtmosphericNormalization")

from .dataset import AtmosphericForecastDataset
__all__.append("AtmosphericForecastDataset")

from .loss import LatitudeWeightedMSELoss
__all__.append("LatitudeWeightedMSELoss")

from .trainer import ForecastTrainer, select_device, set_seed
__all__.extend(["ForecastTrainer", "select_device", "set_seed"])

from .checkpoint import (
    capture_rng_state,
    restore_rng_state,
    save_checkpoint,
    load_checkpoint,
    load_checkpoint_normalization,
    save_inference_checkpoint,
    load_inference_checkpoint,
)
__all__.extend([
    "capture_rng_state",
    "restore_rng_state",
    "save_checkpoint",
    "load_checkpoint",
    "load_checkpoint_normalization",
    "save_inference_checkpoint",
    "load_inference_checkpoint",
])

from .config import ModelConfig, TrainingConfig, ExperimentConfig
__all__.extend(["ModelConfig", "TrainingConfig", "ExperimentConfig"])

from .experiment import ExperimentManager
__all__.append("ExperimentManager")

from .era5 import (
    ERA5_DATASET,
    ERA5RequestConfig,
    ERA5DailyRequest,
    ERA5DataSource,
    CDSERA5DataSource,
    plan_era5_requests,
)
__all__.extend([
    "ERA5_DATASET",
    "ERA5RequestConfig",
    "ERA5DailyRequest",
    "ERA5DataSource",
    "CDSERA5DataSource",
    "plan_era5_requests",
])

from .arco import ARCO_ERA5_URL, ARCOERA5DataSource
__all__.extend(["ARCO_ERA5_URL", "ARCOERA5DataSource"])
from .era5_loader import ERA5LoadedData, ERA5NetCDFLoader
__all__.extend(["ERA5LoadedData", "ERA5NetCDFLoader"])

from .era5_multi_loader import ERA5MultiFileLoader
__all__.append("ERA5MultiFileLoader")

from .streaming_dataset import ERA5StreamingForecastDataset
__all__.append("ERA5StreamingForecastDataset")

from .era5_training import run_streaming_experiment

__all__.append("run_streaming_experiment")

from .rollout import autoregressive_forecast
__all__.append("autoregressive_forecast")

from .hierarchical_rollout import (
    HierarchicalForecast,
    hierarchical_forecast,
)
__all__.extend(["HierarchicalForecast", "hierarchical_forecast"])

from .inference import (
    InferenceBundle,
    export_inference_checkpoint,
    load_hierarchical_checkpoints,
)
__all__.extend([
    "InferenceBundle",
    "export_inference_checkpoint",
    "load_hierarchical_checkpoints",
])

from .verification import (
    ForecastArtifact,
    ForecastVerification,
    load_forecast_artifact,
    save_forecast_artifact,
    verify_forecast,
)
__all__.extend([
    "ForecastArtifact",
    "ForecastVerification",
    "load_forecast_artifact",
    "save_forecast_artifact",
    "verify_forecast",
])
