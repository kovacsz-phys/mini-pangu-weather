"""Integrated miniature Pangu-inspired 3D forecasting model."""

from __future__ import annotations

import torch
from torch import nn

from .encoder_3d import MiniPanguEncoder3D
from .decoder_3d import PatchExpansionDecoder3D


class MiniPanguForecastModel3D(nn.Module):
    """Predict a future atmospheric state from a current atmospheric state.

    Input:
        x: [B, in_channels, Z, H, W]

    Output:
        [B, out_channels, Z, H, W]

    The forecast horizon is metadata describing the intended training
    target interval. The model learns this interval from training pairs.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        embedding_dim: int = 48,
        patch_size: tuple[int, int, int] = (1, 4, 4),
        num_heads: int = 4,
        depth: int = 4,
        window_size: tuple[int, int, int] = (2, 4, 4),
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        use_relative_position_bias: bool = True,
        alternate_shift: bool = True,
        forecast_horizon_hours: int = 6,
    ) -> None:
        super().__init__()

        if (
            not isinstance(forecast_horizon_hours, int)
            or isinstance(forecast_horizon_hours, bool)
            or forecast_horizon_hours <= 0
        ):
            raise ValueError(
                "forecast_horizon_hours must be a positive integer"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.embedding_dim = embedding_dim
        self.forecast_horizon_hours = forecast_horizon_hours

        self.encoder = MiniPanguEncoder3D(
            in_channels=in_channels,
            embedding_dim=embedding_dim,
            patch_size=patch_size,
            num_heads=num_heads,
            depth=depth,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout,
            use_relative_position_bias=use_relative_position_bias,
            alternate_shift=alternate_shift,
        )

        self.patch_size = self.encoder.patch_size
        self.decoder = PatchExpansionDecoder3D(
            embedding_dim=embedding_dim,
            output_channels=out_channels,
            patch_size=self.patch_size,
        )

    def forward(
        self,
        x: torch.Tensor,
        pressure_hpa: torch.Tensor,
        latitude_deg: torch.Tensor,
        longitude_deg: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the future atmospheric field on the input grid."""

        tokens = self.encoder(
            x,
            pressure_hpa=pressure_hpa,
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
        )

        return self.decoder(
            tokens,
            output_shape=x.shape[-3:],
        )
