from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


FusionType = Literal["concat", "attention"]


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = 2
    cnn_channels: int = 64
    lstm_hidden: int = 128
    adsr_dim: int = 16
    fusion: FusionType = "concat"
    use_channel_gate: bool = True
    dropout: float = 0.2


class SpectralCNNEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T)
        z = self.net(x)
        z = z.mean(dim=2)  # (B, C, T')
        return z.transpose(1, 2)  # (B, T', C)


class ADSREncoder(nn.Module):
    def __init__(self, in_dim: int = 16, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionFusion(nn.Module):
    def __init__(self, spec_dim: int, adsr_dim: int, out_dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(spec_dim, out_dim)
        self.k = nn.Linear(adsr_dim, out_dim)
        self.v = nn.Linear(adsr_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, spec: torch.Tensor, adsr: torch.Tensor) -> torch.Tensor:
        # spec: (B, Dspec), adsr: (B, Dadsr)
        q = self.q(spec)
        k = self.k(adsr)
        v = self.v(adsr)
        alpha = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / (q.size(-1) ** 0.5))
        fused = q + alpha * v
        return self.norm(fused)


class ChannelGate(nn.Module):
    def __init__(self, channels: int = 2, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T)
        channel_summary = x.mean(dim=(-1, -2))  # (B, C)
        weights = self.net(channel_summary)  # (B, C)
        return x * weights.unsqueeze(-1).unsqueeze(-1)


class CNNBiLSTMADSRDetector(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.channel_gate = (
            ChannelGate(channels=cfg.in_channels)
            if cfg.use_channel_gate and cfg.in_channels == 2
            else None
        )
        self.spectral_encoder = SpectralCNNEncoder(
            in_channels=cfg.in_channels,
            hidden_channels=cfg.cnn_channels,
        )
        self.temporal_model = nn.LSTM(
            input_size=cfg.cnn_channels,
            hidden_size=cfg.lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.adsr_encoder = ADSREncoder(in_dim=cfg.adsr_dim, out_dim=cfg.lstm_hidden)
        spec_repr_dim = cfg.lstm_hidden * 2

        if cfg.fusion == "attention":
            self.fusion = AttentionFusion(
                spec_dim=spec_repr_dim,
                adsr_dim=cfg.lstm_hidden,
                out_dim=spec_repr_dim,
            )
            classifier_in = spec_repr_dim
        else:
            self.fusion = None
            classifier_in = spec_repr_dim + cfg.lstm_hidden

        self.classifier = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(classifier_in, cfg.lstm_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.lstm_hidden, 1),
        )

    def forward(self, spectral_input: torch.Tensor, adsr_input: torch.Tensor) -> torch.Tensor:
        # spectral_input: (B, 2, F, T), adsr_input: (B, 16)
        if self.channel_gate is not None:
            spectral_input = self.channel_gate(spectral_input)

        seq = self.spectral_encoder(spectral_input)
        lstm_out, _ = self.temporal_model(seq)
        spec_repr = lstm_out[:, -1, :]

        adsr_repr = self.adsr_encoder(adsr_input)

        if self.fusion is not None:
            fused = self.fusion(spec_repr, adsr_repr)
        else:
            fused = torch.cat([spec_repr, adsr_repr], dim=-1)

        logits = self.classifier(fused)
        return logits.squeeze(-1)

