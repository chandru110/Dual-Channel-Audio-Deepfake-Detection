from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torchaudio


@dataclass(frozen=True)
class PreprocessConfig:
    sample_rate: int = 16000
    segment_seconds: float = 3.0
    normalize: bool = True
    trim_silence: bool = True
    top_db: float = 30.0
    min_duration_seconds: float = 0.6


def load_audio(path: str, sample_rate: int = 16000) -> torch.Tensor:
    waveform, sr = torchaudio.load(path)
    if waveform.ndim == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(sr, sample_rate)(waveform)
    return waveform.squeeze(0)


def normalize_amplitude(waveform: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    max_abs = waveform.abs().max()
    if max_abs < eps:
        return waveform
    return waveform / max_abs


def trim_silence(waveform: torch.Tensor, sample_rate: int, top_db: float = 30.0) -> torch.Tensor:
    effects = [
        ["silence", "1", "0.15", f"{top_db}d"],
        ["reverse"],
        ["silence", "1", "0.15", f"{top_db}d"],
        ["reverse"],
    ]
    trimmed, _ = torchaudio.sox_effects.apply_effects_tensor(
        waveform.unsqueeze(0), sample_rate, effects
    )
    if trimmed.numel() == 0:
        return waveform
    return trimmed.squeeze(0)


def split_fixed_segments(
    waveform: torch.Tensor,
    sample_rate: int,
    segment_seconds: float,
    min_duration_seconds: float,
) -> List[torch.Tensor]:
    seg_len = int(sample_rate * segment_seconds)
    min_len = int(sample_rate * min_duration_seconds)

    if waveform.numel() < min_len:
        return []

    if waveform.numel() < seg_len:
        padded = torch.nn.functional.pad(waveform, (0, seg_len - waveform.numel()))
        return [padded]

    segments: List[torch.Tensor] = []
    for start in range(0, waveform.numel(), seg_len):
        end = start + seg_len
        chunk = waveform[start:end]
        if chunk.numel() < min_len:
            continue
        if chunk.numel() < seg_len:
            chunk = torch.nn.functional.pad(chunk, (0, seg_len - chunk.numel()))
        segments.append(chunk)
    return segments


def preprocess_audio(path: str, config: PreprocessConfig) -> List[torch.Tensor]:
    waveform = load_audio(path=path, sample_rate=config.sample_rate)
    if config.normalize:
        waveform = normalize_amplitude(waveform)
    if config.trim_silence:
        waveform = trim_silence(
            waveform=waveform,
            sample_rate=config.sample_rate,
            top_db=config.top_db,
        )
    return split_fixed_segments(
        waveform=waveform,
        sample_rate=config.sample_rate,
        segment_seconds=config.segment_seconds,
        min_duration_seconds=config.min_duration_seconds,
    )

