from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torchaudio
from scipy.signal import hilbert

from module.lfcc import LFCC


@dataclass(frozen=True)
class SpectralConfig:
    sample_rate: int = 16000
    n_mfcc: int = 40
    n_lfcc: int = 40
    n_mels: int = 80
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400


@dataclass(frozen=True)
class ADSRConfig:
    smooth_kernel: int = 101
    sustain_quantile: float = 0.7
    eps: float = 1e-8


def _to_mono_1d(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.ndim == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0)
    elif waveform.ndim == 2 and waveform.size(0) == 1:
        waveform = waveform.squeeze(0)
    return waveform.float()


def extract_spectral_features(waveform: torch.Tensor, cfg: SpectralConfig) -> Dict[str, torch.Tensor]:
    x = _to_mono_1d(waveform).unsqueeze(0)

    mfcc = torchaudio.transforms.MFCC(
        sample_rate=cfg.sample_rate,
        n_mfcc=cfg.n_mfcc,
        melkwargs={
            "n_fft": cfg.n_fft,
            "hop_length": cfg.hop_length,
            "win_length": cfg.win_length,
            "n_mels": cfg.n_mels,
            "mel_scale": "htk",
        },
    )(x).squeeze(0)

    lfcc = LFCC(
        sample_rate=cfg.sample_rate,
        n_lfcc=cfg.n_lfcc,
        speckwargs={"n_fft": cfg.n_fft, "hop_length": cfg.hop_length, "win_length": cfg.win_length},
    )(x).squeeze(0)

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        n_mels=cfg.n_mels,
    )(x).squeeze(0)
    log_mel = torch.log(mel + 1e-8)

    return {"mfcc": mfcc, "lfcc": lfcc, "log_mel": log_mel}


def _smooth_envelope(envelope: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel_size = max(3, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    return np.convolve(envelope, kernel, mode="same")


def extract_adsr_features(waveform: torch.Tensor, sample_rate: int, cfg: ADSRConfig) -> torch.Tensor:
    signal = _to_mono_1d(waveform).detach().cpu().numpy()
    analytic = hilbert(signal)
    envelope = np.abs(analytic)
    envelope = _smooth_envelope(envelope, cfg.smooth_kernel)

    peak_idx = int(np.argmax(envelope))
    peak_val = float(envelope[peak_idx]) + cfg.eps

    attack_end = peak_idx
    attack_time = attack_end / sample_rate
    attack_slope = peak_val / max(attack_time, 1.0 / sample_rate)

    sustain_level = float(np.quantile(envelope, cfg.sustain_quantile))
    decay_target = sustain_level
    decay_idx = peak_idx
    while decay_idx < len(envelope) - 1 and envelope[decay_idx] > decay_target:
        decay_idx += 1
    decay_time = max(0.0, (decay_idx - peak_idx) / sample_rate)
    decay_slope = (peak_val - decay_target) / max(decay_time, 1.0 / sample_rate)

    sustain_start = decay_idx
    sustain_end = int(0.85 * len(envelope))
    if sustain_end <= sustain_start:
        sustain_end = len(envelope)
    sustain_region = envelope[sustain_start:sustain_end] if sustain_end > sustain_start else envelope
    sustain_mean = float(np.mean(sustain_region))
    sustain_std = float(np.std(sustain_region))

    release_start = sustain_end
    release_end = len(envelope) - 1
    if release_end <= release_start:
        release_time = 0.0
        release_slope = 0.0
    else:
        release_time = (release_end - release_start) / sample_rate
        release_slope = float(envelope[release_start] - envelope[release_end]) / max(
            release_time, 1.0 / sample_rate
        )

    adsr_vec = np.array(
        [
            attack_time,
            attack_slope,
            decay_time,
            decay_slope,
            sustain_mean,
            sustain_std,
            release_time,
            release_slope,
        ],
        dtype=np.float32,
    )
    return torch.from_numpy(adsr_vec)


def extract_dual_channel_features(
    direct_waveform: torch.Tensor,
    reverb_waveform: torch.Tensor,
    spectral_cfg: SpectralConfig,
    adsr_cfg: ADSRConfig,
) -> Dict[str, torch.Tensor]:
    direct_spec = extract_spectral_features(direct_waveform, spectral_cfg)
    reverb_spec = extract_spectral_features(reverb_waveform, spectral_cfg)

    direct_adsr = extract_adsr_features(direct_waveform, spectral_cfg.sample_rate, adsr_cfg)
    reverb_adsr = extract_adsr_features(reverb_waveform, spectral_cfg.sample_rate, adsr_cfg)

    return {
        "direct_mfcc": direct_spec["mfcc"],
        "direct_lfcc": direct_spec["lfcc"],
        "direct_log_mel": direct_spec["log_mel"],
        "reverb_mfcc": reverb_spec["mfcc"],
        "reverb_lfcc": reverb_spec["lfcc"],
        "reverb_log_mel": reverb_spec["log_mel"],
        "direct_adsr": direct_adsr,
        "reverb_adsr": reverb_adsr,
    }

