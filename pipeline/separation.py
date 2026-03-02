from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from asteroid.models import BaseModel


def ensure_mono_16k(in_path: Path, out_path: Path, sample_rate: int = 16000) -> Path:
    waveform, sr = torchaudio.load(str(in_path))
    if waveform.ndim == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(sr, sample_rate)(waveform)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(out_path), waveform, sample_rate=sample_rate, format="wav")
    return out_path


@lru_cache(maxsize=1)
def get_dptnet_model() -> BaseModel:
    # Cached singleton to avoid repeated weight downloads and model re-init.
    return BaseModel.from_pretrained("JorisCos/DPTNet_Libri1Mix_enhsingle_16k")


def separate_direct_with_dptnet(mixed_audio_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = get_dptnet_model()
    model.separate(str(mixed_audio_path), force_overwrite=True, resample=True)
    direct_candidate = mixed_audio_path.parent / f"{mixed_audio_path.stem}_est1.wav"
    if not direct_candidate.exists():
        raise FileNotFoundError(f"Expected separated direct file not found: {direct_candidate}")
    direct_path = output_dir / f"{mixed_audio_path.stem}_d.wav"
    direct_candidate.replace(direct_path)
    return direct_path


def separate_reverb_by_subtraction(mixed_audio_path: Path, direct_audio_path: Path, out_path: Path) -> Path:
    mixed_audio, sr_mixed = librosa.load(str(mixed_audio_path), sr=None, mono=True)
    direct_audio, sr_direct = librosa.load(str(direct_audio_path), sr=None, mono=True)
    if sr_direct != sr_mixed:
        direct_audio = librosa.resample(direct_audio, orig_sr=sr_direct, target_sr=sr_mixed)

    n_fft = 1024
    hop_length = 512
    mixed_stft = librosa.stft(mixed_audio, n_fft=n_fft, hop_length=hop_length)
    direct_stft = librosa.stft(direct_audio, n_fft=n_fft, hop_length=hop_length)

    min_frames = min(mixed_stft.shape[1], direct_stft.shape[1])
    mixed_stft = mixed_stft[:, :min_frames]
    direct_stft = direct_stft[:, :min_frames]

    mixed_mag = np.abs(mixed_stft)
    direct_mag = np.abs(direct_stft)
    reverb_mag = np.clip(mixed_mag - direct_mag, a_min=0.0, a_max=None)
    reverb_stft = reverb_mag * np.exp(1j * np.angle(mixed_stft))
    reverb_signal = librosa.istft(reverb_stft, hop_length=hop_length)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), reverb_signal, sr_mixed, format="WAV")
    return out_path


def split_direct_reverb(
    mixed_audio_path: Path,
    work_dir: Path,
    sample_rate: int = 16000,
) -> Tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    standardized = ensure_mono_16k(
        mixed_audio_path,
        out_path=work_dir / f"{mixed_audio_path.stem}_mono16k.wav",
        sample_rate=sample_rate,
    )
    direct_path = separate_direct_with_dptnet(standardized, output_dir=work_dir)
    reverb_path = separate_reverb_by_subtraction(
        standardized,
        direct_path,
        out_path=work_dir / f"{standardized.stem}_r.wav",
    )
    return direct_path, reverb_path


def to_device(model: torch.nn.Module) -> torch.nn.Module:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device)

