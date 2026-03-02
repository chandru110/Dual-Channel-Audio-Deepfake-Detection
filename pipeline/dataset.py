from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from pipeline.features import ADSRConfig, SpectralConfig, extract_dual_channel_features
from pipeline.preprocessing import PreprocessConfig, preprocess_audio


@dataclass(frozen=True)
class SampleRecord:
    direct_path: Path
    reverb_path: Path
    label: int


def _infer_label_from_path(path: Path) -> int:
    # Project-wide convention: real=0, fake=1
    lower_parts = [p.lower() for p in path.parts]
    if "fake" in lower_parts:
        return 1
    return 0


def collect_dual_channel_samples(root: Path) -> List[SampleRecord]:
    direct_files = sorted(root.rglob("*_d.wav"))
    reverb_lookup: Dict[str, Path] = {}
    for reverb in root.rglob("*_r.wav"):
        key = reverb.stem[:-2]  # remove "_r"
        reverb_lookup[str(reverb.parent / key)] = reverb

    samples: List[SampleRecord] = []
    for direct in direct_files:
        key = str(direct.parent / direct.stem[:-2])  # remove "_d"
        reverb = reverb_lookup.get(key)
        if reverb is None:
            continue
        samples.append(
            SampleRecord(
                direct_path=direct,
                reverb_path=reverb,
                label=_infer_label_from_path(direct),
            )
        )
    return samples


def load_labels_from_metadata(metadata_csv: Path) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    with metadata_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mapping[row["filepath"]] = int(row["label"])
    return mapping


def stack_spectral_for_model(features: Dict[str, torch.Tensor]) -> torch.Tensor:
    # Use log-mel from direct/reverb as two channels for CNN input.
    direct = features["direct_log_mel"]
    reverb = features["reverb_log_mel"]
    min_t = min(direct.size(-1), reverb.size(-1))
    direct = direct[:, :min_t]
    reverb = reverb[:, :min_t]
    return torch.stack([direct, reverb], dim=0)  # (2, F, T)


def concat_adsr(features: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([features["direct_adsr"], features["reverb_adsr"]], dim=0)


class DualChannelFeatureDataset(Dataset):
    def __init__(
        self,
        root: Path,
        preprocess_cfg: PreprocessConfig,
        spectral_cfg: SpectralConfig,
        adsr_cfg: ADSRConfig,
    ) -> None:
        self.samples = collect_dual_channel_samples(root)
        self.preprocess_cfg = preprocess_cfg
        self.spectral_cfg = spectral_cfg
        self.adsr_cfg = adsr_cfg

    def __len__(self) -> int:
        return len(self.samples)

    def _first_segment(self, path: Path) -> torch.Tensor:
        segments = preprocess_audio(str(path), self.preprocess_cfg)
        if not segments:
            length = int(self.preprocess_cfg.sample_rate * self.preprocess_cfg.segment_seconds)
            return torch.zeros(length, dtype=torch.float32)
        return segments[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        direct = self._first_segment(sample.direct_path)
        reverb = self._first_segment(sample.reverb_path)
        feats = extract_dual_channel_features(direct, reverb, self.spectral_cfg, self.adsr_cfg)

        spectral = stack_spectral_for_model(feats)
        adsr = concat_adsr(feats)
        label = torch.tensor(float(sample.label), dtype=torch.float32)
        return spectral, adsr, label

