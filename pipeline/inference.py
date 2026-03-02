from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import torch

from pipeline.dataset import concat_adsr, stack_spectral_for_model
from pipeline.features import ADSRConfig, SpectralConfig, extract_dual_channel_features
from pipeline.fusion_model import CNNBiLSTMADSRDetector, ModelConfig
from pipeline.preprocessing import PreprocessConfig, preprocess_audio
from pipeline.separation import split_direct_reverb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for ADSR-aware dual-channel detector.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--direct_audio", type=Path, default=None)
    parser.add_argument("--reverb_audio", type=Path, default=None)
    parser.add_argument("--mixed_audio", type=Path, default=None)
    parser.add_argument("--work_dir", type=Path, default=Path("tmp/separation"))
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def load_model_bundle(
    checkpoint: Path, device: torch.device
) -> Tuple[CNNBiLSTMADSRDetector, SpectralConfig, ADSRConfig, PreprocessConfig]:
    ckpt = torch.load(checkpoint, map_location=device)
    model_cfg = ModelConfig(**ckpt["model_config"])
    spectral_cfg = SpectralConfig(**ckpt["spectral_config"])
    adsr_cfg = ADSRConfig(**ckpt["adsr_config"])
    preprocess_cfg = PreprocessConfig(**ckpt["preprocess_config"])
    model = CNNBiLSTMADSRDetector(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, spectral_cfg, adsr_cfg, preprocess_cfg


def _resolve_channels(
    direct_audio: Path | None,
    reverb_audio: Path | None,
    mixed_audio: Path | None,
    work_dir: Path,
    sample_rate: int,
) -> Tuple[Path, Path]:
    if direct_audio is not None and reverb_audio is not None:
        return direct_audio, reverb_audio
    if mixed_audio is None:
        raise ValueError(
            "Provide either (--direct_audio and --reverb_audio) or --mixed_audio for auto separation."
        )
    return split_direct_reverb(mixed_audio_path=mixed_audio, work_dir=work_dir, sample_rate=sample_rate)


def predict_from_paths(
    model: CNNBiLSTMADSRDetector,
    spectral_cfg: SpectralConfig,
    adsr_cfg: ADSRConfig,
    preprocess_cfg: PreprocessConfig,
    direct_audio: Path,
    reverb_audio: Path,
    threshold: float = 0.5,
    device: torch.device | None = None,
) -> Dict[str, float | str]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    direct_segments = preprocess_audio(str(direct_audio), preprocess_cfg)
    reverb_segments = preprocess_audio(str(reverb_audio), preprocess_cfg)
    if not direct_segments or not reverb_segments:
        raise ValueError("Could not extract valid segments from one or both inputs.")

    direct = direct_segments[0]
    reverb = reverb_segments[0]
    feats = extract_dual_channel_features(direct, reverb, spectral_cfg, adsr_cfg)
    spectral = stack_spectral_for_model(feats).unsqueeze(0).to(device)
    adsr = concat_adsr(feats).unsqueeze(0).to(device)

    with torch.no_grad():
        prob_fake = float(torch.sigmoid(model(spectral, adsr)).item())
    label = "fake" if prob_fake >= threshold else "real"
    confidence = prob_fake if label == "fake" else 1.0 - prob_fake
    return {"prediction": label, "prob_fake": prob_fake, "confidence": confidence}


def predict_from_mixed_audio(
    model: CNNBiLSTMADSRDetector,
    spectral_cfg: SpectralConfig,
    adsr_cfg: ADSRConfig,
    preprocess_cfg: PreprocessConfig,
    mixed_audio: Path,
    threshold: float = 0.5,
    work_dir: Path | None = None,
    device: torch.device | None = None,
) -> Dict[str, float | str]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="adsr_sep_") as tmp_dir:
            direct_path, reverb_path = split_direct_reverb(
                mixed_audio_path=mixed_audio,
                work_dir=Path(tmp_dir),
                sample_rate=preprocess_cfg.sample_rate,
            )
            return predict_from_paths(
                model=model,
                spectral_cfg=spectral_cfg,
                adsr_cfg=adsr_cfg,
                preprocess_cfg=preprocess_cfg,
                direct_audio=direct_path,
                reverb_audio=reverb_path,
                threshold=threshold,
                device=device,
            )

    direct_path, reverb_path = split_direct_reverb(
        mixed_audio_path=mixed_audio,
        work_dir=work_dir,
        sample_rate=preprocess_cfg.sample_rate,
    )
    return predict_from_paths(
        model=model,
        spectral_cfg=spectral_cfg,
        adsr_cfg=adsr_cfg,
        preprocess_cfg=preprocess_cfg,
        direct_audio=direct_path,
        reverb_audio=reverb_path,
        threshold=threshold,
        device=device,
    )


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, spectral_cfg, adsr_cfg, preprocess_cfg = load_model_bundle(args.checkpoint, device)

    direct_path, reverb_path = _resolve_channels(
        direct_audio=args.direct_audio,
        reverb_audio=args.reverb_audio,
        mixed_audio=args.mixed_audio,
        work_dir=args.work_dir,
        sample_rate=preprocess_cfg.sample_rate,
    )
    result = predict_from_paths(
        model=model,
        spectral_cfg=spectral_cfg,
        adsr_cfg=adsr_cfg,
        preprocess_cfg=preprocess_cfg,
        direct_audio=direct_path,
        reverb_audio=reverb_path,
        threshold=args.threshold,
        device=device,
    )
    print(f"prediction={result['prediction']}")
    print(f"prob_fake={result['prob_fake']:.4f}")
    print(f"confidence={result['confidence']:.4f}")


if __name__ == "__main__":
    main()

