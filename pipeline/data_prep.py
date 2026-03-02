from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
import torchaudio


REAL_LABEL = 0
FAKE_LABEL = 1


@dataclass(frozen=True)
class DatasetSpec:
    source_name: str
    input_root: Path
    split: str
    label: int


def find_audio_files(root: Path, extensions: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    for ext in extensions:
        files.extend(root.rglob(f"*{ext}"))
    return sorted({file.resolve() for file in files})


def standardize_audio(
    in_path: Path,
    out_path: Path,
    sample_rate: int = 16000,
) -> None:
    waveform, in_sr = torchaudio.load(str(in_path))
    if waveform.ndim == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    elif waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    if in_sr != sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=in_sr, new_freq=sample_rate)
        waveform = resampler(waveform)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(out_path), waveform, sample_rate=sample_rate, format="wav")


def relative_stem(path: Path, root: Path) -> str:
    return str(path.relative_to(root)).replace("\\", "/")


def build_metadata(
    specs: Iterable[DatasetSpec],
    output_root: Path,
    metadata_csv: Path,
    extensions: Sequence[str],
    sample_rate: int,
) -> None:
    rows = []
    for spec in specs:
        if not spec.input_root.exists():
            continue

        files = find_audio_files(spec.input_root, extensions=extensions)
        for idx, src_file in enumerate(files):
            rel = relative_stem(src_file, spec.input_root)
            dst_file = output_root / spec.split / ("fake" if spec.label == FAKE_LABEL else "real") / rel
            dst_file = dst_file.with_suffix(".wav")
            standardize_audio(src_file, dst_file, sample_rate=sample_rate)

            rows.append(
                {
                    "sample_id": f"{spec.source_name}_{spec.split}_{idx:08d}",
                    "filepath": str(dst_file).replace("\\", "/"),
                    "label": spec.label,
                    "source": spec.source_name,
                    "split": spec.split,
                    "speaker_id": "",
                }
            )

    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with metadata_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "filepath", "label", "source", "split", "speaker_id"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} samples to {metadata_csv}")


def parse_dataset_specs(spec_args: Sequence[str]) -> List[DatasetSpec]:
    specs: List[DatasetSpec] = []
    for raw in spec_args:
        # Format: source_name|input_root|split|label
        source_name, input_root, split, label = raw.split("|", maxsplit=3)
        specs.append(
            DatasetSpec(
                source_name=source_name.strip(),
                input_root=Path(input_root.strip()),
                split=split.strip(),
                label=int(label.strip()),
            )
        )
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standardize and index audio datasets.")
    parser.add_argument(
        "--dataset_spec",
        action="append",
        required=True,
        help=(
            "Dataset descriptor in format: source_name|input_root|split|label. "
            "Use label 0 for real and 1 for fake."
        ),
    )
    parser.add_argument("--output_root", type=Path, default=Path("data/processed"))
    parser.add_argument("--metadata_csv", type=Path, default=Path("data/processed/metadata.csv"))
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--extensions", nargs="+", default=[".wav", ".flac", ".mp3", ".m4a"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = parse_dataset_specs(args.dataset_spec)
    build_metadata(
        specs=specs,
        output_root=args.output_root,
        metadata_csv=args.metadata_csv,
        extensions=args.extensions,
        sample_rate=args.sample_rate,
    )


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads() // 2))
    main()

