from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from pipeline.dataset import DualChannelFeatureDataset
from pipeline.features import ADSRConfig, SpectralConfig
from pipeline.inference import load_model_bundle
from pipeline.preprocessing import PreprocessConfig


def compute_eer(labels: List[float], probs: List[float]) -> float:
    fpr, tpr, _ = roc_curve(labels, probs, pos_label=1)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    labels_all: List[float] = []
    probs_all: List[float] = []

    model.eval()
    with torch.no_grad():
        for spectral, adsr, labels in loader:
            spectral = spectral.to(device)
            adsr = adsr.to(device)
            logits = model(spectral, adsr)
            probs = torch.sigmoid(logits)
            labels_all.extend(labels.detach().cpu().numpy().tolist())
            probs_all.extend(probs.detach().cpu().numpy().tolist())

    preds_all = [1.0 if p >= 0.5 else 0.0 for p in probs_all]
    results = {
        "accuracy": float(accuracy_score(labels_all, preds_all)),
        "f1": float(f1_score(labels_all, preds_all, zero_division=0)),
    }

    unique = np.unique(np.asarray(labels_all))
    if unique.size > 1:
        results["auc"] = float(roc_auc_score(labels_all, probs_all))
        results["eer"] = compute_eer(labels_all, probs_all)
    else:
        results["auc"] = 0.0
        results["eer"] = 1.0
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ADSR fusion model with AUC and EER.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True, help="Root containing paired *_d.wav/*_r.wav")
    parser.add_argument("--batch_size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _, _ = load_model_bundle(args.checkpoint, device)

    dataset = DualChannelFeatureDataset(
        root=args.data_root,
        preprocess_cfg=PreprocessConfig(),
        spectral_cfg=SpectralConfig(),
        adsr_cfg=ADSRConfig(),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    metrics = evaluate(model, loader, device)

    print(f"Samples: {len(dataset)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"AUC: {metrics['auc']:.4f}")
    print(f"EER: {metrics['eer']:.4f}")


if __name__ == "__main__":
    main()

