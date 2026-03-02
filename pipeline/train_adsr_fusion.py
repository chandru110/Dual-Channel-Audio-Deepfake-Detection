from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, random_split

from pipeline.dataset import DualChannelFeatureDataset
from pipeline.features import ADSRConfig, SpectralConfig
from pipeline.fusion_model import CNNBiLSTMADSRDetector, ModelConfig
from pipeline.preprocessing import PreprocessConfig


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    probs_all = []
    preds_all = []
    labels_all = []

    with torch.no_grad():
        for spectral, adsr, labels in loader:
            spectral = spectral.to(device)
            adsr = adsr.to(device)
            labels = labels.to(device)

            logits = model(spectral, adsr)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            probs_all.extend(probs.detach().cpu().tolist())
            preds_all.extend(preds.detach().cpu().tolist())
            labels_all.extend(labels.detach().cpu().tolist())

    metrics = {
        "accuracy": accuracy_score(labels_all, preds_all),
        "f1": f1_score(labels_all, preds_all, zero_division=0),
    }

    if len(set(labels_all)) > 1:
        metrics["roc_auc"] = roc_auc_score(labels_all, probs_all)
    else:
        metrics["roc_auc"] = 0.0
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ADSR-aware dual-channel detector.")
    parser.add_argument("--data_root", type=Path, required=True, help="Root with *_d.wav and *_r.wav files.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--fusion", choices=["concat", "attention"], default="concat")
    parser.add_argument("--save_path", type=Path, default=Path("saved/adsr_fusion_best.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preprocess_cfg = PreprocessConfig()
    spectral_cfg = SpectralConfig()
    adsr_cfg = ADSRConfig()
    model_cfg = ModelConfig(fusion=args.fusion)

    dataset = DualChannelFeatureDataset(
        root=args.data_root,
        preprocess_cfg=preprocess_cfg,
        spectral_cfg=spectral_cfg,
        adsr_cfg=adsr_cfg,
    )
    val_len = max(1, int(len(dataset) * args.val_ratio))
    train_len = max(1, len(dataset) - val_len)
    train_set, val_set = random_split(dataset, [train_len, val_len])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CNNBiLSTMADSRDetector(model_cfg).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_f1 = -1.0
    args.save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for spectral, adsr, labels in train_loader:
            spectral = spectral.to(device)
            adsr = adsr.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(spectral, adsr)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().cpu().item())

        val_metrics = evaluate(model, val_loader, device)
        avg_loss = running_loss / max(1, len(train_loader))
        print(
            f"[Epoch {epoch:03d}] loss={avg_loss:.4f} "
            f"acc={val_metrics['accuracy']:.4f} f1={val_metrics['f1']:.4f} auc={val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["f1"] >= best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_cfg.__dict__,
                    "spectral_config": spectral_cfg.__dict__,
                    "adsr_config": adsr_cfg.__dict__,
                    "preprocess_config": preprocess_cfg.__dict__,
                },
                args.save_path,
            )

    print(f"Training complete. Best F1={best_f1:.4f}. Saved to {args.save_path}")


if __name__ == "__main__":
    main()

