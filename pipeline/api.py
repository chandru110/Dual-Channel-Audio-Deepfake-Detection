from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile

from pipeline.inference import load_model_bundle, predict_from_mixed_audio


app = FastAPI(title="ADSR-Aware Deepfake Detector", version="1.0.0")

_BUNDLE: Dict[str, Any] = {}


def _get_checkpoint_path() -> Path:
    env_path = Path("saved/adsr_fusion_best.pt")
    return env_path


@app.on_event("startup")
def load_artifacts() -> None:
    ckpt_path = _get_checkpoint_path()
    if not ckpt_path.exists():
        # Lazy failure for clearer API error at inference time.
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, spectral_cfg, adsr_cfg, preprocess_cfg = load_model_bundle(ckpt_path, device)
    _BUNDLE["checkpoint"] = ckpt_path
    _BUNDLE["device"] = device
    _BUNDLE["model"] = model
    _BUNDLE["spectral_cfg"] = spectral_cfg
    _BUNDLE["adsr_cfg"] = adsr_cfg
    _BUNDLE["preprocess_cfg"] = preprocess_cfg


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(audio: UploadFile = File(...), threshold: float = 0.5) -> Dict[str, Any]:
    if "model" not in _BUNDLE:
        raise HTTPException(
            status_code=500,
            detail="Model checkpoint not loaded. Expected file: saved/adsr_fusion_best.pt",
        )

    suffix = Path(audio.filename or "upload.wav").suffix or ".wav"
    with tempfile.TemporaryDirectory(prefix="api_pred_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"input{suffix}"
        with tmp_path.open("wb") as f:
            f.write(await audio.read())

        try:
            result = predict_from_mixed_audio(
                model=_BUNDLE["model"],
                spectral_cfg=_BUNDLE["spectral_cfg"],
                adsr_cfg=_BUNDLE["adsr_cfg"],
                preprocess_cfg=_BUNDLE["preprocess_cfg"],
                mixed_audio=tmp_path,
                threshold=threshold,
                work_dir=Path(tmp_dir) / "sep",
                device=_BUNDLE["device"],
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Inference failed: {exc}") from exc

    return {
        "prediction": result["prediction"],
        "confidence": round(float(result["confidence"]), 6),
        "prob_fake": round(float(result["prob_fake"]), 6),
        "threshold": threshold,
    }

