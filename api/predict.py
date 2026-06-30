"""
api/predict.py
Conflict Risk Classification inference function.

Model is loaded ONCE at startup (not inside predict_video).
Returns MIDS-standard JSON: {"module": "conflict_risk", "prediction": "...", "confidence": ...}
"""

from __future__ import annotations

import json
import logging
import warnings
from collections import Counter
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from utils.config import MODEL_DIR, FPS, WINDOW_SIZE, STEP, TASK1_THRESHOLDS, RISK_SCORE_MAP
from utils.feature_engine import load_dlc_csv, extract_frame_features, aggregate_window
from utils.model_utils import FoldBaggedModel  # required for joblib deserialization
from utils.smoother import smooth_predictions

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

# ── Load model artifacts ONCE at startup ─────────────────────────────────────

_model      = None
_le         = None
_feat_names = None
_thresholds = None


def _load_artifacts():
    global _model, _le, _feat_names, _thresholds
    if _model is not None:
        return

    mdir        = Path(MODEL_DIR) / "task1"
    model_path  = mdir / "task1_best_model.joblib"
    le_path     = mdir / "task1_label_encoder.joblib"
    feat_path   = mdir / "task1_feature_names.json"
    thresh_path = mdir / "task1_thresholds.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Copy task1/ model files into the models/ directory."
        )

    _model      = joblib.load(model_path)
    _le         = joblib.load(le_path)
    _feat_names = json.load(open(feat_path, encoding="utf-8"))
    _thresholds = json.load(open(thresh_path, encoding="utf-8")) if thresh_path.exists() else TASK1_THRESHOLDS

    log.info("Model loaded: %s  classes=%s", type(_model).__name__, list(_le.classes_))


_load_artifacts()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _threshold_predict(probs: np.ndarray) -> int:
    scaled = np.array([
        probs[i] / (_thresholds.get(cls, 0.5) + 1e-9)
        for i, cls in enumerate(_le.classes_)
    ])
    return int(np.argmax(scaled))


def _risk_score(probs: np.ndarray) -> float:
    return float(sum(
        RISK_SCORE_MAP.get(str(_le.inverse_transform([i])[0]), 0.0) * float(probs[i])
        for i in range(len(_le.classes_))
    ))


# ── Main predict function ─────────────────────────────────────────────────────

def predict_video(file_path: str) -> dict:
    """
    Run conflict risk classification on a DLC pose CSV or video file.

    Args:
        file_path: Path to:
                   - A DLC pose CSV (.csv)  -> direct inference, no DLC required
                   - A video file (.mp4, .avi, etc.) -> looks for a pre-computed
                     pose CSV in the same directory or temp/ folder

    Returns:
        MIDS-standard dict:
        {
            "module":     "conflict_risk",
            "prediction": "High Risk",      # dominant label over the video
            "confidence": 0.80,             # mean confidence over all windows
            "risk_score": 0.78,             # mean continuous risk score (0-1)
            "label_distribution": {         # fraction of windows per class
                "high_risk": 0.80,
                "low_risk":  0.20
            }
        }
    """
    path = Path(file_path)

    # Resolve the pose CSV
    if path.suffix.lower() == ".csv":
        pose_csv = path
    else:
        stem = path.stem
        candidates = [
            path.parent / f"{stem}_pose.csv",
            path.parent / f"{stem}.csv",
            Path("temp") / f"{stem}_pose.csv",
            Path("temp") / f"{stem}.csv",
        ]
        pose_csv = next((p for p in candidates if p.exists()), None)
        if pose_csv is None:
            return {
                "module":     "conflict_risk",
                "prediction": "error",
                "confidence": 0.0,
                "error": (
                    f"No pose CSV found for '{path.name}'. "
                    "Upload a DLC pose CSV (.csv) directly, or place the pre-computed "
                    f"pose CSV at: temp/{stem}_pose.csv"
                ),
            }

    # Feature extraction
    try:
        raw  = load_dlc_csv(str(pose_csv))
        feat = extract_frame_features(raw, fps=FPS)
    except Exception as e:
        return {
            "module":     "conflict_risk",
            "prediction": "error",
            "confidence": 0.0,
            "error": f"Feature extraction failed: {e}",
        }

    frames = feat["frame"].values
    f_min  = int(frames.min())
    f_max  = int(frames.max())

    vis_feat_names = [f for f in _feat_names if f.startswith("vis_")]

    window_records = []
    for start in range(f_min, f_max - WINDOW_SIZE + 1, STEP):
        end = start + WINDOW_SIZE - 1
        win = feat[(feat["frame"] >= start) & (feat["frame"] <= end)]
        if len(win) < int(WINDOW_SIZE * 0.6):
            continue
        try:
            fd = aggregate_window(win, fps=FPS)
        except Exception:
            continue
        for vf in vis_feat_names:
            fd.setdefault(vf, 0.0)

        row = {f: fd.get(f, np.nan) for f in _feat_names}
        X   = pd.DataFrame([row])[_feat_names]

        try:
            probs = _model.predict_proba(X)[0]
        except Exception:
            continue

        pred = _threshold_predict(probs)
        lbl  = _le.inverse_transform([pred])[0]
        conf = float(probs[pred])
        risk = _risk_score(probs)

        window_records.append({
            "label":      lbl,
            "confidence": conf,
            "risk_score": risk,
            **{f"prob_{cls}": float(probs[i]) for i, cls in enumerate(_le.classes_)},
        })

    if not window_records:
        return {
            "module":     "conflict_risk",
            "prediction": "error",
            "confidence": 0.0,
            "error": "No predictions could be generated. Check the pose CSV format.",
        }

    # Aggregate window-level predictions to a single video-level result
    labels         = [w["label"] for w in window_records]
    dominant_label = Counter(labels).most_common(1)[0][0]
    mean_conf      = float(np.mean([w["confidence"] for w in window_records]))
    mean_risk      = float(np.mean([w["risk_score"]  for w in window_records]))

    unique_labels    = sorted(set(labels))
    label_dist       = {lbl: round(labels.count(lbl) / len(labels), 4) for lbl in unique_labels}
    prediction_display = dominant_label.replace("_", " ").title()

    return {
        "module":             "conflict_risk",
        "prediction":         prediction_display,
        "confidence":         round(mean_conf, 4),
        "risk_score":         round(mean_risk, 4),
        "label_distribution": label_dist,
    }
