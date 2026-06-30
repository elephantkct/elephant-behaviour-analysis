"""
utils/smoother.py
Temporal smoothing for frame-level predictions.

Methods:
  "median"       - scipy median filter on per-class probabilities
  "majority"     - rolling majority vote over N consecutive windows
  "rolling_conf" - confidence-weighted rolling average of probabilities
  "none"         - pass-through
"""

from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from utils.config import SMOOTHING_METHOD, SMOOTHING_N_WINDOWS

log = logging.getLogger(__name__)


def smooth_predictions(
    df: pd.DataFrame,
    le,
    method: str    = SMOOTHING_METHOD,
    n_windows: int = SMOOTHING_N_WINDOWS,
) -> pd.DataFrame:
    if len(df) == 0:
        return df

    classes   = list(le.classes_)
    prob_cols = [f"prob_{c}" for c in classes if f"prob_{c}" in df.columns]

    if method == "none" or n_windows <= 1:
        return df

    df = df.copy().sort_values("frame").reset_index(drop=True)

    if method == "median":
        df = _median_smooth(df, prob_cols, classes, n_windows)
    elif method == "majority":
        df = _majority_smooth(df, classes, n_windows)
    elif method == "rolling_conf":
        df = _rolling_conf_smooth(df, prob_cols, classes, n_windows)
    else:
        log.warning("Unknown smoothing method '%s', skipping.", method)

    return df


def _median_smooth(df, prob_cols, classes, n):
    for col in prob_cols:
        if col in df.columns:
            df[col] = median_filter(df[col].values.astype(float), size=n, mode="nearest")
    if prob_cols:
        probs = df[prob_cols].values
        idx   = np.argmax(probs, axis=1)
        df["label"]      = [classes[i] for i in idx]
        df["confidence"] = probs[np.arange(len(probs)), idx]
    return df


def _majority_smooth(df, classes, n):
    labels  = df["label"].tolist()
    n_rows  = len(labels)
    new_lbl = []
    for i in range(n_rows):
        start  = max(0, i - n // 2)
        end    = min(n_rows, i + n // 2 + 1)
        window = labels[start:end]
        new_lbl.append(Counter(window).most_common(1)[0][0])
    df["label"] = new_lbl
    for i, row in df.iterrows():
        lbl = row["label"]
        p   = row.get(f"prob_{lbl}", row.get("confidence", 0.5))
        df.at[i, "confidence"] = float(p)
    return df


def _rolling_conf_smooth(df, prob_cols, classes, n):
    half     = n // 2
    n_rows   = len(df)
    prob_arr = df[prob_cols].values.astype(float) if prob_cols else None
    if prob_arr is None:
        return df
    conf_arr  = df["confidence"].values.astype(float)
    new_probs = np.zeros_like(prob_arr)
    for i in range(n_rows):
        s = max(0, i - half)
        e = min(n_rows, i + half + 1)
        w = conf_arr[s:e]
        w = np.where(np.isnan(w), 0.0, w) + 1e-9
        w /= w.sum()
        new_probs[i] = (prob_arr[s:e] * w[:, None]).sum(axis=0)
    for j, col in enumerate(prob_cols):
        df[col] = new_probs[:, j]
    idx              = np.argmax(new_probs, axis=1)
    df["label"]      = [classes[i] for i in idx]
    df["confidence"] = new_probs[np.arange(len(new_probs)), idx]
    return df
