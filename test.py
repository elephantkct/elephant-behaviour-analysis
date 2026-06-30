"""
test.py
=======
Step-by-step diagnostic for the inference pipeline.
Run from the project root:
    python test.py
"""

import sys
import traceback
import json

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, ".")

from pathlib import Path
from config import ROOT, MODEL_DIR, POSE_DIR

POSE_CSV   = POSE_DIR / "video01_pose.csv"
MODEL_PATH = MODEL_DIR / "task1" / "task1_best_model.joblib"
LE_PATH    = MODEL_DIR / "task1" / "task1_label_encoder.joblib"
FEAT_PATH  = MODEL_DIR / "task1" / "task1_feature_names.json"
FPS        = 30.0

# ── Pre-flight: show resolved paths and confirm files exist ───────────────────
print("=== PATH CHECK ===")
print(f"ROOT      : {ROOT}")
print(f"MODEL_DIR : {MODEL_DIR}")
print(f"POSE_CSV  : {POSE_CSV}")
for label, p in [("model", MODEL_PATH), ("label_enc", LE_PATH),
                  ("feat_names", FEAT_PATH), ("pose_csv", POSE_CSV)]:
    status = "OK" if Path(p).exists() else "MISSING <<<"
    print(f"  {label:<12} {status}  {p}")


def section(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ── STEP 1: Raw CSV parsing ───────────────────────────────────────
section("STEP 1: Raw CSV parsing")
try:
    raw_check = pd.read_csv(POSE_CSV, header=[1, 2], index_col=0)
    raw_check.index.name = "frame"
    raw_check = raw_check.reset_index()
    print("columns type     :", type(raw_check.columns).__name__)
    print("is MultiIndex    :", isinstance(raw_check.columns, pd.MultiIndex))
    print("first 4 columns  :", list(raw_check.columns[:4]))
    print("shape            :", raw_check.shape)
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)


# ── STEP 2: load_dlc_csv ─────────────────────────────────────────
section("STEP 2: load_dlc_csv")
try:
    from feature_engine import load_dlc_csv, extract_frame_features, aggregate_window
    raw = load_dlc_csv(POSE_CSV)
    print("shape            :", raw.shape)
    print("columns sample   :", list(raw.columns[:8]))
    bc = raw["body_center_x"].dropna()
    print("body_center_x    :", f"{len(bc)} non-NaN frames out of {len(raw)}")
    print("body_center_x sample:", bc.head(3).tolist())
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)


# ── STEP 3: extract_frame_features ───────────────────────────────
section("STEP 3: extract_frame_features")
try:
    feat = extract_frame_features(raw, fps=FPS)
    print("shape            :", feat.shape)
    non_nan_per_row = feat.drop(columns=["frame", "video_id"], errors="ignore").notna().sum(axis=1)
    print("non-NaN cols/row (first 5):", non_nan_per_row.head(5).tolist())
    print("mean non-NaN cols/row     :", round(non_nan_per_row.mean(), 1))
    print("rows with 0 non-NaN cols  :", (non_nan_per_row == 0).sum())
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)


# ── STEP 4: aggregate_window (first window, no try/except) ───────
section("STEP 4: aggregate_window — first 30-frame window")
try:
    win = feat.iloc[:30]
    fd  = aggregate_window(win, fps=FPS)
    non_nan = sum(1 for v in fd.values() if not (isinstance(v, float) and np.isnan(v)))
    print("features produced:", len(fd))
    print("non-NaN features :", non_nan)
    print("NaN features     :", len(fd) - non_nan)
    sample = {k: round(v, 4) for k, v in list(fd.items())[:6] if isinstance(v, float)}
    print("sample values    :", sample)
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)


# ── STEP 5: Feature alignment against model feature list ─────────
section("STEP 5: Feature alignment")
try:
    feat_names = json.load(open(FEAT_PATH, encoding="utf-8"))
    print("model expects    :", len(feat_names), "features")

    fd_keys = set(fd.keys())
    model_keys = set(feat_names)
    missing_from_fd = model_keys - fd_keys
    extra_in_fd     = fd_keys - model_keys

    print("features produced by aggregate_window:", len(fd_keys))
    print("missing in aggregate output (will be NaN in X):", len(missing_from_fd))
    if missing_from_fd:
        print("  first 10 missing:", sorted(missing_from_fd)[:10])
    print("extra in aggregate output (ignored)  :", len(extra_in_fd))

    row = {f: fd.get(f, np.nan) for f in feat_names}
    X   = pd.DataFrame([row])[feat_names]
    nan_count = int(X.isna().sum().sum())
    print("NaN count in X   :", nan_count, "of", len(feat_names))
    print("NaN fraction     :", round(nan_count / len(feat_names) * 100, 1), "%")
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)


# ── STEP 6: model.predict_proba (no try/except) ──────────────────
section("STEP 6: model.predict_proba")
try:
    from model_utils import FoldBaggedModel  # noqa — required for joblib deserialization
    model = joblib.load(MODEL_PATH)
    le    = joblib.load(LE_PATH)
    print("model type       :", type(model).__name__)
    print("classes          :", list(le.classes_))

    probs = model.predict_proba(X)[0]
    pred  = int(np.argmax(probs))
    print("probabilities    :", {cls: round(float(p), 4) for cls, p in zip(le.classes_, probs)})
    print("prediction       :", le.inverse_transform([pred])[0])
    print()
    print("SUCCESS — pipeline works end to end for one window.")
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)
