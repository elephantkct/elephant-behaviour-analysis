"""
inference_engine.py
===================
Core inference logic shared by run_task1_from_video.py and batch_inference.py.

Handles:
  - Loading trained model artifacts
  - Frame feature extraction from pose CSV
  - Windowed prediction with per-class thresholds
  - Temporal smoothing
  - Risk score computation
  - Output generation (CSV, timeline PNG, summary JSON, annotated MP4)
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    MODEL_DIR, PREDICT_DIR, FPS, WINDOW_SIZE, STEP,
    TASK1_COLOR_MAP, TASK6_COLOR_MAP,
    TASK1_BGR, TASK6_BGR,
    TASK1_THRESHOLDS, TASK6_THRESHOLDS,
    RISK_SCORE_MAP,
    SMOOTHING_METHOD, SMOOTHING_N_WINDOWS,
)
from feature_engine import load_dlc_csv, extract_frame_features, aggregate_window
from model_utils import FoldBaggedModel   # noqa: F401 — required for joblib.load() deserialization
from smoother import smooth_predictions

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    log.warning("OpenCV not found — video annotation will be skipped.")


# ─── ARTIFACT LOADING ────────────────────────────────────────────────────────

def load_artifacts(task_name: str, model_dir: Optional[Path] = None):
    """
    Load model, label encoder, feature names, and per-class thresholds
    for the given task.

    Args:
        task_name:  "task1" or "task6"
        model_dir:  Override directory; defaults to config.MODEL_DIR

    Returns:
        (model, label_encoder, feature_names: list, thresholds: dict)
    """
    mdir = Path(model_dir or MODEL_DIR) / task_name

    model_path  = mdir / f"{task_name}_best_model.joblib"
    le_path     = mdir / f"{task_name}_label_encoder.joblib"
    feat_path   = mdir / f"{task_name}_feature_names.json"
    thresh_path = mdir / f"{task_name}_thresholds.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            f"Run train_pipeline.py first."
        )

    model     = joblib.load(model_path)
    le        = joblib.load(le_path)
    feat_names = json.load(open(feat_path, encoding="utf-8"))

    # Load saved thresholds if available, else use config defaults
    if thresh_path.exists():
        thresholds = json.load(open(thresh_path, encoding="utf-8"))
        log.info(f"  Loaded thresholds: { {k: f'{v:.2f}' for k, v in thresholds.items()} }")
    else:
        thresholds = TASK1_THRESHOLDS if task_name == "task1" else TASK6_THRESHOLDS
        log.info(f"  Using default thresholds for {task_name}")

    log.info(f"  Loaded {task_name}: {type(model).__name__}  classes={list(le.classes_)}")
    return model, le, feat_names, thresholds


# ─── THRESHOLD PREDICTION ────────────────────────────────────────────────────

def _threshold_predict(probs: np.ndarray, le, thresholds: dict) -> int:
    """Return the class index that wins after per-class threshold scaling."""
    scaled = np.array([
        probs[i] / (thresholds.get(cls, 0.5) + 1e-9)
        for i, cls in enumerate(le.classes_)
    ])
    return int(np.argmax(scaled))


# ─── RISK SCORE ──────────────────────────────────────────────────────────────

def _risk_score(probs: np.ndarray, le) -> float:
    """Continuous 0–1 risk score as probability-weighted sum of risk weights."""
    return float(sum(
        RISK_SCORE_MAP.get(str(le.inverse_transform([i])[0]), 0.0) * float(probs[i])
        for i in range(len(le.classes_))
    ))


# ─── PREDICTION ──────────────────────────────────────────────────────────────

def predict_video(
    pose_csv:    str | Path,
    model,
    le,
    feat_names:  list,
    thresholds:  dict,
    fps:         float     = FPS,
    window_size: int       = WINDOW_SIZE,
    step:        int       = STEP,
    smooth_method: str     = SMOOTHING_METHOD,
    smooth_n:    int       = SMOOTHING_N_WINDOWS,
) -> pd.DataFrame:
    """
    Run sliding-window prediction on a pose CSV.

    Returns a DataFrame with one row per frame containing:
        frame, label, confidence, risk_score, prob_{class}, ...
    """
    raw  = load_dlc_csv(str(pose_csv))
    feat = extract_frame_features(raw, fps=fps)
    feat["video_id"] = Path(pose_csv).stem

    frames  = feat["frame"].values
    f_min   = int(frames.min())
    f_max   = int(frames.max())

    # Identify which expected features are vision-derived (not produced by aggregate_window).
    # At inference time we fill them with 0.0, consistent with training behaviour when
    # a video had no vision CSV (fuse_features.py fills missing vision rows with 0.0).
    vis_feat_names = [f for f in feat_names if f.startswith("vis_")]
    if vis_feat_names:
        log.warning(
            f"[inference] {len(vis_feat_names)} vision features will be filled with 0.0 "
            f"(vision_engine.py was not run at inference). "
            f"Risk scores may be less accurate. Run vision_engine.py --video <path> to fix."
        )

    # Spurious person features: always fill with 0 (no person at inference = no shortcut signal)
    person_feats = [f for f in feat_names if "person" in f]

    window_records: list[dict] = []
    _vis_warned = True  # already warned above

    for start in range(f_min, f_max - window_size + 1, step):
        end = start + window_size - 1
        win = feat[(feat["frame"] >= start) & (feat["frame"] <= end)]
        if len(win) < int(window_size * 0.6):
            continue

        try:
            fd = aggregate_window(win, fps=fps)
        except Exception as e:
            log.debug(f"Window agg failed {start}-{end}: {e}")
            continue

        # Fill vision features with 0.0 (not NaN) to match training-time distribution
        for vf in vis_feat_names:
            fd.setdefault(vf, 0.0)

        row = {f: fd.get(f, np.nan) for f in feat_names}
        X   = pd.DataFrame([row])[feat_names]

        try:
            probs = model.predict_proba(X)[0]
        except Exception as e:
            log.debug(f"predict_proba failed: {e}")
            continue

        pred  = _threshold_predict(probs, le, thresholds)
        lbl   = le.inverse_transform([pred])[0]
        conf  = float(probs[pred])
        risk  = _risk_score(probs, le)

        window_records.append({
            "window_start": start,
            "window_end":   end,
            "center_frame": (start + end) // 2,
            "label":        lbl,
            "confidence":   conf,
            "risk_score":   round(risk, 4),
            **{f"prob_{cls}": float(probs[i]) for i, cls in enumerate(le.classes_)},
        })

    if not window_records:
        log.warning(f"No predictions generated for {pose_csv}")
        return pd.DataFrame()

    df_win = pd.DataFrame(window_records)

    # Expand windows → frame-level by majority vote
    frame_map: dict[int, list] = {}
    for _, r in df_win.iterrows():
        for f in range(int(r["window_start"]), int(r["window_end"]) + 1):
            frame_map.setdefault(f, []).append(r)

    frame_rows = []
    for frm in sorted(frame_map):
        votes   = frame_map[frm]
        from collections import Counter
        lbl     = Counter(v["label"] for v in votes).most_common(1)[0][0]
        conf    = float(np.mean([v["confidence"] for v in votes]))
        risk    = float(np.mean([v["risk_score"]  for v in votes]))
        probs   = {cls: float(np.mean([v[f"prob_{cls}"] for v in votes]))
                   for cls in le.classes_}
        frame_rows.append({
            "frame":      frm,
            "label":      lbl,
            "confidence": conf,
            "risk_score": risk,
            **{f"prob_{cls}": probs[cls] for cls in le.classes_},
        })

    df_frames = pd.DataFrame(frame_rows)

    # Temporal smoothing
    if smooth_method != "none":
        df_frames = smooth_predictions(df_frames, le, smooth_method, smooth_n)

    return df_frames


# ─── SUMMARY ─────────────────────────────────────────────────────────────────

def compute_summary(df: pd.DataFrame, fps: float, task_name: str, video_name: str) -> dict:
    """Build summary statistics dict from a frame-level prediction DataFrame."""
    if len(df) == 0:
        return {}

    n      = len(df)
    counts = df["label"].value_counts().to_dict()

    # Risk transitions: count how many times the risk level changes
    labels = df["label"].tolist()
    transitions = sum(1 for a, b in zip(labels, labels[1:]) if a != b)

    # Segment durations: find contiguous runs
    segments = []
    cur_lbl  = labels[0]
    cur_len  = 1
    for lbl in labels[1:]:
        if lbl == cur_lbl:
            cur_len += 1
        else:
            segments.append({"label": cur_lbl, "frames": cur_len, "seconds": round(cur_len / fps, 2)})
            cur_lbl = lbl
            cur_len = 1
    segments.append({"label": cur_lbl, "frames": cur_len, "seconds": round(cur_len / fps, 2)})

    return {
        "task":             task_name,
        "video":            video_name,
        "total_frames":     int(n),
        "total_seconds":    round(n / fps, 2),
        "label_counts":     counts,
        "label_fractions":  {k: round(v / n, 4) for k, v in counts.items()},
        "label_seconds":    {k: round(v / fps, 2) for k, v in counts.items()},
        "mean_confidence":  round(float(df["confidence"].mean()), 4),
        "mean_risk_score":  round(float(df["risk_score"].mean()), 4) if "risk_score" in df.columns else None,
        "peak_risk_score":  round(float(df["risk_score"].max()), 4) if "risk_score" in df.columns else None,
        "risk_transitions": int(transitions),
        "segments":         segments,
    }


# ─── TERMINAL REPORT ─────────────────────────────────────────────────────────

def print_report(summary: dict):
    if not summary:
        return
    print("\n" + "═" * 70)
    print(f"  {summary['task'].upper()} — {summary['video']}")
    print("═" * 70)
    print(f"  Duration:         {summary['total_seconds']:.1f}s  ({summary['total_frames']} frames)")
    print(f"  Mean confidence:  {summary['mean_confidence']:.1%}")
    if summary.get("mean_risk_score") is not None:
        print(f"  Mean risk score:  {summary['mean_risk_score']:.3f}/1.0")
        print(f"  Peak risk score:  {summary['peak_risk_score']:.3f}/1.0")
    print(f"  Risk transitions: {summary['risk_transitions']}")
    print()
    print(f"  {'Label':<22}  {'Frames':>7}  {'Time (s)':>9}  {'Share':>7}")
    print("  " + "─" * 52)
    for lbl, cnt in summary["label_counts"].items():
        frac = summary["label_fractions"].get(lbl, 0)
        sec  = summary["label_seconds"].get(lbl, 0)
        bar  = "█" * int(frac * 20) + "░" * (20 - int(frac * 20))
        print(f"  {lbl:<22}  {cnt:>7}  {sec:>9.1f}  {frac:>6.1%}  {bar}")
    print("═" * 70 + "\n")


# ─── TIMELINE PLOT ───────────────────────────────────────────────────────────

def plot_timeline(
    df: pd.DataFrame,
    le,
    task_name: str,
    fps: float,
    video_name: str,
    out_path: str | Path,
):
    cmap    = TASK1_COLOR_MAP if "task1" in task_name else TASK6_COLOR_MAP
    classes = list(le.classes_)
    times   = df["frame"].values / fps

    fig, axes = plt.subplots(
        4, 1, figsize=(22, 13),
        gridspec_kw={"height_ratios": [3, 1.4, 1.2, 1.2]}
    )
    ax1, ax2, ax3, ax4 = axes

    # Probability bands
    for cls in classes:
        pc = f"prob_{cls}"
        if pc in df.columns:
            col = cmap.get(cls, "#888")
            ax1.fill_between(times, 0, df[pc].values, alpha=0.38, color=col, label=cls)
            ax1.plot(times, df[pc].values, color=col, lw=0.9)
    ax1.axhline(0.5, color="black", ls="--", lw=0.6, alpha=0.35)
    ax1.set_ylim(-0.05, 1.15)
    ax1.set_ylabel("Class Probability")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title(f"Behavior Predictions — {video_name}  [{task_name}]",
                  fontsize=13, fontweight="bold")
    ax1.grid(axis="x", alpha=0.2)

    # Label bar
    prev, seg_s = None, times[0] if len(times) else 0
    for t, lbl in zip(times, df["label"].values):
        if lbl != prev:
            if prev is not None:
                ax2.axvspan(seg_s, t, color=cmap.get(prev, "#888"), alpha=0.80)
            seg_s = t
            prev  = lbl
    if prev is not None and len(times):
        ax2.axvspan(seg_s, times[-1], color=cmap.get(prev, "#888"), alpha=0.80)
    patches = [mpatches.Patch(color=cmap.get(c, "#888"), label=c) for c in classes]
    ax2.legend(handles=patches, loc="upper right", fontsize=8)
    ax2.set_yticks([])
    ax2.set_ylabel("Label")
    ax2.grid(axis="x", alpha=0.2)

    # Risk score
    if "risk_score" in df.columns:
        rs = df["risk_score"].values
        ax3.fill_between(times, 0, rs, alpha=0.32, color="#E74C3C")
        ax3.plot(times, rs, color="#C0392B", lw=0.8)
        ax3.axhline(0.6, color="red", ls="--", lw=0.7, alpha=0.6, label="High-risk threshold")
        ax3.set_ylim(0, 1.1)
        ax3.set_ylabel("Risk Score")
        ax3.legend(fontsize=8)
        ax3.grid(alpha=0.2)

    # Confidence
    ax4.plot(times, df["confidence"].values, color="#2C3E50", lw=0.8)
    ax4.fill_between(times, 0, df["confidence"].values, alpha=0.14, color="#2C3E50")
    ax4.set_ylim(0, 1.1)
    ax4.set_ylabel("Confidence")
    ax4.set_xlabel("Time (seconds)")
    ax4.grid(alpha=0.2)

    x_lim = (times[0] if len(times) else 0, times[-1] if len(times) else 1)
    for ax in axes:
        ax.set_xlim(*x_lim)

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close()
    log.info(f"  Timeline → {out_path}")


# ─── VIDEO ANNOTATION ────────────────────────────────────────────────────────

def annotate_video(
    video_path: str | Path,
    df:         pd.DataFrame,
    task_name:  str,
    out_path:   str | Path,
    fps:        float = FPS,
) -> Optional[str]:
    """
    Write an annotated MP4 with overlay labels and a risk bar.
    Returns the output path or None if OpenCV is unavailable.
    """
    if not HAS_CV2:
        log.warning("OpenCV not available — skipping video annotation")
        return None

    bgr_map  = TASK1_BGR if "task1" in task_name else TASK6_BGR
    frame_lk = {
        int(r["frame"]): (r["label"], r["confidence"], r.get("risk_score", 0.0))
        for _, r in df.iterrows()
    }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.warning(f"Cannot open video: {video_path}")
        return None

    W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vfps = cap.get(cv2.CAP_PROP_FPS) or fps
    four = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), four, vfps, (W, H))

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        lbl, conf, risk = frame_lk.get(idx, ("unknown", 0.0, 0.0))
        color = bgr_map.get(lbl, (128, 128, 128))

        # Translucent header
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (W, 68), color, -1)
        frame = cv2.addWeighted(overlay, 0.58, frame, 0.42, 0)

        tag = "CONFLICT" if "task1" in task_name else "MUSTH"
        cv2.putText(frame, f"{tag}: {lbl.upper()}", (12, 38),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Conf: {conf:.0%}  Risk: {risk:.2f}", (12, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Frame {idx}", (W - 165, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

        # Bottom risk bar
        if "task1" in task_name:
            bar_w = int(risk * W)
            bar_c = (0, 200, 0) if risk < 0.4 else (0, 165, 255) if risk < 0.7 else (0, 0, 220)
            cv2.rectangle(frame, (0, H - 10), (bar_w, H), bar_c, -1)

        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()
    log.info(f"  Annotated video → {out_path}")
    return str(out_path)


# ─── FULL INFERENCE PIPELINE ─────────────────────────────────────────────────

def run_inference(
    task_name:     str,
    pose_csv:      str | Path,
    video_path:    Optional[str | Path] = None,
    out_dir:       Optional[str | Path] = None,
    fps:           float                = FPS,
    window_size:   int                  = WINDOW_SIZE,
    step:          int                  = STEP,
    model_dir:     Optional[Path]       = None,
    smooth_method: str                  = SMOOTHING_METHOD,
    smooth_n:      int                  = SMOOTHING_N_WINDOWS,
    annotate:      bool                 = True,
) -> dict:
    """
    Full inference pipeline from pose CSV to all outputs.

    Returns a dict with paths to all generated files and the summary dict.
    """
    pose_csv   = Path(pose_csv)
    video_name = pose_csv.stem.replace("_pose", "")
    out_dir    = Path(out_dir or PREDICT_DIR) / video_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load artifacts
    model, le, feat_names, thresholds = load_artifacts(task_name, model_dir)

    # Predict
    df = predict_video(
        pose_csv, model, le, feat_names, thresholds,
        fps=fps, window_size=window_size, step=step,
        smooth_method=smooth_method, smooth_n=smooth_n,
    )

    if len(df) == 0:
        return {"error": "No predictions generated", "video": video_name}

    # Compute summary
    summary = compute_summary(df, fps, task_name, video_name)
    print_report(summary)

    # Save CSV
    csv_out = out_dir / f"{video_name}_{task_name}_predictions.csv"
    df.to_csv(csv_out, index=False)

    # Save timeline
    tl_out = out_dir / f"{video_name}_{task_name}_timeline.png"
    plot_timeline(df, le, task_name, fps, video_name, tl_out)

    # Save summary
    sj_out = out_dir / f"{video_name}_{task_name}_summary.json"
    with open(sj_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Annotate video
    vid_out = None
    if annotate and video_path is not None and Path(video_path).exists():
        vid_out = out_dir / f"{video_name}_{task_name}_annotated.mp4"
        annotate_video(video_path, df, task_name, vid_out, fps)

    return {
        "predictions_csv": str(csv_out),
        "timeline_png":    str(tl_out),
        "summary_json":    str(sj_out),
        "annotated_video": str(vid_out) if vid_out else None,
        "summary":         summary,
    }
