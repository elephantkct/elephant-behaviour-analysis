"""
feature_engine.py
=================
Upgraded feature engine for elephant behavior analysis.

Features cover every category requested:
  Head   : velocity, acceleration, direction, turn rate
  Trunk  : length, extension ratio, swing amplitude/frequency, velocity, acceleration
  Ears   : span, asymmetry, flap rate
  Body   : speed, acceleration, orientation, angular velocity
  Feet   : stride length proxy, step frequency, gait symmetry, walking speed
  Tail   : motion amplitude, velocity
  Geometry: head-body distance, head-trunk angle, trunk-body angle, ear-body angle,
            foot-body distances
  Window stats: mean, std, min, max, range, slope, median, iqr for every signal

Confidence-aware: DLC keypoints below MIN_LIKELIHOOD are masked to NaN.
NaN propagation is handled so low-confidence frames do not corrupt windows.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.spatial import ConvexHull
from scipy.stats import iqr as scipy_iqr
from scipy.stats import skew as scipy_skew

from config import BODYPARTS, MIN_LIKELIHOOD, FPS

warnings.filterwarnings("ignore")


# ─── SMALL UTILITIES ─────────────────────────────────────────────────────────

def _f(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _diff(arr: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """First derivative, NaN-prepended."""
    return np.diff(_f(arr), prepend=np.nan) / dt


def _dist(x1, y1, x2, y2) -> np.ndarray:
    return np.sqrt((_f(x1) - _f(x2)) ** 2 + (_f(y1) - _f(y2)) ** 2)


def _angle_deg(dx, dy) -> np.ndarray:
    return np.degrees(np.arctan2(_f(dy), _f(dx)))


def _angle_between(ax, ay, bx, by) -> np.ndarray:
    """Signed angle from vector A to vector B in degrees (−180 to 180)."""
    a = np.degrees(np.arctan2(_f(ay), _f(ax)))
    b = np.degrees(np.arctan2(_f(by), _f(bx)))
    return (a - b + 180.0) % 360.0 - 180.0


def _col(df: pd.DataFrame, part: str, coord: str, n: int) -> np.ndarray:
    c = f"{part}_{coord}"
    return df[c].astype(float).values if c in df.columns else np.full(n, np.nan)


# ─── WINDOW STATISTICS ───────────────────────────────────────────────────────

def _stats(arr, prefix: str) -> Dict[str, float]:
    """Full 9-statistic window summary."""
    a = _f(arr)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return {f"{prefix}_{s}": np.nan
                for s in ("mean", "std", "min", "max", "range",
                           "slope", "median", "iqr", "skew")}
    x     = np.arange(len(a))
    slope = float(np.polyfit(x, a, 1)[0]) if len(a) >= 2 else 0.0
    return {
        f"{prefix}_mean":   float(np.mean(a)),
        f"{prefix}_std":    float(np.std(a)),
        f"{prefix}_min":    float(np.min(a)),
        f"{prefix}_max":    float(np.max(a)),
        f"{prefix}_range":  float(np.max(a) - np.min(a)),
        f"{prefix}_slope":  slope,
        f"{prefix}_median": float(np.median(a)),
        f"{prefix}_iqr":    float(scipy_iqr(a)),
        f"{prefix}_skew":   float(scipy_skew(a)) if len(a) >= 3 else 0.0,
    }


def _short_stats(arr, prefix: str) -> Dict[str, float]:
    """3-statistic compact summary for less important signals."""
    a = _f(arr)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return {f"{prefix}_{s}": np.nan for s in ("mean", "std", "max")}
    return {
        f"{prefix}_mean": float(np.mean(a)),
        f"{prefix}_std":  float(np.std(a)),
        f"{prefix}_max":  float(np.max(a)),
    }


def _circ_stats(arr, prefix: str) -> Dict[str, float]:
    """Circular (directional) statistics."""
    a = _f(arr)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return {f"{prefix}_{s}": np.nan
                for s in ("mean", "std", "sin_mean", "cos_mean", "resultant")}
    rad = np.deg2rad(a)
    s_m = float(np.mean(np.sin(rad)))
    c_m = float(np.mean(np.cos(rad)))
    res = float(np.sqrt(s_m ** 2 + c_m ** 2))
    return {
        f"{prefix}_mean":      float(np.degrees(np.arctan2(s_m, c_m))),
        f"{prefix}_std":       float(np.sqrt(max(0.0, -2.0 * np.log(max(res, 1e-9))))),
        f"{prefix}_sin_mean":  s_m,
        f"{prefix}_cos_mean":  c_m,
        f"{prefix}_resultant": res,
    }


# ─── SIGNAL ANALYSIS HELPERS ─────────────────────────────────────────────────

def _autocorr_lag1(signal) -> float:
    s = _f(signal); s = s[~np.isnan(s)]
    if len(s) < 4 or np.std(s) < 1e-9:
        return 0.0
    return float(np.corrcoef(s[:-1], s[1:])[0, 1])


def _dominant_freq(signal, fps: float = FPS) -> Tuple[float, float]:
    s = _f(signal); s = s[~np.isnan(s)]
    if len(s) < 8:
        return 0.0, 0.0
    s -= np.mean(s)
    spec  = np.abs(np.fft.rfft(s))
    freqs = np.fft.rfftfreq(len(s), d=1.0 / fps)
    if len(spec) <= 1 or np.max(spec) < 1e-9:
        return 0.0, 0.0
    spec[0] = 0.0
    idx   = int(np.argmax(spec))
    p     = spec / (np.sum(spec) + 1e-9)
    p     = p[p > 0]
    ent   = float(-np.sum(p * np.log(p + 1e-9)))
    return float(freqs[idx]), ent


def _burst_stats(speed) -> Tuple[int, float, float]:
    s = np.nan_to_num(_f(speed), nan=0.0)
    if len(s) == 0:
        return 0, 0.0, 0.0
    thr   = s.mean() + 1.5 * s.std()
    above = (s > thr).astype(int)
    d     = np.diff(above, prepend=0, append=0)
    onsets  = np.where(d == 1)[0]
    offsets = np.where(d == -1)[0]
    n = len(onsets)
    if n == 0:
        return 0, 0.0, 0.0
    dur = float(np.mean(np.maximum(1, offsets - onsets)))
    cv  = float(np.std(np.diff(onsets)) / (np.mean(np.diff(onsets)) + 1e-9)) if n > 1 else 0.0
    return int(n), dur, cv


def _swing_amplitude(signal) -> float:
    s = _f(signal); s = s[~np.isnan(s)]
    if len(s) < 4:
        return 0.0
    peaks, _  = find_peaks(s,  height=np.nanmean(s))
    troughs,_ = find_peaks(-s, height=-np.nanmean(s))
    if len(peaks) == 0 or len(troughs) == 0:
        return float(np.std(s)) * 2.0
    return float(np.mean(s[peaks]) - np.mean(s[troughs]))


def _swing_freq(signal, fps: float) -> float:
    s = _f(signal); s = s[~np.isnan(s)]
    if len(s) < 8:
        return 0.0
    peaks, _ = find_peaks(s - s.mean(), height=0.0, distance=max(1, int(fps * 0.15)))
    return float(len(peaks) / (len(s) / fps))


def _safe_corr(a, b) -> float:
    a = _f(a); b = _f(b)
    mask = ~(np.isnan(a) | np.isnan(b))
    if mask.sum() < 5:
        return 0.0
    x, y = a[mask], b[mask]
    if np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _straightness(x, y) -> float:
    x = _f(x); y = _f(y)
    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]; y = y[mask]
    if len(x) < 2:
        return np.nan
    total = float(np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)))
    net   = float(np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2))
    return net / (total + 1e-9)


def _remove_jumps(arr: np.ndarray, max_jump: float = 250.0) -> np.ndarray:
    """Set keypoint positions where frame-to-frame displacement is physically impossible to NaN."""
    arr = arr.copy()
    for i in range(1, len(arr)):
        if not np.isnan(arr[i]) and not np.isnan(arr[i - 1]):
            if abs(arr[i] - arr[i - 1]) > max_jump:
                arr[i] = np.nan
    return arr


def _interpolate_short_gaps(arr: np.ndarray, max_gap: int = 4) -> np.ndarray:
    """Linear interpolation for NaN gaps shorter than max_gap frames; longer gaps stay NaN."""
    if not np.isnan(arr).any():
        return arr
    arr = arr.copy()
    nans = np.isnan(arr)
    indices = np.arange(len(arr))
    valid = ~nans
    if valid.sum() < 2:
        return arr
    arr_interp = np.interp(indices, indices[valid], arr[valid])
    i = 0
    while i < len(arr):
        if nans[i]:
            j = i
            while j < len(arr) and nans[j]:
                j += 1
            if (j - i) <= max_gap:
                arr[i:j] = arr_interp[i:j]
            i = j
        else:
            i += 1
    return arr


# ─── DLC CSV LOADER ──────────────────────────────────────────────────────────

def load_dlc_csv(filepath: str) -> pd.DataFrame:
    """
    Robust DLC CSV loader supporting DLC 2.x and 3.x header formats.
    Output: DataFrame with columns frame, {part}_x, {part}_y, {part}_likelihood
    Low-confidence keypoints are masked to NaN.
    """
    fp = str(filepath)
    try:
        raw = pd.read_csv(fp, header=[1, 2], index_col=0)
    except Exception:
        try:
            raw = pd.read_csv(fp, header=[0, 1], index_col=0)
        except Exception:
            raw = pd.read_csv(fp)

    raw.index.name = "frame"
    raw = raw.reset_index()

    # Flatten MultiIndex or stringified tuple columns
    flat = ["frame"]
    if isinstance(raw.columns, pd.MultiIndex):
        for part, coord in raw.columns[1:]:
            flat.append(f"{part}_{coord}")
    else:
        for c in raw.columns[1:]:
            s = str(c)
            # Handle "(part, coord)" strings from some DLC versions
            if s.startswith("(") and "," in s:
                parts = s.strip("()").split(",")
                flat.append(f"{parts[0].strip().strip(chr(39))}_"
                            f"{parts[1].strip().strip(chr(39))}")
            else:
                flat.append(s)
    raw.columns = flat

    # Numeric frame index
    raw["frame"] = pd.to_numeric(raw["frame"], errors="coerce")
    raw = raw.dropna(subset=["frame"])
    raw["frame"] = raw["frame"].astype(int)
    raw = raw.sort_values("frame").reset_index(drop=True)

    # Fill missing body part columns with NaN
    for part in BODYPARTS:
        for coord in ("x", "y", "likelihood"):
            c = f"{part}_{coord}"
            if c not in raw.columns:
                raw[c] = np.nan

    # Confidence masking — NaN out low-likelihood keypoints
    for part in BODYPARTS:
        lk   = raw[f"{part}_likelihood"].astype(float).values
        mask = lk < MIN_LIKELIHOOD
        raw.loc[mask, f"{part}_x"] = np.nan
        raw.loc[mask, f"{part}_y"] = np.nan

    # Remove impossible jumps then fill short gaps per part
    for part in BODYPARTS:
        for coord in ("x", "y"):
            col = f"{part}_{coord}"
            arr = raw[col].astype(float).values
            arr = _remove_jumps(arr)
            arr = _interpolate_short_gaps(arr)
            raw[col] = arr

    return raw


# ─── FRAME-LEVEL FEATURES ────────────────────────────────────────────────────

def extract_frame_features(df: pd.DataFrame, fps: float = FPS) -> pd.DataFrame:
    """
    Compute per-frame kinematic and geometric features.
    Returns a DataFrame with one row per frame.
    All features are NaN-safe.
    """
    df  = df.copy().sort_values("frame").reset_index(drop=True)
    n   = len(df)
    dt  = 1.0 / fps
    out = pd.DataFrame({"frame": df["frame"].values})

    def c(part, coord):
        return _col(df, part, coord, n)

    # ── Per-part kinematics ──────────────────────────────────────────────────
    for part in BODYPARTS:
        x  = c(part, "x")
        y  = c(part, "y")
        lk = c(part, "likelihood")

        dx    = _diff(x, dt)
        dy    = _diff(y, dt)
        speed = np.sqrt(dx**2 + dy**2)
        accel = np.abs(_diff(speed, dt))
        jerk  = np.abs(_diff(accel, dt))
        direction = _angle_deg(np.nan_to_num(dx), np.nan_to_num(dy))

        # Turn rate = absolute change in direction per second
        # Wrap angle difference to [-180,180] BEFORE dividing by dt
        raw_dir_diff = np.diff(direction, prepend=np.nan)
        raw_dir_diff = (raw_dir_diff + 180.0) % 360.0 - 180.0
        dir_diff = np.abs(raw_dir_diff) / dt

        out[f"{part}_x"]          = x
        out[f"{part}_y"]          = y
        out[f"{part}_likelihood"] = lk
        out[f"{part}_present"]    = (~np.isnan(x) & ~np.isnan(y)).astype(float)
        out[f"{part}_speed"]      = speed
        out[f"{part}_accel"]      = accel
        out[f"{part}_jerk"]       = jerk
        out[f"{part}_dir"]        = direction
        out[f"{part}_turn_rate"]  = dir_diff

    # ── Body center and global motion ────────────────────────────────────────
    xs = np.stack([c(p, "x") for p in BODYPARTS], axis=1)
    ys = np.stack([c(p, "y") for p in BODYPARTS], axis=1)

    bx = c("body_center", "x")
    by = c("body_center", "y")
    fb_cx = np.nanmean(xs, axis=1)
    fb_cy = np.nanmean(ys, axis=1)
    body_cx = np.where(np.isnan(bx), fb_cx, bx)
    body_cy = np.where(np.isnan(by), fb_cy, by)

    body_speed = np.sqrt(_diff(body_cx, dt)**2 + _diff(body_cy, dt)**2)
    body_accel = np.abs(_diff(body_speed, dt))

    # Body orientation angle (head → tail axis)
    b_dx = c("head", "x") - c("tail_base", "x")
    b_dy = c("head", "y") - c("tail_base", "y")
    body_angle = _angle_deg(b_dx, b_dy)
    body_ang_vel = np.abs(_diff(body_angle, dt))
    body_ang_vel = np.where(body_ang_vel > 180.0 * fps, np.nan, body_ang_vel)

    out["body_cx"]       = body_cx
    out["body_cy"]       = body_cy
    out["body_speed"]    = body_speed
    out["body_accel"]    = body_accel
    out["body_angle"]    = body_angle
    out["body_ang_vel"]  = body_ang_vel
    out["num_visible_parts"] = np.sum(~np.isnan(xs) & ~np.isnan(ys), axis=1)
    out["mean_likelihood"]   = np.nanmean(
        np.stack([c(p, "likelihood") for p in BODYPARTS], axis=1), axis=1
    )

    # ── Body scale (robust to missing parts) ────────────────────────────────
    x_min = np.nanmin(xs, axis=1); x_max = np.nanmax(xs, axis=1)
    y_min = np.nanmin(ys, axis=1); y_max = np.nanmax(ys, axis=1)
    bbox_w    = x_max - x_min
    bbox_h    = y_max - y_min
    bbox_area = bbox_w * bbox_h
    bbox_diag = np.sqrt(bbox_w**2 + bbox_h**2)
    body_scale = np.where(bbox_diag <= 1e-9,
                          np.nanmedian(bbox_diag[bbox_diag > 1e-9]) if np.any(bbox_diag > 1e-9) else 1.0,
                          bbox_diag)

    out["bbox_width"]  = bbox_w
    out["bbox_height"] = bbox_h
    out["bbox_area"]   = bbox_area
    out["bbox_diag"]   = bbox_diag
    out["bbox_aspect"] = bbox_w / (bbox_h + 1e-9)

    # Hull
    hull_areas, hull_perim = [], []
    for i in range(n):
        pts = np.column_stack([xs[i], ys[i]])
        pts = pts[~np.isnan(pts).any(axis=1)]
        if len(pts) < 3:
            hull_areas.append(np.nan); hull_perim.append(np.nan)
        else:
            try:
                h = ConvexHull(pts)
                hull_areas.append(float(h.volume))
                hull_perim.append(float(h.area))
            except Exception:
                hull_areas.append(np.nan); hull_perim.append(np.nan)

    out["hull_area"]        = np.array(hull_areas)
    out["hull_perimeter"]   = np.array(hull_perim)
    out["hull_compactness"] = out["hull_area"] / (bbox_area + 1e-9)
    out["hull_extent"]      = out["hull_perimeter"] / (bbox_diag + 1e-9)

    # ── Pairwise distances ───────────────────────────────────────────────────
    PAIRS = [
        ("head",          "trunk_base"),
        ("trunk_base",    "trunk_tip"),
        ("head",          "trunk_tip"),
        ("head",          "left_ear"),
        ("head",          "right_ear"),
        ("left_ear",      "right_ear"),
        ("front_left_foot","front_right_foot"),
        ("rear_left_foot", "rear_right_foot"),
        ("front_left_foot","rear_left_foot"),
        ("front_right_foot","rear_right_foot"),
        ("body_center",   "head"),
        ("body_center",   "tail_base"),
        ("body_center",   "trunk_base"),
        ("body_center",   "trunk_tip"),
        ("head",          "tail_base"),
        ("body_center",   "front_left_foot"),
        ("body_center",   "front_right_foot"),
        ("body_center",   "rear_left_foot"),
        ("body_center",   "rear_right_foot"),
    ]
    for p1, p2 in PAIRS:
        d = _dist(c(p1,"x"), c(p1,"y"), c(p2,"x"), c(p2,"y"))
        key = f"dist_{p1}_{p2}"
        out[key]             = d
        out[f"{key}_norm"]   = d / (body_scale + 1e-9)

    # ── Trunk features ───────────────────────────────────────────────────────
    trunk_dx  = c("trunk_tip","x") - c("trunk_base","x")
    trunk_dy  = c("trunk_tip","y") - c("trunk_base","y")
    trunk_len = np.sqrt(trunk_dx**2 + trunk_dy**2)
    head_trunk_base_len = _dist(c("head","x"),c("head","y"), c("trunk_base","x"),c("trunk_base","y"))
    max_trunk = np.where(head_trunk_base_len > 1e-9, head_trunk_base_len, body_scale)

    out["trunk_length"]          = trunk_len
    out["trunk_length_norm"]     = trunk_len / (body_scale + 1e-9)
    out["trunk_extension_ratio"] = trunk_len / (max_trunk + 1e-9)
    out["trunk_axis_angle"]      = _angle_deg(trunk_dx, trunk_dy)
    out["trunk_axis_rate"]       = np.abs(_diff(out["trunk_axis_angle"].values, dt))

    # Trunk swing (lateral relative to body axis)
    trunk_rel_x = c("trunk_tip","x") - body_cx
    trunk_rel_y = body_cy - c("trunk_tip","y")  # positive = above body center
    out["trunk_tip_rel_x"] = trunk_rel_x
    out["trunk_tip_rel_y"] = trunk_rel_y

    # Trunk angles
    head_to_base_dx = c("trunk_base","x") - c("head","x")
    head_to_base_dy = c("trunk_base","y") - c("head","y")
    out["trunk_bend_angle"]       = np.abs(_angle_between(head_to_base_dx, head_to_base_dy, trunk_dx, trunk_dy))
    out["head_to_trunk_tip_angle"]= _angle_deg(c("trunk_tip","x") - c("head","x"),
                                               c("trunk_tip","y") - c("head","y"))
    out["trunk_body_angle"]       = np.abs(_angle_between(trunk_dx, trunk_dy, b_dx, b_dy))

    # ── Ear features ─────────────────────────────────────────────────────────
    ear_dx = c("right_ear","x") - c("left_ear","x")
    ear_dy = c("right_ear","y") - c("left_ear","y")
    ear_span = np.sqrt(ear_dx**2 + ear_dy**2)

    # Asymmetry: difference in distance from each ear to head
    ear_l_dist = _dist(c("left_ear","x"),  c("left_ear","y"),  c("head","x"), c("head","y"))
    ear_r_dist = _dist(c("right_ear","x"), c("right_ear","y"), c("head","x"), c("head","y"))
    ear_asymmetry = np.abs(ear_l_dist - ear_r_dist) / (ear_span + 1e-9)

    # Ear-body angle
    ear_body_angle = np.abs(_angle_between(ear_dx, ear_dy, b_dx, b_dy))

    out["ear_span"]          = ear_span
    out["ear_span_norm"]     = ear_span / (body_scale + 1e-9)
    out["ear_axis_angle"]    = _angle_deg(ear_dx, ear_dy)
    out["ear_asymmetry"]     = ear_asymmetry
    out["ear_body_angle"]    = ear_body_angle
    out["ear_spread"]        = ear_span            # alias used in downstream
    out["ear_spread_norm"]   = ear_span / (body_scale + 1e-9)

    # ── Head features ────────────────────────────────────────────────────────
    # Head position relative to body center
    out["head_rel_x"]     = c("head","x") - body_cx
    out["head_rel_y"]     = body_cy - c("head","y")   # positive = head above body
    out["head_height"]    = out["head_rel_y"]
    out["head_body_distance_norm"] = out["dist_body_center_head_norm"]

    # Body orientation features
    out["body_axis_angle"] = body_angle
    out["body_axis_rate"]  = body_ang_vel

    # ── Tail features ────────────────────────────────────────────────────────
    tail_rel_x = c("tail_base","x") - body_cx
    tail_rel_y = body_cy - c("tail_base","y")
    out["tail_base_rel_x"]        = tail_rel_x
    out["tail_base_rel_y"]        = tail_rel_y
    out["tail_elevation"]         = tail_rel_y
    out["tail_body_distance_norm"]= out["dist_body_center_tail_base_norm"]

    # ── Foot features ────────────────────────────────────────────────────────
    for part in ["front_left_foot","front_right_foot","rear_left_foot","rear_right_foot"]:
        out[f"{part}_rel_x"] = c(part,"x") - body_cx
        out[f"{part}_rel_y"] = body_cy - c(part,"y")

    # Stance widths
    out["front_stance_width"] = _dist(c("front_left_foot","x"),c("front_left_foot","y"),
                                      c("front_right_foot","x"),c("front_right_foot","y"))
    out["rear_stance_width"]  = _dist(c("rear_left_foot","x"), c("rear_left_foot","y"),
                                      c("rear_right_foot","x"),c("rear_right_foot","y"))
    out["front_stance_width_norm"] = out["front_stance_width"] / (body_scale + 1e-9)
    out["rear_stance_width_norm"]  = out["rear_stance_width"]  / (body_scale + 1e-9)

    # Step length proxy: distance moved by each foot between frames
    for part in ["front_left_foot","front_right_foot","rear_left_foot","rear_right_foot"]:
        px = c(part,"x"); py = c(part,"y")
        step = np.sqrt(_diff(px, dt)**2 + _diff(py, dt)**2)
        out[f"{part}_step_len"] = step

    # Gait symmetry: difference between front/rear stride speeds
    out["front_feet_motion_mean"] = np.nanmean(np.column_stack([
        out["front_left_foot_speed"].values, out["front_right_foot_speed"].values]), axis=1)
    out["rear_feet_motion_mean"]  = np.nanmean(np.column_stack([
        out["rear_left_foot_speed"].values,  out["rear_right_foot_speed"].values]),  axis=1)
    out["feet_motion_mean"]       = np.nanmean(np.column_stack([
        out["front_left_foot_speed"].values, out["front_right_foot_speed"].values,
        out["rear_left_foot_speed"].values,  out["rear_right_foot_speed"].values]), axis=1)
    out["feet_motion_std"]        = np.nanstd(np.column_stack([
        out["front_left_foot_speed"].values, out["front_right_foot_speed"].values,
        out["rear_left_foot_speed"].values,  out["rear_right_foot_speed"].values]), axis=1)
    out["feet_motion_asymmetry"]  = (
        np.abs(out["front_left_foot_speed"] - out["front_right_foot_speed"]) +
        np.abs(out["rear_left_foot_speed"]  - out["rear_right_foot_speed"])
    )
    out["gait_symmetry"]          = 1.0 / (out["feet_motion_asymmetry"] + 1e-9)

    # Walking speed = body speed when feet are moving
    out["walking_speed"] = np.where(out["feet_motion_mean"] > 0.5 * out["body_speed"], out["body_speed"], np.nan)

    # Stride length proxy: front/rear foot distance
    out["front_rear_left_distance"]  = _dist(c("front_left_foot","x"), c("front_left_foot","y"),
                                             c("rear_left_foot","x"),  c("rear_left_foot","y"))
    out["front_rear_right_distance"] = _dist(c("front_right_foot","x"),c("front_right_foot","y"),
                                             c("rear_right_foot","x"), c("rear_right_foot","y"))
    out["stride_length_proxy"]       = np.nanmean(np.column_stack([
        out["front_rear_left_distance"].values, out["front_rear_right_distance"].values]), axis=1)
    out["stride_length_norm"]        = out["stride_length_proxy"] / (body_scale + 1e-9)

    # ── Upper body coupling ──────────────────────────────────────────────────
    upper = np.column_stack([
        out["head_speed"].values, out["trunk_base_speed"].values,
        out["trunk_tip_speed"].values, out["left_ear_speed"].values, out["right_ear_speed"].values,
    ])
    out["upper_body_motion_mean"]      = np.nanmean(upper, axis=1)
    out["upper_body_motion_std"]       = np.nanstd(upper, axis=1)
    out["upper_vs_body_motion_ratio"]  = out["upper_body_motion_mean"] / (out["body_speed"] + 1e-9)
    out["trunk_rel_speed"]             = out["trunk_tip_speed"] / (out["body_speed"] + 1e-9)
    out["head_rel_speed"]              = out["head_speed"]       / (out["body_speed"] + 1e-9)
    out["ear_rel_speed"]               = (out["left_ear_speed"] + out["right_ear_speed"]) / \
                                         (2.0 * (out["body_speed"] + 1e-9))
    out["body_vs_feet_motion_ratio"]   = out["body_speed"] / (out["feet_motion_mean"] + 1e-9)
    out["body_stationarity"]           = 1.0 / (out["body_speed"] + 1e-9)

    # ── Front/rear balance ───────────────────────────────────────────────────
    front_mx = np.nanmean(np.column_stack([c("front_left_foot","x"), c("front_right_foot","x")]),axis=1)
    rear_mx  = np.nanmean(np.column_stack([c("rear_left_foot","x"),  c("rear_right_foot","x")]), axis=1)
    front_my = np.nanmean(np.column_stack([c("front_left_foot","y"), c("front_right_foot","y")]),axis=1)
    rear_my  = np.nanmean(np.column_stack([c("rear_left_foot","y"),  c("rear_right_foot","y")]), axis=1)
    out["front_rear_x_shift"]       = front_mx - rear_mx
    out["front_rear_y_shift"]       = rear_my  - front_my
    out["front_vs_rear_height_gap"] = rear_my  - front_my
    out["left_right_front_gap"]     = out["front_left_foot_rel_y"] - out["front_right_foot_rel_y"]
    out["left_right_rear_gap"]      = out["rear_left_foot_rel_y"]  - out["rear_right_foot_rel_y"]

    out["trunk_extension_norm"]   = out["trunk_length_norm"]
    out["body_length_norm"]       = out["dist_head_tail_base_norm"]

    # ── NEW: Body-scale normalised speeds ────────────────────────────────────
    out["body_speed_norm"]         = out["body_speed"]        / (body_scale + 1e-9)
    out["body_accel_norm"]         = out["body_accel"]        / (body_scale + 1e-9)
    out["head_speed_norm"]         = out["head_speed"]        / (body_scale + 1e-9)
    out["trunk_tip_speed_norm"]    = out["trunk_tip_speed"]   / (body_scale + 1e-9)
    out["left_ear_speed_norm"]     = out["left_ear_speed"]    / (body_scale + 1e-9)
    out["right_ear_speed_norm"]    = out["right_ear_speed"]   / (body_scale + 1e-9)

    # ── NEW: Forward / lateral velocity (body-axis decomposition) ────────────
    body_vel_dx = _diff(body_cx, dt)
    body_vel_dy = _diff(body_cy, dt)
    b_len_px    = np.sqrt(b_dx ** 2 + b_dy ** 2) + 1e-9
    ux = b_dx / b_len_px
    uy = b_dy / b_len_px
    out["forward_velocity"] = (body_vel_dx * ux + body_vel_dy * uy) / (body_scale + 1e-9)
    out["lateral_velocity"] = (-body_vel_dx * uy + body_vel_dy * ux) / (body_scale + 1e-9)

    # ── NEW: Trunk curl angle ─────────────────────────────────────────────────
    # Angle at trunk_base: (head→trunk_base) vs (trunk_base→trunk_tip)
    # 180° = trunk fully extended straight; < 90° = trunk curled toward chest
    v1x = c("head","x") - c("trunk_base","x")
    v1y = c("head","y") - c("trunk_base","y")
    v2x = c("trunk_tip","x") - c("trunk_base","x")
    v2y = c("trunk_tip","y") - c("trunk_base","y")
    dot_tc   = v1x*v2x + v1y*v2y
    mag_v1   = np.sqrt(v1x**2 + v1y**2)
    mag_v2   = np.sqrt(v2x**2 + v2y**2)
    cos_tc   = np.clip(dot_tc / (mag_v1 * mag_v2 + 1e-9), -1.0, 1.0)
    out["trunk_curl_angle"] = np.degrees(np.arccos(cos_tc))

    # ── NEW: Head elevation ratio ─────────────────────────────────────────────
    # (body_center_y - head_y) / bbox_h; positive = head raised above body center
    out["head_elevation_ratio"] = (body_cy - c("head","y")) / (bbox_h + 1e-9)

    # ── NEW: Ear expansion ratio ──────────────────────────────────────────────
    # Ear span relative to head-tail body axis length (both in pixels, so ratio is scale-free)
    out["ear_expansion_ratio"] = ear_span / (b_len_px + 1e-9)

    # ── NEW: Tail elevation ratio ─────────────────────────────────────────────
    # (body_center_y - tail_base_y) / bbox_h; positive = tail raised
    out["tail_elevation_ratio"] = (body_cy - c("tail_base","y")) / (bbox_h + 1e-9)

    return out


# ─── WINDOW AGGREGATION ──────────────────────────────────────────────────────

def aggregate_window(win: pd.DataFrame, fps: float = FPS) -> Dict[str, float]:
    """
    Aggregate a window of frame-level features into a single feature vector.
    Applies full 9-stat summaries to all signals.
    """
    fd: Dict[str, float] = {}
    if len(win) == 0:
        return fd

    fd["window_n_frames"] = float(len(win))

    # ── Visibility / quality ─────────────────────────────────────────────────
    for sig in ("num_visible_parts", "mean_likelihood"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    # ── Per-part full kinematics (speed, accel, jerk, dir, turn_rate) ────────
    for part in BODYPARTS:
        for sig in ("speed", "accel", "jerk", "turn_rate"):
            col = f"{part}_{sig}"
            if col in win.columns:
                fd.update(_stats(win[col].values, col))
        dir_col = f"{part}_dir"
        if dir_col in win.columns:
            fd.update(_circ_stats(win[dir_col].values, dir_col))

    # ── Body global ──────────────────────────────────────────────────────────
    for sig in ("body_speed","body_accel","body_angle","body_ang_vel",
                "body_axis_angle","body_axis_rate","body_stationarity"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    # ── Trunk ────────────────────────────────────────────────────────────────
    for sig in ("trunk_length","trunk_length_norm","trunk_extension_ratio",
                "trunk_axis_angle","trunk_axis_rate","trunk_bend_angle",
                "trunk_body_angle","head_to_trunk_tip_angle",
                "trunk_rel_speed","trunk_tip_rel_x","trunk_tip_rel_y"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    # Trunk swing features (computed over the window)
    if "trunk_tip_rel_x" in win.columns:
        tx = win["trunk_tip_rel_x"].values
        fd["trunk_swing_amplitude"]  = _swing_amplitude(tx)
        fd["trunk_swing_frequency"]  = _swing_freq(tx, fps)
        fd["trunk_lateral_range"]    = float(np.nanmax(tx) - np.nanmin(tx)) if not np.all(np.isnan(tx)) else np.nan

    # ── Ears ─────────────────────────────────────────────────────────────────
    for sig in ("ear_span","ear_span_norm","ear_spread","ear_spread_norm",
                "ear_axis_angle","ear_asymmetry","ear_body_angle"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    # Ear flap rate
    if "left_ear_speed" in win.columns and "right_ear_speed" in win.columns:
        ear_spd = np.nan_to_num(
            (win["left_ear_speed"].values + win["right_ear_speed"].values) / 2.0, nan=0.0
        )
        peaks, _ = find_peaks(ear_spd, height=np.nanmean(ear_spd) * 0.7, distance=3)
        n_win    = len(win)
        fd["ear_flap_rate"]  = float(len(peaks) / (n_win / fps))
        fd["ear_flap_count"] = float(len(peaks))

    # ── Head ─────────────────────────────────────────────────────────────────
    for sig in ("head_height","head_rel_x","head_rel_y",
                "head_body_distance_norm","head_rel_speed"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    # ── Tail ─────────────────────────────────────────────────────────────────
    for sig in ("tail_elevation","tail_base_rel_x","tail_base_rel_y","tail_body_distance_norm"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    if "tail_base_speed" in win.columns:
        fd["tail_motion_amplitude"] = _swing_amplitude(win["tail_base_speed"].values)

    # ── Feet / gait ──────────────────────────────────────────────────────────
    for sig in ("feet_motion_mean","feet_motion_std","feet_motion_asymmetry",
                "front_feet_motion_mean","rear_feet_motion_mean",
                "gait_symmetry","walking_speed",
                "stride_length_proxy","stride_length_norm",
                "front_stance_width","rear_stance_width",
                "front_stance_width_norm","rear_stance_width_norm",
                "front_rear_left_distance","front_rear_right_distance",
                "front_rear_x_shift","front_rear_y_shift","front_vs_rear_height_gap",
                "left_right_front_gap","left_right_rear_gap",
                "body_vs_feet_motion_ratio","ear_rel_speed",
                "upper_body_motion_mean","upper_body_motion_std","upper_vs_body_motion_ratio",
                "body_length_norm","trunk_extension_norm"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    # ── All pairwise distances ───────────────────────────────────────────────
    dist_cols = [col for col in win.columns if col.startswith("dist_")]
    for col in dist_cols:
        fd.update(_short_stats(win[col].values, col))

    # ── Foot-body distances ──────────────────────────────────────────────────
    for part in ["front_left_foot","front_right_foot","rear_left_foot","rear_right_foot"]:
        for suf in ("rel_x","rel_y"):
            col = f"{part}_{suf}"
            if col in win.columns:
                fd.update(_short_stats(win[col].values, col))

    # ── Rhythm / frequency analysis on key signals ───────────────────────────
    RHYTHM_COLS = [
        "body_speed","trunk_tip_speed","head_speed",
        "feet_motion_mean","front_feet_motion_mean","rear_feet_motion_mean",
        "ear_span",
    ]
    for col in RHYTHM_COLS:
        if col not in win.columns:
            continue
        s = win[col].values
        n_burst, burst_dur, burst_cv = _burst_stats(s)
        fd[f"{col}_burst_count"]    = float(n_burst)
        fd[f"{col}_burst_duration"] = float(burst_dur)
        fd[f"{col}_burst_cv"]       = float(burst_cv)

        dom_f, ent = _dominant_freq(s, fps)
        fd[f"{col}_dom_freq"]       = dom_f
        fd[f"{col}_spec_entropy"]   = ent
        fd[f"{col}_lag1_autocorr"]  = _autocorr_lag1(s)

    # ── Coordination / coupling ──────────────────────────────────────────────
    pairs = [
        ("front_left_foot_speed",  "front_right_foot_speed", "front_foot_speed_corr"),
        ("rear_left_foot_speed",   "rear_right_foot_speed",  "rear_foot_speed_corr"),
        ("left_ear_speed",         "right_ear_speed",        "ear_speed_corr"),
        ("head_speed",             "trunk_tip_speed",        "head_trunk_speed_corr"),
        ("body_speed",             "feet_motion_mean",       "body_feet_speed_corr"),
        ("trunk_tip_speed",        "body_speed",             "trunk_body_speed_corr"),
    ]
    for ca, cb, key in pairs:
        if ca in win.columns and cb in win.columns:
            fd[key] = _safe_corr(win[ca].values, win[cb].values)

    # ── Trajectory straightness ──────────────────────────────────────────────
    if "body_cx" in win.columns and "body_cy" in win.columns:
        fd["trajectory_straightness"] = _straightness(win["body_cx"].values, win["body_cy"].values)

    # ── NEW: Biological aggression features ───────────────────────────────────

    # Scale-normalised speeds
    for sig in ("body_speed_norm","body_accel_norm","head_speed_norm",
                "trunk_tip_speed_norm","forward_velocity","lateral_velocity"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    # Trunk curl angle + curl score (0=straight, 1=fully curled)
    if "trunk_curl_angle" in win.columns:
        tca = win["trunk_curl_angle"].values
        fd.update(_stats(tca, "trunk_curl_angle"))
        tca_clean = tca[~np.isnan(tca)]
        fd["trunk_curl_score"] = float(np.mean(180.0 - tca_clean) / 180.0) if len(tca_clean) > 0 else 0.0

    # Head elevation ratio stats
    for sig in ("head_elevation_ratio", "ear_expansion_ratio", "tail_elevation_ratio"):
        if sig in win.columns:
            fd.update(_stats(win[sig].values, sig))

    # Ear rigidity: mean spread width / spread variance — high when ears locked wide open
    if "ear_span_norm" in win.columns:
        esn = win["ear_span_norm"].values
        esn_c = esn[~np.isnan(esn)]
        if len(esn_c) > 1:
            fd["ear_rigidity_score"] = float(np.mean(esn_c)) / (float(np.std(esn_c)) + 0.001)
        else:
            fd["ear_rigidity_score"] = 0.0

    # Tail stiffness: elevated tail with low variance = aggressive stiff tail
    if "tail_elevation_ratio" in win.columns:
        ter = win["tail_elevation_ratio"].values
        ter_c = ter[~np.isnan(ter)]
        if len(ter_c) > 1:
            fd["tail_stiffness_score"] = max(0.0, float(np.mean(ter_c))) / (float(np.std(ter_c)) + 0.001)
        else:
            fd["tail_stiffness_score"] = 0.0

    # Charge score: peak forward velocity this window
    if "forward_velocity" in win.columns:
        fv = win["forward_velocity"].values
        fv_c = fv[~np.isnan(fv)]
        fd["charge_forward_score"] = float(np.max(fv_c)) if len(fv_c) > 0 else 0.0

    # Aggression composite: weighted combination of the two signals that are
    # consistently CORRECT with original user labels (labels_binary.csv).
    #
    # Verified directions (original labels):
    #   head_elevation_ratio_mean : HR=0.271 > LR=0.179  (+51%)  CORRECT
    #   ear_rigidity_score        : HR=13.43 > LR=11.49  (+17%)  CORRECT
    #
    # Excluded because INVERTED with original labels:
    #   trunk_curl_score          : LR=0.269 > HR=0.186  — foraging trunks score higher
    #   tail_stiffness_score      : LR=2.677 > HR=1.510  — resting tails are stiffer
    head_s  = max(0.0, fd.get("head_elevation_ratio_mean") or 0.0)
    ear_r_s = min(1.0, (fd.get("ear_rigidity_score") or 0.0) / 20.0)
    fd["aggression_composite_score"] = 0.70 * head_s + 0.30 * ear_r_s

    return fd
