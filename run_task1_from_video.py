"""
run_task1_from_video.py
=======================
End-to-end pipeline: video → DLC pose estimation → conflict risk prediction.

Usage:
    python run_task1_from_video.py --video raw_videos/video_01.mp4

    # With musth detection as well
    python run_task1_from_video.py --video raw_videos/video_01.mp4 --also-task6

    # Skip DLC if pose CSV already exists
    python run_task1_from_video.py --video raw_videos/video_01.mp4 --skip-dlc

    # Custom FPS (auto-detected from video by default)
    python run_task1_from_video.py --video raw_videos/video_01.mp4 --fps 30
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from config import (
    DLC_CONFIG_PATH, DLC_SNAPSHOT, DLC_BATCHSIZE,
    POSE_DIR, FPS, WINDOW_SIZE, STEP,
    SMOOTHING_METHOD, SMOOTHING_N_WINDOWS,
)
from dlc_runner import run_dlc
from inference_engine import run_inference

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)


def detect_fps_from_video(video_path: Path) -> float:
    """Auto-detect FPS from video metadata using OpenCV."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and fps > 0:
            log.info(f"  Auto-detected FPS: {fps:.2f}")
            return float(fps)
    except Exception:
        pass
    log.warning(f"  Could not detect FPS, using default: {FPS}")
    return float(FPS)


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end elephant conflict risk analysis from a single video file."
    )
    parser.add_argument(
        "--video", required=True,
        help="Path to input video (e.g. raw_videos/video_01.mp4)"
    )
    parser.add_argument(
        "--task", choices=["task1", "task6", "both"], default="task1",
        help="Which task to run (default: task1 = conflict risk)"
    )
    parser.add_argument(
        "--also-task6", action="store_true",
        help="Run musth detection (task6) in addition to conflict (task1)"
    )
    parser.add_argument(
        "--skip-dlc", action="store_true",
        help="Skip DLC pose estimation (uses existing pose CSV in pose_csvs/)"
    )
    parser.add_argument(
        "--fps", type=float, default=None,
        help="Video FPS (auto-detected if not provided)"
    )
    parser.add_argument(
        "--window", type=int, default=WINDOW_SIZE,
        help=f"Window size in frames (default: {WINDOW_SIZE})"
    )
    parser.add_argument(
        "--step", type=int, default=STEP,
        help=f"Window step in frames (default: {STEP})"
    )
    parser.add_argument(
        "--smooth", choices=["median","majority","rolling_conf","none"],
        default=SMOOTHING_METHOD,
        help="Temporal smoothing method"
    )
    parser.add_argument(
        "--smooth-n", type=int, default=SMOOTHING_N_WINDOWS,
        help="Smoothing window size"
    )
    parser.add_argument(
        "--outdir", type=str, default=None,
        help="Output directory (default: outputs/predictions/<video_stem>/)"
    )
    parser.add_argument(
        "--no-video", action="store_true",
        help="Skip annotated video generation (faster)"
    )
    parser.add_argument(
        "--dlc-config", type=str, default=None,
        help="Override DLC config.yaml path"
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        log.error(f"Video file not found: {video_path}")
        sys.exit(1)

    video_stem = video_path.stem

    # ── FPS detection ────────────────────────────────────────────────────────
    fps = args.fps or detect_fps_from_video(video_path)

    # ── Step 1: DLC pose estimation ──────────────────────────────────────────
    pose_csv = POSE_DIR / f"{video_stem}_pose.csv"

    if not args.skip_dlc:
        dlc_cfg = args.dlc_config or DLC_CONFIG_PATH
        if not dlc_cfg:
            log.error(
                "DLC_CONFIG_PATH is not set in config.py.\n"
                "  Either set DLC_CONFIG_PATH = r'path/to/config.yaml'\n"
                "  or run with --skip-dlc if the pose CSV already exists."
            )
            sys.exit(1)

        log.info(f"{'='*60}")
        log.info(f"STEP 1/2: Running DeepLabCut pose estimation")
        log.info(f"  Video:  {video_path}")
        log.info(f"{'='*60}")

        try:
            t0 = time.time()
            pose_csv = run_dlc(
                video_path  = video_path,
                dlc_config  = dlc_cfg,
                dest_dir    = POSE_DIR,
                snapshot    = DLC_SNAPSHOT,
                batchsize   = DLC_BATCHSIZE,
            )
            log.info(f"  Pose estimation done in {time.time()-t0:.1f}s → {pose_csv}")
        except Exception as e:
            log.error(f"DLC failed: {e}")
            sys.exit(1)
    else:
        if not pose_csv.exists():
            # Try without _pose suffix
            alt = POSE_DIR / f"{video_stem}.csv"
            if alt.exists():
                pose_csv = alt
            else:
                log.error(
                    f"--skip-dlc specified but pose CSV not found:\n"
                    f"  Expected: {pose_csv}\n"
                    f"  Also tried: {alt}"
                )
                sys.exit(1)
        log.info(f"  Using existing pose CSV: {pose_csv}")

    # ── Step 2: Inference ────────────────────────────────────────────────────
    tasks = []
    if args.task in ("task1", "both") or not args.also_task6:
        tasks.append("task1")
    if args.task in ("task6", "both") or args.also_task6:
        tasks.append("task6")
    tasks = list(dict.fromkeys(tasks))  # deduplicate, preserve order

    log.info(f"{'='*60}")
    log.info(f"STEP 2/2: Running inference — tasks: {tasks}")
    log.info(f"{'='*60}")

    all_outputs = {}
    for task in tasks:
        try:
            log.info(f"\n  Task: {task.upper()}")
            outputs = run_inference(
                task_name     = task,
                pose_csv      = pose_csv,
                video_path    = video_path if not args.no_video else None,
                out_dir       = args.outdir,
                fps           = fps,
                window_size   = args.window,
                step          = args.step,
                smooth_method = args.smooth,
                smooth_n      = args.smooth_n,
                annotate      = not args.no_video,
            )
            all_outputs[task] = outputs
        except Exception as e:
            log.error(f"Inference failed for {task}: {e}")
            import traceback
            log.debug(traceback.format_exc())

    # ── Final summary ────────────────────────────────────────────────────────
    print("\n" + "═" * 65)
    print("  OUTPUT FILES")
    print("═" * 65)
    for task, out in all_outputs.items():
        if "error" in out:
            print(f"  [{task}] ERROR: {out['error']}")
            continue
        print(f"\n  [{task.upper()}]")
        for key, val in out.items():
            if key == "summary" or val is None:
                continue
            print(f"    {key:<22} {val}")
    print("═" * 65 + "\n")


if __name__ == "__main__":
    main()
