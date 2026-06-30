"""
dlc_runner.py
=============
Runs DeepLabCut pose estimation on a video and returns the path to the
generated pose CSV.

Supports THREE modes, tried in order:

  Mode 1 - Direct import (DLC installed in the current environment)
  Mode 2 - Subprocess bridge (DLC in a different conda/venv environment)
            Requires: DLC_PYTHON_PATH set in config.py
  Mode 3 - Error with clear instructions

See config.py for DLC_PYTHON_PATH setup instructions.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

from config import DLC_CONFIG_PATH, DLC_BATCHSIZE, POSE_DIR

log = logging.getLogger(__name__)

try:
    from config import DLC_PYTHON_PATH  # type: ignore
except ImportError:
    DLC_PYTHON_PATH: str = "C:\ProgramData\Anaconda3\envs\DEEPLABCUT\python.exe"

try:
    from config import DLC_SNAPSHOT  # type: ignore
except ImportError:
    DLC_SNAPSHOT = None


# ---------------------------------------------------------------------------
# CSV DISCOVERY
# ---------------------------------------------------------------------------

def find_dlc_csv(
    search_dirs: list,
    video_stem: str,
    max_age_minutes: float = 120.0,
) -> Optional[Path]:
    """
    Find the DLC-generated CSV for a given video stem.

    DLC 2.x: {video_stem}{scorer}.csv
    DLC 3.x: {video_stem}{scorer}_{shuffle}.csv  or  {video_stem}_filtered.csv

    Returns the most recently modified matching CSV, preferring non-filtered files.
    """
    candidates = []
    cutoff = time.time() - max_age_minutes * 60.0

    for d in search_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for csv in d.glob("*.csv"):
            if not csv.stem.lower().startswith(video_stem.lower()):
                continue
            mtime = csv.stat().st_mtime
            if mtime < cutoff:
                continue
            candidates.append((mtime, csv))

    if not candidates:
        return None

    # Sort by mtime descending; penalise filtered CSVs so raw output is preferred
    candidates.sort(
        key=lambda t: t[0] - (1e6 if "filtered" in t[1].name.lower() else 0),
        reverse=True,
    )
    best = candidates[0][1]
    log.info("  Found pose CSV: %s", best)
    return best


# ---------------------------------------------------------------------------
# MODE 1: DIRECT IMPORT
# ---------------------------------------------------------------------------

def _can_import_dlc() -> bool:
    """Return True if deeplabcut can be imported in the current Python process."""
    try:
        import importlib.util
        if importlib.util.find_spec("deeplabcut") is None:
            return False
        import deeplabcut  # noqa: F401
        return True
    except Exception:
        return False


def _run_dlc_direct(video_path: Path, dlc_config: Path, snapshot, batchsize: int) -> None:
    """Run DLC via direct Python import (DLC installed in current env)."""
    import deeplabcut as dlc
    log.info("  DeepLabCut %s (direct import)", dlc.__version__)
    kwargs = dict(
        config      = str(dlc_config),
        videos      = [str(video_path)],
        videotype   = video_path.suffix.lstrip("."),
        save_as_csv = True,
        batchsize   = batchsize,
    )
    if snapshot is not None:
        kwargs["snapshotindex"] = snapshot
    dlc.analyze_videos(**kwargs)


# ---------------------------------------------------------------------------
# MODE 2: SUBPROCESS BRIDGE
# ---------------------------------------------------------------------------

# Script template executed inside the conda/venv Python that has DLC.
# Written to a temp file and run via subprocess.
_DLC_BRIDGE_SCRIPT = """\
import sys, json
try:
    import deeplabcut as dlc
except ImportError as e:
    print(json.dumps({"ok": False, "error": str(e)}))
    sys.exit(1)
try:
    dlc.analyze_videos(**KWARGS_PLACEHOLDER)
    print(json.dumps({"ok": True, "version": str(dlc.__version__)}))
except Exception as e:
    print(json.dumps({"ok": False, "error": str(e)}))
    sys.exit(1)
"""


def _run_dlc_subprocess(
    video_path: Path,
    dlc_config: Path,
    dlc_python: str,
    snapshot,
    batchsize: int,
) -> None:
    """
    Run DLC by spawning a subprocess that uses the conda/venv Python with DLC.
    Communicates via a temp script file and JSON stdout.
    """
    log.info("  Mode: subprocess bridge -> %s", dlc_python)

    kwargs = dict(
        config      = str(dlc_config),
        videos      = [str(video_path)],
        videotype   = video_path.suffix.lstrip("."),
        save_as_csv = True,
        batchsize   = batchsize,
    )
    if snapshot is not None:
        kwargs["snapshotindex"] = snapshot

    # Inject the kwargs dict into the script
    script_code = _DLC_BRIDGE_SCRIPT.replace("KWARGS_PLACEHOLDER", repr(kwargs))

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(script_code)
        script_path = tf.name

    try:
        log.info("  Launching DLC subprocess (may take several minutes) ...")
        result = subprocess.run(
            [dlc_python, script_path],
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour max
        )

        # Log subprocess output
        for line in result.stdout.strip().splitlines():
            log.info("  [DLC] %s", line)
        for line in result.stderr.strip().splitlines()[-20:]:
            log.debug("  [DLC stderr] %s", line)

        # Parse JSON response from the script
        json_lines = [l for l in result.stdout.splitlines() if l.strip().startswith("{")]
        if json_lines:
            resp = json.loads(json_lines[-1])
            if resp.get("ok"):
                log.info("  DLC subprocess OK (version=%s)", resp.get("version", "?"))
                return
            raise RuntimeError("DLC subprocess error: " + resp.get("error", "unknown"))

        if result.returncode != 0:
            tail = "\n".join(result.stderr.strip().splitlines()[-15:])
            raise RuntimeError(
                "DLC subprocess exited with code %d.\n%s" % (result.returncode, tail)
            )

        log.info("  DLC subprocess finished (exit 0)")

    except subprocess.TimeoutExpired:
        raise RuntimeError("DLC subprocess timed out after 1 hour.")
    finally:
        os.unlink(script_path)


# ---------------------------------------------------------------------------
# MAIN PUBLIC FUNCTION
# ---------------------------------------------------------------------------

def run_dlc(
    video_path,
    dlc_config = None,
    dest_dir   = None,
    snapshot   = None,
    batchsize  = None,
    dlc_python = None,
) -> Path:
    """
    Run DLC analyze_videos on a single video and return the pose CSV path.

    Steps:
      1. Try direct import of deeplabcut (Mode 1)
      2. Fall back to subprocess bridge using DLC_PYTHON_PATH (Mode 2)
      3. Raise ImportError with clear fix instructions (Mode 3)

    After DLC runs:
      - Searches for the generated CSV
      - Copies it to dest_dir/{video_stem}_pose.csv
      - Returns that path

    Args:
        video_path:  Path to the input video file.
        dlc_config:  Path to DLC config.yaml.  Defaults to config.DLC_CONFIG_PATH.
        dest_dir:    Where to copy the final pose CSV.  Defaults to config.POSE_DIR.
        snapshot:    DLC snapshot name/index or None for latest.
        batchsize:   GPU inference batch size.
        dlc_python:  Python executable with DLC installed (Mode 2 override).

    Returns:
        Path to the copied pose CSV.
    """
    video_path = Path(video_path)
    dlc_config = Path(dlc_config or DLC_CONFIG_PATH)
    dest_dir   = Path(dest_dir   or POSE_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    batchsize  = batchsize or DLC_BATCHSIZE
    dlc_py     = dlc_python or DLC_PYTHON_PATH or ""
    snap       = snapshot or DLC_SNAPSHOT

    if not video_path.exists():
        raise FileNotFoundError("Video not found: %s" % video_path)
    if not dlc_config.exists():
        raise FileNotFoundError(
            "DLC config.yaml not found: %s\n"
            "Set DLC_CONFIG_PATH in config.py" % dlc_config
        )

    video_stem = video_path.stem

    # Return early if the destination CSV already exists
    existing = dest_dir / (video_stem + "_pose.csv")
    if existing.exists():
        log.info("  Pose CSV already exists - skipping DLC: %s", existing)
        return existing

    t0 = time.time()

    # --- Choose mode --------------------------------------------------------
    if _can_import_dlc():
        log.info("  Mode 1: direct import")
        _run_dlc_direct(video_path, dlc_config, snap, batchsize)

    elif dlc_py and Path(dlc_py).exists():
        _run_dlc_subprocess(video_path, dlc_config, dlc_py, snap, batchsize)

    else:
        raise ImportError(
            "DeepLabCut is not accessible from the current environment.\n\n"
            "OPTION A - Install DLC in this environment (ele_venv):\n"
            "  pip install \"deeplabcut[pytorch]\"   # DLC 3.x with PyTorch\n"
            "  pip install \"deeplabcut[tf]\"        # DLC 2.x with TensorFlow\n\n"
            "OPTION B - Use your existing conda DLC environment:\n"
            "  Step 1. Open a NEW terminal (Anaconda Prompt)\n"
            "  Step 2. conda activate YOUR_DLC_ENV_NAME\n"
            "  Step 3. Windows: where python   |   Mac/Linux: which python\n"
            "          Example result:\n"
            "          C:\\Users\\DAAI\\miniconda3\\envs\\dlc_env\\python.exe\n"
            "  Step 4. Open config.py and add:\n"
            "          DLC_PYTHON_PATH = r\"C:\\Users\\DAAI\\miniconda3\\envs\\dlc_env\\python.exe\"\n"
            "  Step 5. Re-run:  python run_task1_from_video.py --video ...\n\n"
            "Current DLC_PYTHON_PATH = '%s'\n" % (dlc_py or "(not set in config.py)")
        )

    log.info("  DLC finished in %.1fs", time.time() - t0)

    # --- Find generated CSV -------------------------------------------------
    search_dirs = [video_path.parent, dlc_config.parent, dest_dir]
    csv_path = find_dlc_csv(search_dirs, video_stem, max_age_minutes=30.0)

    if csv_path is None:
        # Wider search under the DLC project root
        all_csvs = sorted(
            dlc_config.parent.rglob(video_stem + "*.csv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        all_csvs = [p for p in all_csvs if p.stat().st_mtime > time.time() - 3600]
        if all_csvs:
            csv_path = all_csvs[0]
            log.info("  Found via project-wide search: %s", csv_path)
        else:
            raise RuntimeError(
                "DLC ran but no CSV was found for '%s'.\n"
                "Searched: %s" % (video_stem, [str(d) for d in search_dirs])
            )

    # --- Copy to dest_dir ---------------------------------------------------
    out_csv = dest_dir / (video_stem + "_pose.csv")
    if csv_path.resolve() != out_csv.resolve():
        shutil.copy2(csv_path, out_csv)
        log.info("  Pose CSV -> %s", out_csv)

    return out_csv