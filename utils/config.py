"""
utils/config.py
Inference-only configuration for the Conflict Risk Classification service.
All paths are relative to the deployment root (elephant-conflict-service/).
"""

from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()

MODEL_DIR   = ROOT / "models"
TEMP_DIR    = ROOT / "temp"
OUTPUTS_DIR = ROOT / "outputs"

BODYPARTS = [
    "head",
    "trunk_base",
    "trunk_tip",
    "left_ear",
    "right_ear",
    "body_center",
    "front_left_foot",
    "front_right_foot",
    "rear_left_foot",
    "rear_right_foot",
    "tail_base",
]

FPS            = 25
WINDOW_SIZE    = 30
STEP           = 5
MIN_LIKELIHOOD = 0.20

SMOOTHING_METHOD    = "majority"
SMOOTHING_N_WINDOWS = 5

TASK1_THRESHOLDS = {
    "high_risk": 0.54,
    "low_risk":  0.46,
}

RISK_SCORE_MAP = {
    "low_risk":  0.0,
    "high_risk": 1.0,
}

for _d in [TEMP_DIR, OUTPUTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
