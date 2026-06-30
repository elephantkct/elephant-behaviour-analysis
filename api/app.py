"""
api/app.py
FastAPI service for Elephant Conflict Risk Classification.
MIDS-compliant: GET / and POST /predict endpoints.
Port: 8004 (Behaviour/Conflict Risk module)
"""

import os
import shutil
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.predict import predict_video

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

app = FastAPI(
    title="Elephant Conflict Risk Classification API",
    description=(
        "MIDS-compliant API for classifying elephant video clips into "
        "conflict risk levels (High Risk / Low Risk) using pose-based ML."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"status": "running", "module": "conflict_risk"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Classify a video clip or DLC pose CSV into a conflict risk level.

    Upload either:
    - A DLC pose CSV (.csv) — fastest, no extra dependencies
    - A video file (.mp4, .avi, .mov) — requires a pre-computed pose CSV
      to already exist in temp/<video_stem>_pose.csv

    Returns MIDS-standard JSON:
    {
        "module":     "conflict_risk",
        "prediction": "High Risk",
        "confidence": 0.80
    }
    """
    os.makedirs("temp", exist_ok=True)
    temp_path = os.path.join("temp", file.filename)

    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        log.info("Received file: %s", file.filename)

        result = predict_video(temp_path)

        if result.get("prediction") == "error":
            raise HTTPException(status_code=422, detail=result.get("error", "Inference failed."))

        return result

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
