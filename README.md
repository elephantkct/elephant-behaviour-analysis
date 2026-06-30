# Elephant Conflict Risk Classification — MIDS Deployment Guide

**Module:** `conflict_risk`  
**Port:** `8004`  
**API endpoint:** `POST /predict`  
**Input:** DLC pose CSV file (`.csv`) or video file (`.mp4`)  
**Output:** MIDS-standard JSON

---

## What This Service Does

Classifies an elephant video clip into a conflict risk level using pose-based machine learning:

```json
{
  "module":     "conflict_risk",
  "prediction": "High Risk",
  "confidence": 0.80,
  "risk_score": 0.78,
  "label_distribution": {
    "high_risk": 0.80,
    "low_risk":  0.20
  }
}
```

The `module`, `prediction`, and `confidence` fields are MIDS-standard and are what the dashboard reads.  
The `risk_score` and `label_distribution` fields are additional detail for the dashboard's detail view.

---

## Step 1 — Copy the Model Files

**Do this before anything else.** The model files are not included in this repository.  
Copy them from your trained project:

```
Source (your training project):
  E:\DLC_project\ROOT\outputs\models\task1\task1_best_model.joblib
  E:\DLC_project\ROOT\outputs\models\task1\task1_label_encoder.joblib
  E:\DLC_project\ROOT\outputs\models\task1\task1_feature_names.json
  E:\DLC_project\ROOT\outputs\models\task1\task1_thresholds.json
  E:\DLC_project\ROOT\outputs\models\task1\task1_summary.json  (optional)

Destination (this deployment folder):
  elephant-conflict-service\models\task1\task1_best_model.joblib
  elephant-conflict-service\models\task1\task1_label_encoder.joblib
  elephant-conflict-service\models\task1\task1_feature_names.json
  elephant-conflict-service\models\task1\task1_thresholds.json
```

**PowerShell copy command** (run from `E:\DLC_project\`):

```powershell
$src = "ROOT\outputs\models\task1"
$dst = "elephant-conflict-service\models\task1"
Copy-Item "$src\task1_best_model.joblib"   $dst
Copy-Item "$src\task1_label_encoder.joblib" $dst
Copy-Item "$src\task1_feature_names.json"   $dst
Copy-Item "$src\task1_thresholds.json"      $dst
```

---

## Step 2 — One-Time Setup (Git and Git LFS)

Run these once on your machine before any git commands:

```powershell
# Set your Git identity
git config --global user.email "elephantproject2026@gmail.com"
git config --global user.name "Your Name"

# Verify
git config --global user.email
git config --global user.name
```

Install Git LFS from https://git-lfs.com, then:

```powershell
git lfs install
```

---

## Step 3 — Install Python Dependencies

Open a terminal in the `elephant-conflict-service/` folder:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Wait for `Successfully installed` at the end. Do not press Ctrl+C during installation.

---

## Step 4 — Test the API Locally

From inside the `elephant-conflict-service/` folder:

```powershell
uvicorn api.app:app --host 0.0.0.0 --port 8004
```

Then open in your browser: **http://localhost:8004/docs**

You will see the FastAPI Swagger UI. Test the endpoint:

1. Click **POST /predict**
2. Click **Try it out**
3. Upload a DLC pose CSV file (e.g. `video_01_pose.csv` from your `pose_csvs/` folder)
4. Click **Execute**
5. Verify the response matches MIDS format

### What to upload

| File type | When to use |
|-----------|-------------|
| DLC pose CSV (`.csv`) | Always works. No extra setup. **Recommended for testing.** |
| Video file (`.mp4`) | Works only if a pre-computed pose CSV exists at `temp/<video_stem>_pose.csv`. DLC is not included in this deployment container. |

**To test with a pose CSV right now**, copy any file from:
```
E:\DLC_project\ROOT\pose_csvs\video_01_pose.csv
```
and upload it via the Swagger UI.

---

## Step 5 — Build and Test Docker

```powershell
# Build the Docker image
docker build -t elephant-conflict-service .

# Run the container
docker run -p 8004:8000 elephant-conflict-service
```

Open **http://localhost:8004/docs** — you should see the Swagger UI.  
Test POST /predict with a pose CSV. Verify you get the correct JSON.

**Do not push to GitHub until Docker works correctly.**

---

## Step 6 — Push to GitHub (exact order)

### 6.1 Create repository on GitHub.com
Go to github.com → New repository → Name it `elephant-conflict-service` → **Do not** initialize with README.

### 6.2 Initialize Git in this folder

```powershell
cd elephant-conflict-service
git init
```

### 6.3 Set up Git LFS (must be BEFORE git add)

```powershell
git lfs install
git lfs track "*.joblib"
git lfs track "*.json"
```

### 6.4 Verify .gitignore is working

```powershell
git status
```

You should NOT see `datasets/`, `videos/`, `outputs/`, `temp/`, or any `.mp4`, `.jpg` files. If you do, check that `.gitignore` has no `.txt` extension.

### 6.5 Stage files (add specific files, never use `git add .`)

```powershell
git add .gitignore
git add .gitattributes
git add .dockerignore
git add api/
git add models/
git add utils/
git add requirements.txt
git add Dockerfile
git add README.md
```

### 6.6 Verify staged files

```powershell
git status
```

Check no large unwanted files appear.

### 6.7 Commit and push

```powershell
git commit -m "Initial commit - elephant conflict risk service"
git remote add origin https://github.com/YOUR_USERNAME/elephant-conflict-service.git
git branch -M main
git push -u origin main
```

---

## Step 7 — Fill the Integration Handoff Form

Share this with the integration lead:

| Field | Your Value |
|-------|------------|
| Team member name | (your name) |
| Module name | `conflict_risk` |
| GitHub repository URL | (your repo URL) |
| API port number | `8004` |
| Endpoint | `POST /predict` |
| Input | Pose CSV (`.csv`) via multipart/form-data |
| Sample JSON response | See below |

**Sample JSON response:**
```json
{
  "module": "conflict_risk",
  "prediction": "High Risk",
  "confidence": 0.8036,
  "risk_score": 0.642,
  "label_distribution": {
    "high_risk": 0.80,
    "low_risk": 0.20
  }
}
```

---

## Understanding the Output

| Field | Type | Description |
|-------|------|-------------|
| `module` | string | Always `"conflict_risk"` — identifies this service to the dashboard |
| `prediction` | string | `"High Risk"` or `"Low Risk"` — dominant class over the entire clip |
| `confidence` | float 0–1 | Mean model confidence across all classification windows |
| `risk_score` | float 0–1 | Continuous danger score: 0 = safe, 1 = maximum risk |
| `label_distribution` | dict | Fraction of windows classified as each class |

The dashboard reads `module`, `prediction`, and `confidence`. The other fields are for the detail panel.

---

## How the Inference Works (Technical)

The pipeline does not use raw video pixels. It uses pose keypoints from DeepLabCut (DLC):

```
Pose CSV → Feature extraction → Sliding window (30 frames, step 5)
         → Per-window classification (FoldBagged LogReg ensemble)
         → Temporal smoothing (majority vote, 5 windows)
         → Video-level aggregation (dominant label + mean confidence)
```

**Why pose CSV, not video?** The model was trained on kinematic features derived from keypoints (head speed, ear spread, trunk extension, gait symmetry, etc.), not on raw image frames. The DLC pose estimation step (which runs DeepLabCut on the video) is a separate preprocessing step that is not included in this deployment container because DLC requires a large separate environment (TensorFlow/PyTorch + CUDA).

**For integration**, the dashboard team should send pre-computed DLC pose CSVs to this service rather than raw videos.

---

## Folder Structure

```
elephant-conflict-service/
├── api/
│   ├── app.py          — FastAPI service (GET /, POST /predict)
│   └── predict.py      — Inference logic only, model loaded once at startup
├── models/
│   └── task1/
│       ├── task1_best_model.joblib      — Trained FoldBagged LogReg ensemble
│       ├── task1_label_encoder.joblib   — LabelEncoder for class names
│       ├── task1_feature_names.json     — 1205 expected feature names
│       └── task1_thresholds.json        — Per-class confidence thresholds
├── utils/
│   ├── config.py        — Inference-only constants (no training config)
│   ├── feature_engine.py — Pose CSV → kinematic features
│   ├── smoother.py       — Temporal smoothing
│   └── model_utils.py    — FoldBaggedModel class (required for joblib)
├── datasets/            — NEVER pushed (in .gitignore)
├── outputs/             — NEVER pushed (in .gitignore)
├── temp/                — NEVER pushed (in .gitignore)
├── requirements.txt
├── Dockerfile
├── .gitignore
└── .dockerignore
```

---

## Common Errors and Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `FileNotFoundError: task1_best_model.joblib` | Model files not copied | Follow Step 1 of this guide |
| `No predictions could be generated` | Pose CSV has wrong format or too few frames | Verify CSV is from DLC with the correct body parts |
| `No pose CSV found for 'video.mp4'` | Uploaded video but no pose CSV exists | Upload a pose CSV instead of a video |
| `fatal: unable to auto-detect email` | Git identity not set | Run `git config --global user.email "..."` |
| `File exceeds 100MB` on push | Model file pushed without LFS | Run `git lfs track "*.joblib"` before `git add` |
| CORS error in browser | Missing middleware | The `CORSMiddleware` is already in `app.py` — check you are running the correct file |
| `ImportError: libGL.so.1` in Docker | OpenCV system library missing | The Dockerfile already includes `libgl1-mesa-glx` — do not remove those lines |
| API response takes 30+ seconds | Model loading inside the predict function | Model loads once at startup in `predict.py` — do not move `_load_artifacts()` inside `predict_video()` |

---

## Final Checklist Before Handoff

### Git and Repository
- [ ] `git config user.email` and `user.name` are set
- [ ] Git LFS installed and `git lfs install` run
- [ ] `.gitattributes` committed and tracks `.joblib` and `.json`
- [ ] `.gitignore` committed and excludes `datasets/`, `videos/`, `outputs/`
- [ ] No dataset images or video files in the GitHub repository
- [ ] `git lfs ls-files` shows the model files

### Code Quality
- [ ] Model files are in `models/task1/`
- [ ] `api/predict.py` returns exactly the MIDS JSON format
- [ ] `api/app.py` has CORS middleware configured
- [ ] Model loads once at startup, not inside `predict_video()`

### Docker
- [ ] `.dockerignore` created
- [ ] `docker build -t elephant-conflict-service .` completes without errors
- [ ] `docker run -p 8004:8000 elephant-conflict-service` starts successfully
- [ ] `http://localhost:8004/docs` loads Swagger UI
- [ ] `POST /predict` returns correct JSON when tested via Swagger

### Handoff
- [ ] GitHub repository URL shared with integration lead
- [ ] Port `8004` confirmed
- [ ] Sample JSON response provided
- [ ] Any special requirements documented here
