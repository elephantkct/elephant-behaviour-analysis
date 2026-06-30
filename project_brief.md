# Elephant Human-Conflict Risk Model — Project Brief

**Goal:** Predict whether a video window of an elephant shows `high_risk` (charging/aggressive) or `low_risk` (calm) behavior, using only pose keypoints extracted by DeepLabCut.

**Status: Working.** Model trained, inference running, balanced class metrics achieved.

---

## 1. Full Pipeline Flowchart

```
RAW VIDEO (.mp4)
      │
      ▼
┌─────────────────────────┐
│   DeepLabCut (DLC)      │  11 body-part keypoints tracked per frame
│   dlc_runner.py         │  → head, trunk_base, trunk_tip, ears, feet, tail_base
└─────────┬───────────────┘
          │  pose_csvs/{video_id}.csv
          ▼
┌─────────────────────────────────────────────────────────────┐
│  feature_engine.py                                          │
│  ┌───────────────┐   ┌───────────────────┐                 │
│  │ load_dlc_csv  │ → │ extract_frame_     │                 │
│  │ confidence    │   │ features()         │                 │
│  │ masking +     │   │ per-frame: speed,  │                 │
│  │ jump removal  │   │ accel, angles,     │                 │
│  │ + gap fill    │   │ distances, ratios  │                 │
│  └───────────────┘   └────────┬──────────┘                 │
│                               │                             │
│                      ┌────────▼──────────┐                 │
│                      │ aggregate_window() │                 │
│                      │ 30-frame windows,  │                 │
│                      │ stride=5 frames    │                 │
│                      │ → mean/std/min/max │                 │
│                      │   slope/median/iqr │                 │
│                      │   skew per signal  │                 │
│                      └────────┬──────────┘                 │
└───────────────────────────────┼─────────────────────────────┘
                                │  windowed feature rows
                                ▼
┌─────────────────────────────────────────────────────────────┐
│  dataset_pipeline.py                                        │
│  • Reads labels_binary.csv (user ground truth)              │
│  • Maps video segments → window labels                      │
│  • Outputs: outputs/datasets/task1_conflict_dataset.csv     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  fuse_features.py                                           │
│  • Merges precomputed VISION features (optical flow,        │
│    vehicle overlap, person detection) into dataset CSV      │
│  • These come from outputs/vision/ (precomputed separately) │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  relabel_biological.py (BAI quality filter)                 │
│  • Reads labels_binary.csv as PRIMARY authority             │
│  • Computes BAI (Biological Aggression Index) per window    │
│  • BAI = 0.45×optical_flow + 0.30×head_elevation           │
│         + 0.20×vehicle_overlap + 0.05×body_speed           │
│  • Discards only EXTREME contradictions:                    │
│    - user says high_risk but BAI < 0.05 → remove           │
│    - user says low_risk  but BAI > 0.98 → remove           │
│  • Outputs: labels/labels_binary_corrected.csv             │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼  (rebuild + re-fuse with corrected labels)
         [dataset_pipeline.py → fuse_features.py again]
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  train_pipeline.py                                          │
│  Phase 1: prepare_data()                                    │
│   • Drop blacklisted + vision features                      │
│   • NaN filter (>35% NaN → drop column)                    │
│   • Variance filter (zero variance → drop)                  │
│   • 90/10 stratified VIDEO split (not window split!)        │
│   • Sample weights = class weight × per-video weight        │
│   • HIGH_RISK_SCALE=1.5 (missing a charge costs more)       │
│                                                             │
│  Phase 2: 5-fold GroupKFold CV per model                   │
│   • Pipeline: Impute → Scale → VarThresh → SelectKBest(120) │
│   • 7 models: LogReg, RF, ExtraTrees, GBM, MLP, XGB, LGBM  │
│   • Each fold trains on ~80% videos, validates on ~20%      │
│   • All 5 fold models are KEPT → FoldBaggedModel            │
│                                                             │
│  Phase 3: Optuna tuning (30 trials per tree model)         │
│   • Tunes n_estimators, max_depth, learning_rate, etc.      │
│                                                             │
│  Phase 4: Top-3 ensemble                                    │
│   • VotingClassifier of best 3 model templates              │
│   • Also fold-bagged                                        │
│                                                             │
│  Phase 5: Threshold tuning (OOF probabilities)             │
│   • Scans 0.43–0.58 range for best macro F1                 │
│   • Equalizes per-class F1 between high_risk / low_risk     │
│                                                             │
│  Phase 6: Honest test evaluation (touched exactly once)    │
│   • Reports per-class precision/recall/F1                   │
│   • Saves model + thresholds to outputs/models/             │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  inference_engine.py / run_task1_from_video.py              │
│  • DLC → pose CSV → features → FoldBaggedModel.predict()   │
│  • FoldBaggedModel averages softmax from all 5 fold models  │
│  • Majority-vote smoothing over 5 consecutive windows       │
│  • Outputs: annotated MP4 + timeline PNG + predictions CSV  │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Domain Knowledge — What Makes an Elephant High Risk?

Elephants exhibit predictable body language before and during a charge. The features are designed to capture these signals:

| Body Part | High-Risk Signal | Why It Matters |
|---|---|---|
| **Head** | Head raised high, above body center | Alert/charge posture — head goes up before a charge |
| **Ears** | Ears spread wide AND held rigid (not flapping) | Broadside threat display; flapping ears = bluff charge |
| **Trunk** | Trunk curled UP toward chest | Pre-charge posture; extended/sweeping trunk = foraging |
| **Tail** | Tail slightly raised, not stiff/pressed down | Arousal signal |
| **Body** | Fast forward velocity toward vehicle | Direct approach = highest danger |
| **Gait** | Long strides, synchronized feet | Determined walking vs grazing shuffle |

**Key counter-intuitions discovered in data:**
- `trunk_curl_score` is **INVERTED** — low_risk foraging elephants curl their trunk MORE (picking up food) than charging elephants. Charging trunk goes UP, not curled down.
- `tail_stiffness_score` is **INVERTED** — resting elephants have a more stiffly-held tail than alert ones.
- `body_speed` is a **confound** — some calm videos have fast-moving elephants (walking away) and some threat videos have still elephants (broadside display). Removed from features.

---

## 3. Feature Categories (What the Model Sees)

Each raw signal is summarized over the 30-frame window into 9 statistics:
**mean, std, min, max, range, slope, median, IQR, skew**

### 3.1 Per-Body-Part Kinematics
For all 11 body parts (head, trunk_base, trunk_tip, left_ear, right_ear, body_center, 4 feet, tail_base):

| Feature | What it measures |
|---|---|
| `{part}_speed` | Pixel distance moved per frame (velocity magnitude) |
| `{part}_accel` | Change in speed per frame |
| `{part}_jerk` | Change in acceleration (smoothness indicator) |
| `{part}_turn_rate` | How fast the body part changes direction (degrees/frame) |
| `{part}_dir` | Current movement direction (circular stats) |

### 3.2 Head Features
| Feature | Domain meaning |
|---|---|
| `head_elevation_ratio` | (body_center_y − head_y) / bbox_height. **Positive = head raised.** High in alert/charge. |
| `head_rel_x/y` | Head position relative to body center |
| `head_height` | Same as head_rel_y (alias) |
| `head_body_distance_norm` | Head-to-body distance, scale-free |
| `head_rel_speed` | Head speed relative to body speed (isolates neck movement) |

### 3.3 Trunk Features
| Feature | Domain meaning |
|---|---|
| `trunk_length` / `trunk_length_norm` | Physical length of trunk (base to tip) |
| `trunk_extension_ratio` | trunk_length / max possible trunk length — how extended the trunk is |
| `trunk_curl_angle` | Angle at trunk_base between head→base and base→tip vectors. 180°=straight, <90°=curled |
| `trunk_curl_score` | (180 − curl_angle) / 180 — **BLACKLISTED** (inverted signal, see §5) |
| `trunk_swing_amplitude` | How much trunk swings side to side (foraging behavior) |
| `trunk_swing_frequency` | Cycles per second of trunk swing |
| `trunk_bend_angle` | How much trunk bends relative to head-trunk direction |
| `trunk_body_angle` | Angle between trunk axis and body axis |
| `trunk_rel_speed` | Trunk tip speed relative to body speed |

### 3.4 Ear Features
| Feature | Domain meaning |
|---|---|
| `ear_span` / `ear_span_norm` | Distance between left and right ear tips, scale-free |
| `ear_expansion_ratio` | Ear span / body length — how wide ears are spread relative to body |
| `ear_asymmetry` | Difference in left/right ear distances from head |
| `ear_body_angle` | Angle between ear axis and body axis |
| `ear_flap_rate` | Peaks per second in average ear speed — flapping = thermo-regulation or bluff |
| `ear_rigidity_score` | mean(ear_span_norm) / std(ear_span_norm) — HIGH when ears held wide and still (alarm) |

### 3.5 Body/Gait Features
| Feature | Domain meaning |
|---|---|
| `forward_velocity` | Speed along the body's forward axis (head→tail direction) |
| `lateral_velocity` | Speed perpendicular to the body axis |
| `trajectory_straightness` | Net displacement / total path length — 1=straight line, 0=random walk |
| `gait_symmetry` | 1 / feet_motion_asymmetry — how balanced left/right foot movements are |
| `stride_length_norm` | Front-to-rear foot distance, scale-free |
| `feet_motion_mean/std` | Average and variability of all four feet speeds |
| `body_ang_vel` | How fast the whole elephant is rotating |
| `upper_vs_body_motion_ratio` | Upper body motion relative to global body motion (head/trunk activity) |

### 3.6 Tail Features
| Feature | Domain meaning |
|---|---|
| `tail_elevation_ratio` | (body_center_y − tail_y) / bbox_height — positive = tail raised |
| `tail_stiffness_score` | mean(tail_elevation) / std(tail_elevation) — **BLACKLISTED** (inverted, see §5) |
| `tail_motion_amplitude` | Swing amplitude of tail movement |

### 3.7 Composite / Engineered Features
| Feature | Formula | Domain meaning |
|---|---|---|
| `aggression_composite_score` | 0.70 × head_elevation_ratio_mean + 0.30 × (ear_rigidity_score/20) | Combines the two signals that are VERIFIED correct direction |
| `charge_forward_score` | max(forward_velocity) in window | Peak forward rush speed — direct charge indicator |
| `hull_compactness` | ConvexHull_area / bounding_box_area | Compact posture (high) vs spread-out (low) |
| `ear_flap_count` | Peak count in ear speed signal | Bluff vs sustained threat (bluff = more flaps) |
| `body_stationarity` | 1 / body_speed | Inverse of movement — still elephant = broadside display |

### 3.8 Rhythm / Frequency Features
For key signals (body_speed, trunk_tip_speed, head_speed, feet_motion, ear_span):

| Feature | What it measures |
|---|---|
| `{signal}_burst_count` | Number of speed bursts (mean + 1.5 std threshold) |
| `{signal}_dom_freq` | Dominant oscillation frequency (FFT) |
| `{signal}_spec_entropy` | Spectral entropy — low = rhythmic, high = chaotic |
| `{signal}_lag1_autocorr` | How much current value predicts next value |

### 3.9 Pairwise Distances
19 body-part pairs tracked (head-trunk, ear-ear, foot-foot, body_center to all parts), each with raw and body-scale-normalized versions.

### 3.10 Features Excluded (Blacklist)
| Feature | Reason |
|---|---|
| All `vis_*` features | Vision features aren't available at inference time (no bounding box extractor runs live) |
| `body_speed_*` all stats | Inverted confound: video-level filming distance dominates the signal |
| `body_speed_norm_*` | Same — even normalized version corrupted by film style |
| `dist_body_center_trunk_tip_*` | Raw pixel distance — camera-dependent, not scale-free |
| `dist_body_center_head_*` | Same |
| `trunk_curl_score` | **INVERTED**: low_risk=0.269 > high_risk=0.186 (foraging curls trunk) |
| `tail_stiffness_score` | **INVERTED**: low_risk=2.677 > high_risk=1.510 (resting tail is stiffer) |
| `vis_person_*` | Not useful for the task; shortcut that doesn't generalize |

---

## 4. Algorithms Explained

### 4.1 DeepLabCut (DLC) — Pose Estimation
DLC is a deep neural network (ResNet backbone) trained on annotated frames. Given a video frame, it outputs:
- `(x, y)` pixel coordinates for each of 11 body parts
- `likelihood` (0–1) confidence score per keypoint

**Confidence filtering:** Any keypoint with `likelihood < 0.20` is masked to `NaN`. This prevents bad guesses from corrupting features. Short gaps (≤4 frames) are filled by linear interpolation. Impossible jumps (>250 pixels between frames) are removed.

### 4.2 Sliding Window Aggregation
Instead of classifying individual frames, the system classifies **30-frame windows** (= 1.2 seconds at 25fps). Windows overlap with a **stride of 5 frames** (0.2 second steps). This:
- Captures behavior over time (not just a single pose)
- Makes the model more robust to individual frame noise
- Produces enough training samples from limited video data

Each window → one row in the dataset with ~800+ features (9 stats × ~90 signals).

### 4.3 Biological Aggression Index (BAI)
A handcrafted composite score (0–1) used for label quality filtering only — NOT as a model feature.

```
BAI = 0.45 × norm(optical_flow_peak)
    + 0.30 × norm(head_elevation_ratio)
    + 0.20 × (vehicle_overlap > 0.01)
    + 0.05 × norm(body_speed)
```

**Where the weights come from (domain logic):**
- Optical flow = camera-independent motion energy — strongest unambiguous signal
- Head elevation = the most reliable physical posture cue for aggression
- Vehicle overlap = elephant is near/touching the camera car = highest immediate danger
- Body speed = weakest signal (inverted in some videos), given lowest weight

BAI is only used to DISCARD extreme mislabels (user-labeled high_risk windows with BAI < 0.05, or low_risk with BAI > 0.98). The default is to trust the user's manual labels.

### 4.4 GroupKFold Cross-Validation
Standard K-Fold randomly splits windows — this would put windows from the same video in both train and test sets, causing data leakage (the model memorizes video style, not behavior).

**GroupKFold** splits by VIDEO ID. Each fold:
- Train: ~80% of videos (all their windows)
- Validate: remaining ~20% of videos (completely unseen videos)

This gives a realistic measure of how well the model generalizes to new, unseen elephants and filming conditions.

### 4.5 FoldBaggedModel
Instead of throwing away the 5 fold-trained models after CV scoring, we keep all of them. At prediction time, all 5 models independently predict probabilities, and the final answer is their **average**.

```
FoldBaggedModel prediction for window W:
  prob_fold1 = model_1.predict_proba(W)   # e.g. [0.7, 0.3]
  prob_fold2 = model_2.predict_proba(W)   # e.g. [0.6, 0.4]
  prob_fold3 = model_3.predict_proba(W)   # e.g. [0.8, 0.2]
  prob_fold4 = model_4.predict_proba(W)   # e.g. [0.65, 0.35]
  prob_fold5 = model_5.predict_proba(W)   # e.g. [0.72, 0.28]
  final = mean([0.7,0.6,0.8,0.65,0.72], [0.3,0.4,0.2,0.35,0.28])
        = [0.694, 0.306]  →  predict: high_risk
```

**Why this helps with a small dataset (63 videos):** Each fold model is trained on only ~50 videos. High fold-to-fold variance is expected. Averaging 5 diverse models reduces this variance — similar to Random Forest averaging many trees.

### 4.6 Sample Weighting
Two factors multiply to give each training window a weight:
1. **Class weight:** `n_total / (2 × n_class)` — standard balanced class weight
2. **Safety multiplier:** HIGH_RISK_SCALE = 1.5 — high_risk windows are weighted 50% heavier because the cost of missing a charge is much worse than a false alarm
3. **Video weight:** `n_videos / windows_in_this_video` — videos with fewer windows (short clips) get up-weighted so they're not drowned out by long videos

### 4.7 Feature Selection (SelectKBest)
From ~800 raw features, SelectKBest with `f_classif` (ANOVA F-statistic) picks the top 120. It ranks each feature by how well it separates high_risk from low_risk class means, corrected for variance. This:
- Removes noise features that hurt generalization
- Speeds up training
- Reduces overfitting on small datasets

### 4.8 Optuna Hyperparameter Tuning
Optuna uses **Tree-structured Parzen Estimator (TPE)** — a Bayesian optimizer. It learns which hyperparameter combinations give good CV F1, and samples more promising regions. 30 trials per model is enough to substantially improve over defaults.

**Parameters searched per model:**
- **RF / ExtraTrees:** n_estimators (100–800), max_depth (3–22), min_samples_split, min_samples_leaf, max_features
- **XGBoost / LightGBM:** n_estimators, max_depth, learning_rate, subsample, colsample_bytree (or num_leaves)
- **MLP:** hidden layer sizes (3 presets), learning_rate, alpha

### 4.9 Threshold Tuning
By default, classifiers predict class 1 if `P(class=1) ≥ 0.5`. We search the range 0.43–0.58 on out-of-fold probabilities (no data leakage) to find the threshold that **maximizes macro F1** — which naturally equalizes per-class F1 since macro F1 = average of both class F1s.

### 4.10 Temporal Smoothing at Inference
After predicting one label per window, a majority-vote over the last 5 consecutive windows is applied. This prevents flickering labels (e.g., single `high_risk` window inside a calm stretch).

---

## 5. Errors That Blocked Correct Predictions (and Fixes)

### Error 1 — Inverted Features in Training
**Symptom:** F1 scores stuck at 50–68% across all models.  
**Root cause:** `trunk_curl_score`, `tail_stiffness_score`, and `aggression_composite_score` were computed with the wrong direction relative to the actual user labels. Low_risk elephants (foraging) scored HIGHER on trunk_curl than high_risk (charging). These inverted features teach the model the opposite of reality.  
**Fix:** Measured actual means per class across the full dataset with `labels_binary.csv`. Blacklisted the two inverted features. Fixed `aggression_composite_score` to use only verified-correct signals (head_elevation + ear_rigidity).

### Error 2 — BAI Filter Causing Severe Class Imbalance
**Symptom:** After relabeling, got 141 high_risk vs 50 low_risk segments instead of the balanced ~310 vs 332 from user labels.  
**Root cause:** The `bai_excl_lr=0.85` threshold discarded low_risk windows where elephants were moving (grazing walks have high optical flow → high BAI → incorrectly excluded). 85% of low_risk labels were being removed.  
**Fix:** Changed BAI filter thresholds to `bai_excl_hr=0.05` and `bai_excl_lr=0.98`. Now only catches truly extreme contradictions. ~99% of user labels are preserved.

### Error 3 — labels_binary_corrupted Used Instead of User Labels
**Symptom:** Class distribution was badly imbalanced even before BAI filtering; model always predicted low_risk.  
**Root cause:** An older, corrupted/BAI-only label file was being used as the ground truth instead of the user's manually-annotated `labels_binary.csv`.  
**Fix:** Hardcoded `labels_binary.csv` as the only source of truth in both `dataset_pipeline.py` and `relabel_biological.py`. BAI is now only a quality filter, never the primary labeler.

### Error 4 — FoldBaggedModel Crash at Inference
**Symptom:** `Can't get attribute 'FoldBaggedModel' on <module '__main__'>` when running `run_task1_from_video.py`.  
**Root cause:** `FoldBaggedModel` was defined inside `train_pipeline.py`. When `joblib.load()` deserializes the saved model file, it needs to import the class — but `inference_engine.py` doesn't import `train_pipeline.py`.  
**Fix:** Moved `FoldBaggedModel` to `model_utils.py`. Both `train_pipeline.py` and `inference_engine.py` import it from there. joblib deserialization now works from any script.

### Error 5 — Wrong Python Environment
**Symptom:** `ModuleNotFoundError: No module named 'seaborn'` and other missing packages.  
**Root cause:** Using the Anaconda `dlc_gui` env path directly instead of the active `ele_venv`.  
**Fix:** Always run `python` directly (never `C:\...\dlc_gui\python.exe`). All required packages installed into `ele_venv`:
```
pandas scikit-learn lightgbm xgboost optuna seaborn matplotlib joblib shap imbalanced-learn scipy tqdm opencv-python
```

### Error 6 — body_speed Inverted (Video Confound)
**Symptom:** Body speed was a strong predictor but in the wrong direction. Some calm videos have fast-moving elephants; some threat videos have still elephants (broadside display).  
**Root cause:** Filming distance and elephant behavior in the specific recorded videos caused `body_speed` to anti-correlate with risk label at the dataset level.  
**Fix:** Blacklisted ALL `body_speed_*` features (both raw and normalized).

---

## 6. Scripts — Purpose and Usage

| Script | Purpose | Key CLI Args |
|---|---|---|
| `config.py` | All constants, paths, body parts. Single source of truth. | — |
| `dlc_runner.py` | Runs DeepLabCut on raw videos to produce pose CSVs. | `--video`, `--out-dir` |
| `feature_engine.py` | DLC CSV → per-frame features → window aggregation. Library, not run directly. | — |
| `dataset_pipeline.py` | Build training dataset from pose CSVs + label file. | `--task1-labels`, `--no-balance`, `--max-windows-per-video` |
| `fuse_features.py` | Merge precomputed vision features into dataset CSV. | `--dataset`, `--vision-dir` |
| `relabel_biological.py` | BAI-based label quality filter. Primary: user labels. | `--original-labels`, `--bai-excl-hr`, `--bai-excl-lr`, `--bai-only` |
| `train_pipeline.py` | Full training: baseline → Optuna → ensemble → threshold → test eval. | `--task`, `--optuna-trials`, `--no-fold-bag` |
| `model_utils.py` | Defines `FoldBaggedModel`. Imported by train + inference. Do not remove. | — |
| `inference_engine.py` | Core prediction: model load, predict_proba, smoothing, output generation. | — |
| `run_task1_from_video.py` | End-to-end inference CLI: video in → annotated video + predictions out. | `--video` |
| `inference_pipeline.py` | Alternative inference CLI supporting pose-CSV mode. | `--video`, `--pose-csv` |
| `batch_inference.py` | Run inference on a folder of videos. | `--video-dir`, `--out-dir` |
| `eda_report.py` | Generate EDA plots and class-separation statistics. | — |
| `audit_labels.py` | Check label file integrity and distribution. | — |
| `check_labels.py` | Verify label-to-video alignment. | — |

---

## 7. Parameters and Hyperparameters

### 7.1 Signal Processing (config.py)

| Parameter | Value | Meaning |
|---|---|---|
| `FPS` | 25 | Frames per second (auto-detected per video when possible) |
| `WINDOW_SIZE` | 30 | Frames per classification window = 1.2 seconds |
| `STEP` | 5 | Window stride in frames = 0.2 second steps |
| `MIN_LIKELIHOOD` | 0.20 | DLC keypoints below this confidence are masked to NaN |

### 7.2 Data Quality Filters (train_pipeline.py)

| Parameter | Value | Meaning |
|---|---|---|
| `NAN_THRESH` | 0.35 | Drop feature columns where >35% of values are NaN |
| `VarianceThreshold` | 0.0 | Drop constant columns (zero variance) |
| `TOP_K_FEATURES` | 120 | Keep top 120 features by ANOVA F-score |

### 7.3 Training Split

| Parameter | Value | Meaning |
|---|---|---|
| `TEST_SIZE` | 0.10 | 10% of VIDEOS held out as test set (never seen during training) |
| `CV_FOLDS` | 5 | 5-fold GroupKFold cross-validation (grouped by video ID) |
| `RANDOM_STATE` | 42 | Fixed seed for reproducibility |

### 7.4 Class Balancing

| Parameter | Value | Meaning |
|---|---|---|
| `HIGH_RISK_SCALE` | 1.5 | Safety multiplier — high_risk windows are 50% heavier |
| `class_weight` formula | `n_total / (2 × n_class)` | Standard balanced weighting per class |
| Video weight | `n_videos / n_windows_in_video` | Short videos aren't drowned out |

### 7.5 Threshold Tuning

| Parameter | Value | Meaning |
|---|---|---|
| Threshold search range | 0.43–0.58 | Narrow range prevents all-one-class bias |
| Threshold step | 0.01 | Granularity of search |
| Objective | macro F1 | Equalizes both class F1 scores |

### 7.6 BAI Filter (relabel_biological.py)

| Parameter | Value | Meaning |
|---|---|---|
| `bai_excl_hr` | 0.05 | Discard high_risk window only if BAI < 5% (essentially nothing moving) |
| `bai_excl_lr` | 0.98 | Discard low_risk window only if BAI > 98% (extreme contradiction only) |
| BAI weights | 0.45 / 0.30 / 0.20 / 0.05 | flow / head / vehicle / speed |

### 7.7 Default Model Hyperparameters (before Optuna)

| Model | Key Parameters |
|---|---|
| `LogReg` | max_iter=3000, class_weight=balanced |
| `RF` | n_estimators=400, class_weight=balanced |
| `ExtraTrees` | n_estimators=500, class_weight=balanced |
| `GBM` | n_estimators=250, learning_rate=0.05, max_depth=3 |
| `MLP` | hidden_layers=(256,128,64), relu, early_stopping |
| `XGBoost` | n_estimators=350, max_depth=5, lr=0.05, subsample=0.9 |
| `LightGBM` | n_estimators=350, lr=0.05, max_depth=6, num_leaves=64 |
| Optuna trials | 30 per model | |

### 7.8 Temporal Smoothing (config.py)

| Parameter | Value | Meaning |
|---|---|---|
| `SMOOTHING_METHOD` | "majority" | Majority vote over recent windows |
| `SMOOTHING_N_WINDOWS` | 5 | Look at last 5 predictions |

---

## 8. Directory Structure

```
ROOT/
├── config.py                    ← All constants and paths
├── model_utils.py               ← FoldBaggedModel class (shared)
├── feature_engine.py            ← Pose → features library
├── dataset_pipeline.py          ← Build training datasets
├── fuse_features.py             ← Merge vision features
├── relabel_biological.py        ← BAI-based label filter
├── train_pipeline.py            ← Full ML training pipeline
├── inference_engine.py          ← Core prediction engine
├── run_task1_from_video.py      ← Video-in → prediction-out CLI
├── inference_pipeline.py        ← Alternative inference CLI
├── batch_inference.py           ← Multi-video inference
├── eda_report.py                ← Exploratory data analysis
│
├── labels/
│   ├── labels_binary.csv        ← USER GROUND TRUTH (310 HR, 332 LR segments, 63 videos)
│   └── labels_binary_corrected.csv  ← BAI-filtered version (generated by relabel_biological.py)
│
├── pose_csvs/                   ← DLC output: one CSV per video
├── raw_videos/                  ← Original MP4 files
│
└── outputs/
    ├── datasets/
    │   └── task1_conflict_dataset.csv  ← Training dataset (windows × features)
    ├── models/
    │   ├── task1_best_model.pkl        ← Best single model (FoldBaggedModel)
    │   ├── task1_ensemble.pkl          ← Top-3 ensemble
    │   └── task1_thresholds.json       ← Optimized class thresholds
    ├── predictions/                    ← Per-video prediction CSVs
    ├── eda/                            ← EDA plots
    └── vision/                         ← Precomputed vision features (optical flow etc.)
```

---

## 9. Label File Format

### labels_binary.csv (source of truth)
```
video_id,start_frame,end_frame,label,arousal_mean,charge_mean
video_01,0,250,high_risk,0.8,0.7
video_01,300,700,low_risk,0.2,0.0
...
```
- **310 high_risk segments, 332 low_risk segments** across **63 videos**
- Segment-level: one row = one behavioral episode in a video
- `dataset_pipeline.py` maps each window center frame → segment label → training row

---

## 10. Rebuild From Scratch (Command Reference)

```powershell
Set-Location E:\DLC_project\ROOT

# Step 1 — Build base dataset (uses labels_binary.csv by default)
python dataset_pipeline.py --no-balance --max-windows-per-video 400

# Step 2 — Fuse precomputed vision features
python fuse_features.py

# Step 3 — Generate corrected labels (user labels primary, BAI filters extremes only)
python relabel_biological.py

# Step 4 — Rebuild with corrected labels
python dataset_pipeline.py --task1-labels labels\labels_binary_corrected.csv --no-balance --max-windows-per-video 400

# Step 5 — Re-fuse vision features into rebuilt dataset
python fuse_features.py

# Step 6 — Train (30 Optuna trials, 5-fold FoldBaggedModel for each of 7 models)
python train_pipeline.py --task task1 --optuna-trials 30
```
