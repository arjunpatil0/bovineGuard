# Bovine Distress Monitoring System - Implementation Plan

## Project Context

**Current State:**
- ✅ Existing BovineGuard system with Re-ID tracking (CBVD-5 + OpenCows2020)
- ✅ Behaviour classifier trained on 5 classes (EfficientNetB0, 95.84% accuracy)
- ✅ Raw distress videos collected in [`data/raw_videos/`](../data/raw_videos/)
- ✅ GPT-generated augmentation images in [`data/augmentation/`](../data/augmentation/)

**New Direction:**
Transform from pure tracking system to **behavior-based distress monitoring** with temporal analysis and explainable AI.

---

## Dataset Specifications (User-Confirmed)

| Parameter | Value |
|-----------|-------|
| **Augmentation Strategy** | Keep separate, document clearly, use sparingly during training only |
| **Dataset Status** | Incomplete - user will add more videos before running pipeline |
| **Classification Type** | Binary (normal vs distress) |
| **Folder Structure** | Preserve distress subtypes (lameness/posture/tail) for traceability |
| **Frame Extraction** | 5 FPS |
| **Train/Val/Test Split** | 70% / 15% / 15% at video level |
| **Duplicate Removal** | SSIM-based filtering |

**Current Video Count:**
- Normal: ~43 videos
- Distress/Lameness: ~25 videos
- Distress/Posture: ~25 videos
- Distress/Tail: ~9 videos
- **Total: ~102 videos** (more to be added)

---

## Implementation Strategy

### Phase 1: Model Verification (Execute Now)
Verify existing CBVD-5 behaviour model before proceeding.

### Phase 2-13: Pipeline Scripts (Create Now, Execute After Videos Added)
Create all automation scripts now. User will run them after adding complete video dataset.

---

## Phase 1: Verify and Archive Existing Models

### Objective
Validate the existing EfficientNetB0 behaviour classifier and archive it properly.

### Current Model Status
- **Model**: [`outputs_efficientnet/phase2_best.keras`](../outputs_efficientnet/phase2_best.keras)
- **Architecture**: EfficientNetB0 (ImageNet pretrained)
- **Classes**: 5 (drinking_water, foraging, lying_down, rumination, stand)
- **Input Size**: 224×224
- **Test Accuracy**: 95.84%
- **Macro F1**: 0.9559

**Per-Class Performance:**
| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| drinking_water | 0.9634 | 0.9916 | 0.9773 |
| foraging | 0.9703 | 0.9618 | 0.9660 |
| lying_down | 0.9114 | 0.9474 | 0.9290 |
| rumination | 0.9779 | 0.9170 | 0.9465 |
| stand | 0.9341 | 0.9884 | 0.9605 |

### Tasks

#### 1.1 Check for Overfitting
**Script**: `scripts/distress/verify_existing_model.py`

**Actions:**
- Load training history from [`outputs_efficientnet/log_phase2.csv`](../outputs_efficientnet/log_phase2.csv)
- Plot training vs validation curves (accuracy and loss)
- Check for divergence patterns
- Generate overfitting report

**Expected Output:**
- `checkpoints_archive/cbvd5_model/overfitting_analysis.png`
- `checkpoints_archive/cbvd5_model/verification_report.txt`

#### 1.2 Check Dataset Split Integrity
**Script**: `scripts/distress/check_dataset_leakage.py`

**Actions:**
- Verify [`data/dataset_v4_1/`](../data/dataset_v4_1/) was split at video/source level
- Check for frame-level leakage between train/val/test
- Analyze filename patterns for temporal correlation

**Expected Output:**
- `checkpoints_archive/cbvd5_model/split_integrity_report.txt`

#### 1.3 Run Grad-CAM Analysis
**Script**: Use existing [`scripts/gradcam.py`](../scripts/gradcam.py)

**Actions:**
- Generate Grad-CAM heatmaps for 2 samples per class (10 total)
- Verify model focuses on meaningful regions (cow body, posture, legs)
- Check for background/artifact memorization

**Expected Output:**
- `checkpoints_archive/cbvd5_model/gradcam_analysis/` (10 heatmap images)
- `checkpoints_archive/cbvd5_model/gradcam_summary.txt`

#### 1.4 Archive Complete Model
**Script**: `scripts/distress/archive_model.py`

**Actions:**
- Create [`checkpoints_archive/cbvd5_behaviour_model/`](../checkpoints_archive/cbvd5_behaviour_model/)
- Copy all artifacts:
  - `phase2_best.keras`
  - `class_names.json`
  - `metrics_phase2.json`
  - `report_phase2.txt`
  - `cm_phase2.png`
  - `training_curves.png`
  - All verification outputs
- Create `README.md` documenting model purpose and performance

**Expected Output:**
- Complete archived model with documentation
- Preserved for future reference and comparison

---

## Phase 2: Dataset Engineering - File Renaming

### Objective
Standardize video filenames for traceability and debugging.

### Current State
```
raw_videos/
├── normal/
│   ├── N (1).mp4
│   ├── N (2).mp4
│   └── Screen Recording 2026-05-21 at 4.00.02 PM.mp4
└── distress/
    ├── lameness/
    │   ├── L (1).mp4
    │   └── L (2).mp4
    ├── posture/
    │   └── Abnormal gait in HF Cattle #veterinary.mp4
    └── tail/
        └── Screen Recording 2026-05-21 at 1.33.58 PM.mp4
```

### Target State
```
raw_videos_renamed/
├── normal/
│   ├── NORMAL_001.mp4
│   ├── NORMAL_002.mp4
│   └── NORMAL_043.mp4
└── distress/
    ├── lameness/
    │   ├── DISTRESS_LAME_001.mp4
    │   └── DISTRESS_LAME_025.mp4
    ├── posture/
    │   ├── DISTRESS_POST_001.mp4
    │   └── DISTRESS_POST_025.mp4
    └── tail/
        ├── DISTRESS_TAIL_001.mp4
        └── DISTRESS_TAIL_009.mp4
```

### Script
**File**: `scripts/distress/01_rename_videos.py`

**Features:**
- Preserve original folder structure
- Generate sequential naming with zero-padding
- Create mapping CSV: `original_name → new_name`
- Dry-run mode for preview
- Copy (not move) to preserve originals

**Output:**
- `data/raw_videos_renamed/` (structured videos)
- `data/raw_videos_renamed/rename_mapping.csv` (traceability)

**Usage:**
```bash
# Preview changes
python scripts/distress/01_rename_videos.py --dry-run

# Execute renaming
python scripts/distress/01_rename_videos.py
```

---

## Phase 3: Dataset Engineering - Video-Level Splitting

### Objective
Split videos into train/val/test sets BEFORE frame extraction to prevent data leakage.

### Critical Requirement
**Split at VIDEO level, NOT frame level.**

This prevents temporal correlation leakage where consecutive frames from the same video appear in different splits.

### Target Structure
```
data/distress_dataset/
├── split_metadata.csv
├── train/
│   ├── normal/
│   │   ├── NORMAL_001.mp4
│   │   └── NORMAL_030.mp4  (70% of normal videos)
│   └── distress/
│       ├── lameness/
│       ├── posture/
│       └── tail/
├── val/
│   ├── normal/
│   └── distress/
└── test/
    ├── normal/
    └── distress/
```

### Script
**File**: `scripts/distress/02_split_videos.py`

**Features:**
- 70/15/15 split ratio
- Stratified by class (normal vs distress)
- Preserve distress subtype folders for traceability
- Random seed for reproducibility
- Class balance verification
- Generate split metadata CSV

**Output:**
- `data/distress_dataset/train/` (70% videos)
- `data/distress_dataset/val/` (15% videos)
- `data/distress_dataset/test/` (15% videos)
- `data/distress_dataset/split_metadata.csv`

**Metadata CSV Columns:**
```
video_name, original_path, split, class, subtype, duration_sec, fps
```

**Usage:**
```bash
python scripts/distress/02_split_videos.py \
  --input data/raw_videos_renamed \
  --output data/distress_dataset \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --test-ratio 0.15 \
  --seed 42
```

---

## Phase 4: Dataset Engineering - Frame Extraction

### Objective
Extract frames at 5 FPS from split videos while maintaining traceability.

### Frame Naming Convention
```
{VIDEO_NAME}_f{FRAME_NUMBER:05d}.jpg

Examples:
NORMAL_001_f00023.jpg
DISTRESS_LAME_003_f00122.jpg
DISTRESS_POST_007_f00089.jpg
```

This naming preserves:
- Source video identity
- Frame sequence number
- Class and subtype information

### Target Structure
```
data/distress_dataset/
├── train/
│   ├── normal/
│   │   ├── NORMAL_001_f00001.jpg
│   │   ├── NORMAL_001_f00002.jpg
│   │   └── ...
│   └── distress/
│       ├── lameness/
│       ├── posture/
│       └── tail/
├── val/
└── test/
```

### Script
**File**: `scripts/distress/03_extract_frames.py`

**Features:**
- Extract at 5 FPS (configurable)
- Maintain folder structure
- Skip corrupted videos with logging
- Progress bar per video
- Generate extraction metadata

**Output:**
- Extracted frames in respective split folders
- `data/distress_dataset/extraction_metadata.csv`

**Metadata CSV Columns:**
```
frame_path, source_video, frame_number, timestamp_sec, split, class, subtype
```

**Usage:**
```bash
python scripts/distress/03_extract_frames.py \
  --input data/distress_dataset \
  --fps 5 \
  --quality 95
```

---

## Phase 5: Dataset Engineering - Duplicate Frame Removal

### Objective
Remove near-duplicate frames to prevent overfitting and reduce dataset redundancy.

### Strategy
Use **SSIM (Structural Similarity Index)** to detect and remove consecutive near-duplicate frames.

**Threshold**: SSIM > 0.95 → consider duplicate

### Script
**File**: `scripts/distress/04_remove_duplicates.py`

**Features:**
- SSIM-based similarity detection
- Process within each video's frames (not across videos)
- Keep first frame of duplicate sequence
- Generate removal report
- Preserve original frames in backup folder (optional)

**Output:**
- Cleaned frames (duplicates removed)
- `data/distress_dataset/duplicate_removal_report.csv`

**Report Columns:**
```
video_name, original_frame_count, removed_count, final_count, removal_percentage
```

**Usage:**
```bash
python scripts/distress/04_remove_duplicates.py \
  --input data/distress_dataset \
  --threshold 0.95 \
  --backup
```

---

## Phase 6: Dataset Engineering - Metadata Generation

### Objective
Create comprehensive metadata CSV for the entire dataset.

### Master Metadata File
**File**: `data/distress_dataset/master_metadata.csv`

**Columns:**
```csv
frame_path, filename, source_video, frame_number, timestamp_sec, split, class, binary_class, subtype, width, height, file_size_kb
```

**Example Rows:**
```csv
train/normal/NORMAL_001_f00023.jpg, NORMAL_001_f00023.jpg, NORMAL_001.mp4, 23, 4.6, train, normal, normal, none, 1920, 1080, 245
train/distress/lameness/DISTRESS_LAME_003_f00122.jpg, DISTRESS_LAME_003_f00122.jpg, DISTRESS_LAME_003.mp4, 122, 24.4, train, distress, distress, lameness, 1920, 1080, 312
```

### Script
**File**: `scripts/distress/05_generate_metadata.py`

**Features:**
- Scan all frames in train/val/test
- Extract image properties (dimensions, file size)
- Link to source video
- Binary class mapping (normal/distress)
- Subtype preservation
- Dataset statistics summary

**Output:**
- `data/distress_dataset/master_metadata.csv`
- `data/distress_dataset/dataset_statistics.json`

**Statistics JSON:**
```json
{
  "total_frames": 15420,
  "train_frames": 10794,
  "val_frames": 2313,
  "test_frames": 2313,
  "class_distribution": {
    "normal": 7710,
    "distress": 7710
  },
  "subtype_distribution": {
    "lameness": 3200,
    "posture": 3100,
    "tail": 1410
  }
}
```

**Usage:**
```bash
python scripts/distress/05_generate_metadata.py \
  --input data/distress_dataset \
  --output data/distress_dataset/master_metadata.csv
```

---

## Phase 7: Cow Detection and Crop Generation

### Objective
Use existing Re-ID tracking system to generate cow-centric crops from frames.

### Why Cow Crops?
- Reduces background bias
- Improves classifier focus on cow body/posture
- Enables per-cow distress tracking
- Consistent with existing BovineGuard pipeline

### Strategy
Leverage existing detection pipeline:
- YOLOv8 cow detection
- ByteTrack for temporal consistency
- Crop generation with padding

### Target Structure
```
data/distress_dataset_crops/
├── train/
│   ├── normal/
│   │   ├── NORMAL_001_f00023_crop_01.jpg
│   │   ├── NORMAL_001_f00023_crop_02.jpg  (multiple cows per frame)
│   │   └── ...
│   └── distress/
│       ├── lameness/
│       ├── posture/
│       └── tail/
├── val/
├── test/
└── crop_metadata.csv
```

### Script
**File**: `scripts/distress/06_generate_cow_crops.py`

**Features:**
- Use existing YOLOv8 detection
- Apply ByteTrack for stable IDs
- Generate crops with 10% padding
- Filter low-confidence detections (< 0.5)
- Handle multi-cow frames
- Preserve frame-to-crop mapping

**Output:**
- Cropped cow images
- `data/distress_dataset_crops/crop_metadata.csv`

**Crop Metadata Columns:**
```
crop_path, source_frame, cow_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, confidence, split, class, subtype
```

**Usage:**
```bash
python scripts/distress/06_generate_cow_crops.py \
  --input data/distress_dataset \
  --output data/distress_dataset_crops \
  --conf-threshold 0.5 \
  --padding 0.1
```

---

## Phase 8: Train New Binary Distress Classifier

### Objective
Train a NEW binary classifier (normal vs distress) from scratch using ImageNet pretrained weights.

### Critical Decision
**DO NOT continue from CBVD-5 checkpoint.**

Train fresh model because:
- Different task (distress vs behaviour)
- Different class structure (binary vs 5-class)
- Avoid negative transfer
- Clean evaluation

### Model Architecture
**Backbone**: EfficientNetB0 (ImageNet pretrained)

**Rationale:**
- Proven performance on CBVD-5 (95.84% accuracy)
- Lightweight (5.3M parameters)
- Good for small datasets
- Fast inference

**Alternative Options** (if needed):
- MobileNetV3-Small (even lighter)
- ConvNeXt-Tiny (better feature learning)

### Training Strategy

#### Stage 1: Train Head Only (Frozen Backbone)
- **Epochs**: 20
- **Learning Rate**: 1e-3
- **Optimizer**: Adam
- **Frozen Layers**: All backbone layers
- **Trainable**: Classification head only

#### Stage 2: Fine-Tune Top Layers
- **Epochs**: 40
- **Learning Rate**: 1e-4
- **Optimizer**: Adam
- **Unfrozen Layers**: Top 30 layers of backbone
- **Early Stopping**: Patience 10 epochs

### Regularization Techniques
- **Dropout**: 0.3 in classification head
- **Label Smoothing**: 0.1
- **Class Weights**: Computed from training distribution
- **Early Stopping**: Monitor validation loss
- **ReduceLROnPlateau**: Factor 0.5, patience 5

### Data Augmentation
**Training Augmentation:**
```python
- RandomBrightness: ±20%
- RandomContrast: ±20%
- RandomHorizontalFlip: 50%
- RandomRotation: ±10°
- GaussianBlur: σ=0.5-1.5
```

**Validation/Test**: No augmentation (only resize + normalize)

### GPT Augmentation Usage
**Strategy**: Selective and documented

- **Location**: Keep in separate folder [`data/augmentation/`](../data/augmentation/)
- **Usage**: Add 5-10% to training set only
- **Documentation**: Log in training report
- **Transparency**: Clearly state in presentation

**Implementation:**
```python
# Add augmentation images to training loader
augmentation_weight = 0.05  # 5% of training data
```

### Script
**File**: `scripts/distress/07_train_distress_classifier.py`

**Features:**
- Two-phase training (frozen → fine-tune)
- Class weight balancing
- Comprehensive logging
- Checkpoint saving (best validation accuracy)
- Training curves visualization
- Confusion matrix generation
- Classification report

**Output:**
- `models/distress_classifier/best_model.keras`
- `models/distress_classifier/class_names.json` → `["normal", "distress"]`
- `models/distress_classifier/training_log.csv`
- `models/distress_classifier/training_curves.png`
- `models/distress_classifier/confusion_matrix.png`
- `models/distress_classifier/classification_report.txt`
- `models/distress_classifier/training_config.json`

**Usage:**
```bash
python scripts/distress/07_train_distress_classifier.py \
  --data data/distress_dataset_crops \
  --output models/distress_classifier \
  --backbone efficientnetb0 \
  --img-size 224 \
  --batch-size 32 \
  --phase1-epochs 20 \
  --phase2-epochs 40 \
  --use-augmentation \
  --augmentation-ratio 0.05
```

---

## Phase 9: Model Evaluation with Grad-CAM

### Objective
Scientifically evaluate the distress classifier and generate explainable AI outputs.

### Evaluation Metrics

#### 9.1 Classification Metrics
**Script**: `scripts/distress/08_evaluate_classifier.py`

**Metrics:**
- Accuracy
- Precision (per class)
- Recall (per class) ← **MOST IMPORTANT for distress**
- F1-Score (per class)
- ROC Curve + AUC
- Confusion Matrix

**Priority**: **Maximize recall for distress class**
- Missing distress is worse than false alarms
- Target: Distress recall > 0.90

**Output:**
- `models/distress_classifier/evaluation_report.txt`
- `models/distress_classifier/roc_curve.png`
- `models/distress_classifier/metrics_summary.json`

#### 9.2 Grad-CAM Explainability
**Script**: `scripts/distress/09_generate_gradcam.py`

**Purpose:**
- Verify model focuses on meaningful regions
- Build trust through explainability
- Identify failure modes

**Good Behavior:**
- Focus on cow body, legs, posture, tail
- Attention to gait patterns
- Spine/back region for posture

**Bad Behavior:**
- Focus on background, fences, timestamps
- Attention to lighting, shadows
- Corner/edge artifacts

**Output:**
- `models/distress_classifier/gradcam_analysis/`
  - `normal_correct_01.png` (10 samples)
  - `distress_correct_01.png` (10 samples)
  - `false_positive_01.png` (5 samples)
  - `false_negative_01.png` (5 samples)
- `models/distress_classifier/gradcam_summary.txt`

#### 9.3 Failure Case Analysis
**Script**: `scripts/distress/10_analyze_failures.py`

**Analysis:**
- Identify misclassified samples
- Categorize failure modes:
  - Poor lighting
  - Occlusion
  - Multiple cows
  - Unusual camera angles
  - Temporary posture anomalies
- Generate failure report

**Output:**
- `models/distress_classifier/failure_analysis/`
  - `failure_cases.csv`
  - `failure_mode_distribution.png`
  - `failure_examples/` (image samples)

**Usage:**
```bash
# Run evaluation
python scripts/distress/08_evaluate_classifier.py \
  --model models/distress_classifier/best_model.keras \
  --data data/distress_dataset_crops/test

# Generate Grad-CAM
python scripts/distress/09_generate_gradcam.py \
  --model models/distress_classifier/best_model.keras \
  --data data/distress_dataset_crops/test \
  --samples-per-class 10

# Analyze failures
python scripts/distress/10_analyze_failures.py \
  --model models/distress_classifier/best_model.keras \
  --data data/distress_dataset_crops/test
```

---

## Phase 10: Temporal Distress Scoring System

### Objective
Implement temporal accumulation to avoid unreliable single-frame alerts.

### Problem with Single-Frame Predictions
- Cows naturally move irregularly
- Temporary postures occur (grooming, scratching)
- Noise causes prediction spikes
- Single-frame alerts are unreliable

### Solution: Temporal Distress Accumulation

#### Scoring Formula
For each tracked cow ID:

```python
distress_score[cow_id] = moving_average(
    last_N_predictions[cow_id],
    window_size=30  # 6 seconds at 5 FPS
)
```

#### Alert Trigger Condition
```python
if distress_score[cow_id] > threshold:
    if duration > min_duration_sec:
        trigger_alert(cow_id)
```

**Parameters:**
- `window_size`: 30 frames (6 seconds at 5 FPS)
- `threshold`: 0.7 (70% distress probability)
- `min_duration_sec`: 10 seconds

### Script
**File**: `scripts/distress/11_temporal_scoring.py`

**Features:**
- Per-cow distress score tracking
- Moving average smoothing
- Configurable window size and threshold
- Alert trigger logic
- Score history logging

**Output:**
- `outputs/distress_scores.csv`
- `outputs/alert_events.csv`

**Distress Scores CSV:**
```
frame, cow_id, raw_prediction, smoothed_score, alert_triggered
```

**Alert Events CSV:**
```
alert_id, cow_id, start_frame, end_frame, duration_sec, max_score, alert_type
```

**Usage:**
```bash
python scripts/distress/11_temporal_scoring.py \
  --video demo/test_video.mp4 \
  --model models/distress_classifier/best_model.keras \
  --window-size 30 \
  --threshold 0.7 \
  --min-duration 10
```

---

## Phase 11: Alert Generation System

### Objective
Generate persistent distress alerts with rich information.

### Alert Types
1. **Warning**: Distress score 0.6-0.7 for 10+ seconds
2. **High-Risk Alert**: Distress score > 0.7 for 10+ seconds
3. **Persistent Anomaly**: Distress score > 0.6 for 30+ seconds

### Alert Information
Each alert contains:
- **Cow ID**: Stable identity from Re-ID system
- **Distress Score**: Smoothed temporal score
- **Timestamp**: Start and end time
- **Duration**: How long distress persisted
- **Cropped Frame**: Visual evidence
- **Confidence**: Model confidence
- **Subtype Hint**: (if multiclass analysis available)

### Script
**File**: `scripts/distress/12_alert_engine.py`

**Features:**
- Real-time alert generation
- Alert deduplication (avoid repeated alerts for same cow)
- Alert cooldown period (5 minutes)
- Visual alert overlay on video
- Alert log export

**Output:**
- `outputs/alerts/alert_log.csv`
- `outputs/alerts/alert_frames/` (cropped evidence images)
- `outputs/video_with_alerts.mp4` (annotated video)

**Alert Log CSV:**
```
alert_id, cow_id, alert_type, start_time, end_time, duration_sec, max_score, frame_path
```

**Usage:**
```bash
python scripts/distress/12_alert_engine.py \
  --video demo/test_video.mp4 \
  --model models/distress_classifier/best_model.keras \
  --output outputs/alerts \
  --alert-threshold 0.7 \
  --cooldown-minutes 5
```

---

## Phase 12: Full Pipeline Integration

### Objective
Integrate all components into a unified distress monitoring pipeline.

### System Architecture

```mermaid
graph TD
    A[Video Feed] --> B[YOLOv8 Detection]
    B --> C[ByteTrack + Re-ID]
    C --> D[Stable Cow Identity]
    D --> E[Cow Crop Extraction]
    E --> F[Distress Classifier]
    F --> G[Temporal Scoring]
    G --> H[Alert Engine]
    H --> I[Visualization + Logging]
```

### Integrated Pipeline Script
**File**: `scripts/distress/13_full_pipeline.py`

**Features:**
- End-to-end processing
- Real-time or batch mode
- Configurable components
- Comprehensive logging
- Multi-output generation

**Outputs:**
1. **Annotated Video**: Bounding boxes, IDs, distress scores, alerts
2. **CSV Logs**: Frame-by-frame tracking and scoring
3. **Alert Reports**: Persistent distress events
4. **Dashboard HTML**: Interactive visualization

**Usage:**
```bash
# Process single video
python scripts/distress/13_full_pipeline.py \
  --video demo/test_video.mp4 \
  --output outputs/demo_run \
  --reid-model models/reid_best.pth \
  --distress-model models/distress_classifier/best_model.keras \
  --enable-alerts \
  --enable-gradcam

# Batch process multiple videos
python scripts/distress/13_full_pipeline.py \
  --video-dir demo/test_videos/ \
  --output outputs/batch_run \
  --batch-mode
```

---

## Phase 13: Demo and Presentation Preparation

### Objective
Create compelling demonstration materials for presentation.

### 13.1 Demo Video Selection
**Criteria:**
- Clear distress indicators visible
- Multiple cows for tracking demonstration
- Good lighting and camera angle
- 30-60 seconds duration

**Recommended Clips:**
- 1 normal behavior clip
- 2 distress clips (lameness + posture)

### 13.2 Demo Outputs

#### A. Annotated Video
**Features:**
- Bounding boxes with cow IDs
- Distress probability bar per cow
- Temporal score graph overlay
- Alert banners when triggered
- Grad-CAM heatmap toggle

**Script**: `scripts/distress/14_create_demo_video.py`

#### B. Side-by-Side Comparison
**Layout:**
- Left: Raw video
- Right: Annotated with distress analysis
- Bottom: Temporal score timeline

**Script**: `scripts/distress/15_create_comparison.py`

#### C. Evidence Sheet
**Content:**
- Alert event snapshots
- Grad-CAM explanations
- Temporal score graphs
- Alert summary table

**Script**: `scripts/distress/16_create_evidence_sheet.py`

#### D. Interactive Dashboard
**Features:**
- Video playback with timeline
- Per-cow distress score graphs
- Alert event list
- Grad-CAM gallery
- System metrics

**Script**: `scripts/distress/17_build_dashboard.py`

**Output**: `outputs/demo/dashboard.html`

### 13.3 Presentation Materials

#### Slide Deck Sections
1. **Problem Statement**: Why distress monitoring matters
2. **System Architecture**: Pipeline diagram
3. **Dataset**: Collection, processing, statistics
4. **Model Performance**: Metrics, Grad-CAM, failure analysis
5. **Temporal Analysis**: Why temporal scoring is critical
6. **Demo**: Live video walkthrough
7. **Limitations**: Honest discussion
8. **Future Work**: Multiclass, multi-camera, real-time

#### Key Talking Points
- **Not claiming medical diagnosis** - behavior-based monitoring only
- **Temporal analysis** - single-frame predictions are unreliable
- **Explainable AI** - Grad-CAM shows what model sees
- **Identity persistence** - leverages existing Re-ID system
- **Honest limitations** - small dataset, monocular, proof-of-concept

### 13.4 Limitation Documentation
**File**: `plans/LIMITATIONS_AND_FUTURE_WORK.md`

**Content:**
- Dataset size constraints
- Monocular camera limitations
- Binary classification simplification
- Proof-of-concept status
- No veterinary validation
- Future multiclass expansion
- Multi-camera fusion potential

---

## Project Directory Structure (Final)

```
bovineguard/
├── data/
│   ├── raw_videos/                    # Original videos (user adds more)
│   ├── raw_videos_renamed/            # Standardized naming
│   ├── distress_dataset/              # Split videos + frames
│   │   ├── train/
│   │   ├── val/
│   │   ├── test/
│   │   ├── master_metadata.csv
│   │   └── dataset_statistics.json
│   ├── distress_dataset_crops/        # Cow-centric crops
│   │