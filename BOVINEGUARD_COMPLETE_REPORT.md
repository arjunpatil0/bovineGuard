# BovineGuard — Complete Technical Report

> **One-sentence abstract:** BovineGuard is an identity-aware, occlusion-resilient cattle monitoring framework that fuses YOLOv8 detection, ByteTrack tracking, OpenCows2020 Re-ID embeddings, and EfficientNetB0 behaviour classification into a unified pipeline that maintains stable per-animal identities across occlusions and raises temporally-smoothed distress alerts — enabling reliable welfare profiling in dense monocular barn footage.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Novelty & Contributions](#2-novelty--contributions)
3. [System Architecture](#3-system-architecture)
4. [Datasets](#4-datasets)
5. [Model Details](#5-model-details)
6. [Complete Methodology](#6-complete-methodology)
7. [Inference Pipeline — End-to-End](#7-inference-pipeline--end-to-end)
8. [Key Engineering Decisions & Rationale](#8-key-engineering-decisions--rationale)
9. [Metrics Achieved](#9-metrics-achieved)
10. [Limitations](#10-limitations)
11. [Future Work & Applications](#11-future-work--applications)

---

## 1. Problem Statement

### 1.1 The Animal Welfare Gap

Livestock welfare monitoring at scale is one of the most underserved problems in precision agriculture. A single commercial dairy farm houses 200–2,000+ cows, and early detection of distress — lameness, dystocia, mastitis, respiratory illness, estrus — can save both the animal's life and significant revenue. A lame cow detected one week earlier means full lactation recovery; detected late it means culling.

Existing systems fall into two camps:

| Approach | Problem |
|---|---|
| Manual inspection by farm workers | Impossible at scale; subjective; only periodic |
| Wearable IoT sensors (pedometers, boluses) | Expensive per-unit; fitting requires handling; fails at herd scale |
| Camera + detection only | Cannot say *which specific animal* changed behaviour over time |

The fundamental unsolved problem is:

> **How do you track which individual cow has been showing distress-associated behaviour for the last 30 seconds, when 20 cows are moving through each other in a dense barn, regularly occluding each other?**

Standard multi-object tracking (MOT) systems lose identity the moment two cows overlap. The cow reappears with a new ID. Any temporal welfare reasoning built on top is immediately invalidated.

### 1.2 Why This Is Hard

- **Visual similarity:** Holstein Friesian cows have nearly identical body plan, similar size, and overlapping coat patterns. Distinguishing `Cow #3` from `Cow #7` from a ceiling camera is fundamentally difficult.
- **Occlusion:** In a dense herd, full occlusions of 1–5 seconds are routine during feeding, walking, and social interaction.
- **Monocular constraint:** Single fixed cameras (the industry standard for barn CCTV) provide no depth information.
- **Dynamic backgrounds:** Barn lighting changes significantly across morning/evening; hay, slurry, and equipment create cluttered backgrounds.
- **No paired ground-truth:** There exists no large publicly available dataset of per-cow behaviour annotations with stable identity ground truth.

---

## 2. Novelty & Contributions

### 2.1 Primary Contribution — Stable Identity Layer

We introduce a **Re-ID augmented stable identity layer** on top of ByteTrack. Standard ByteTrack assigns raw track IDs that fragment on occlusion. Our system adds:

- **Embedding extraction** per crop using an OpenCows2020-trained ResNet Re-ID model
- **Inactive gallery matching** — when a cow reappears, its embedding is matched against a gallery of recently-lost identities rather than creating a new ID
- **EMA gallery update** — gallery entries are updated with exponential smoothing across frames to resist single-frame noise
- **TTL eviction** — gallery entries are purged after 30 seconds of inactivity, preventing erroneous future re-matches
- **`stable_id` vs `raw_track_id`** — the system exposes two identity layers: ByteTrack's raw (fragmented) ID and our recovered stable ID

This directly addresses the known livestock MOT gap: **occlusion-resilient identity persistence in monocular crowded scenes.**

### 2.2 Secondary Contribution — BCIR (Behaviour-Conditioned Identity Recovery)

In ambiguous appearance-similarity ranges (near threshold), identity assignment is normally decided by embedding cosine similarity alone. We introduce **BCIR** — if the current predicted behaviour of an incoming track matches the recent behaviour history of a candidate gallery identity, the similarity score receives a positive boost. A behaviour mismatch incurs a penalty.

This is principled: if a cow was `ruminating` for the last 20 seconds, and a newly re-appearing track is predicted to be `ruminating`, that is evidence in favour of identity recovery.

### 2.3 Tertiary Contribution — Temporal Distress Scoring

Instead of single-frame binary alerts (which are noisy and produce false positives), we compute a **temporally smoothed distress score** per individual cow using Exponential Moving Average (EMA) over the binary distress model's output probability. Alerts fire only when the smoothed score exceeds a threshold — mimicking a farmer who watches a cow for several seconds before deciding it is in distress.

### 2.4 Custom Cow Pose Estimation Dataset

We manually annotated a **12-keypoint cow skeleton dataset** (139 train / 42 val images) for future pose-based distress detection, trained a YOLOv8n-pose model achieving **box mAP@50 = 97.5%**, **pose mAP@50 = 90.6%**. This constitutes an independent research artifact.

---

## 3. System Architecture

```
┌────────────────────────────────────────────────────────────────────────────┐
│                        BovineGuard Inference Pipeline                       │
│                                                                             │
│  Video Frame (BGR)                                                          │
│       │                                                                     │
│       ▼                                                                     │
│  ┌─────────────┐    conf=0.35, iou=0.50, imgsz=1280                        │
│  │  YOLOv8m    │    COCO class 19 (cow)                                     │
│  │  Detection  │──▶ bboxes + ByteTrack raw_track_id                        │
│  └─────────────┘                                                           │
│       │                                                                     │
│       ▼                                                                     │
│  ┌─────────────┐    Merge overlapping boxes (IoU>0.30 or containment>0.55) │
│  │ Box Merge + │    Safe crop extraction with boundary clamping             │
│  │ Crop Extract│                                                            │
│  └─────────────┘                                                           │
│       │                                                                     │
│       ▼                                                                     │
│  ┌─────────────┐    OpenCows2020 ResNet embedder                           │
│  │  Re-ID      │    128-dim L2-normalised embedding per crop               │
│  │  Embedder   │                                                            │
│  └─────────────┘                                                           │
│       │                                                                     │
│  ┌────┴────────────────────────────────────────┐                           │
│  │         Batched Inference (per frame)         │                           │
│  │                                               │                           │
│  │  ┌──────────────────┐  ┌──────────────────┐  │                           │
│  │  │ Behaviour Model  │  │  Distress Model  │  │                           │
│  │  │ EfficientNetB0   │  │ EfficientNetB0   │  │                           │
│  │  │ 5-class softmax  │  │ Binary sigmoid   │  │                           │
│  │  │ 224x224 input    │  │ 224x224 input    │  │                           │
│  │  └──────────────────┘  └──────────────────┘  │                           │
│  └──────────────────────────────────────────────┘                           │
│       │                                                                     │
│       ▼                                                                     │
│  ┌─────────────┐    Cosine similarity vs inactive gallery                   │
│  │  Re-ID      │    BCIR behaviour-conditioned score fusion                 │
│  │  Gallery    │    EMA gallery update / TTL eviction                       │
│  │  Assignment │    stable_id assigned                                      │
│  └─────────────┘                                                           │
│       │                                                                     │
│       ▼                                                                     │
│  ┌─────────────┐    Distress EMA (alpha=0.2) per stable_id                 │
│  │  Per-Cow    │    Behaviour majority-vote (15-frame window)               │
│  │  State      │    Box smoothing (alpha=0.82) + teleport guard             │
│  │  Update     │    Ghost track filter (min_track_frames=3)                 │
│  └─────────────┘                                                           │
│       │                                                                     │
│       ▼                                                                     │
│  ┌─────────────┐    Alert CSV log + cow_history.json                        │
│  │ Alert +     │    Timeline graphs per cow                                  │
│  │ Logging     │    System audio alarm (macOS afplay)                       │
│  └─────────────┘                                                           │
│       │                                                                     │
│       ▼                                                                     │
│  ┌─────────────┐    Annotated BGR frame (bboxes + labels + HUD)            │
│  │  Streamlit  │    KPI dashboard, distress charts, alert log, crop view    │
│  │  Dashboard  │    State machine: idle -> processing -> done               │
│  └─────────────┘                                                           │
└────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 State Machine Architecture (Streamlit)

Streamlit re-runs the entire Python script on every widget interaction. This is incompatible with a 30–90 second inference run. We implemented a **3-phase state machine** in `st.session_state`:

| Phase | Description | Widgets |
|---|---|---|
| `idle` | Upload + Run button | All widgets active |
| `processing` | Frame loop running, results stream to placeholders | **Zero interactive widgets** |
| `done` | Full dashboard reads from `session_state` cache | All widgets active again |

---

## 4. Datasets

### 4.1 CBVD-5 — Cattle Behaviour Video Dataset (5-class)

**Purpose:** Training the behaviour classification backbone.

**Source:** Internal curation — publicly sourced video clips (YouTube farm footage, academic demos) with manual frame-level annotation.

**Classes and welfare relevance:**

| Class | Description | Welfare Relevance |
|---|---|---|
| `drinking_water` | Head lowered to trough, tongue/lip movement | Dehydration monitoring |
| `foraging` | Head ground-level, step-and-graze pattern | Appetite and energy balance |
| `lying_down` | Body recumbent, legs tucked | Rest time critical for rumen health |
| `rumination` | Jaw cycling movement, stationary or lying | Digestive health indicator |
| `stand` | Upright stationary posture | Lameness/reluctance indicator |

**Dataset Construction Process:**

1. Raw videos sourced from diverse farm environments (indoor barn, outdoor paddock, milking parlour)
2. Videos split at **video level** — NOT frame level — to prevent data leakage
3. Frames extracted at 5 FPS to reduce temporal redundancy
4. Per-frame crops generated using YOLOv8 to isolate individual cows
5. Near-duplicate removal using perceptual hashing (dhash, Hamming threshold < 5)
6. Manual quality review — blurry, truncated, multi-cow crops removed
7. Structured naming: `NORMAL_001_f00023.jpg`, `DISTRESS_LAME_003_ID04_f00122.jpg`

**Split:** 70% train / 15% validation / 15% test (video-level)

**Class Weights (inverse frequency, applied in training loss):**

| Class | Weight |
|---|---|
| `drinking_water` | 0.884 |
| `foraging` | 0.624 |
| `lying_down` | 1.395 |
| `rumination` | 0.877 |
| `stand` | 2.451 |

`lying_down` and `stand` are up-weighted because they are rarer but welfare-critical. `foraging` is down-weighted as the majority class.

**Final test set:** 1,058 crop images across all 5 classes.

---

### 4.2 OpenCows2020 — Re-ID Dataset

**Purpose:** Training the individual cow identity embedder.

**Source:** Published benchmark from the University of Bristol. Paired images of individual cows in controlled/semi-controlled conditions, designed specifically for cow re-identification.

**Re-ID Training Results (OpenCows2020 evaluation split):**

| Metric | Value |
|---|---|
| Rank-1 accuracy | **98.89%** |
| Rank-5 accuracy | **99.78%** |

**Architecture:** ResNet metric learning backbone fine-tuned with triplet loss.

**Domain gap note:** OpenCows2020 images were taken in controlled conditions. Transfer to dense, occluded barn footage introduces a domain gap — this is why we use a conservative similarity threshold (0.45) rather than the commonly used 0.7–0.8.

---

### 4.3 Custom Distress Dataset (Binary Classification)

**Purpose:** Training the binary distress classifier (normal vs. distress).

**Construction:** Manually curated from multiple sources:
- YouTube clips of cattle showing clinical signs of distress (lameness, abnormal posture, raised tail)
- Normal healthy cattle activity clips for the negative class
- GPT-4V-assisted synthetic augmentation images for diversity *(clearly disclosed)*

**Internal distress subcategories (binary external labels):**

```
distress/
    lameness/     <- altered gait, reluctance to bear weight on affected limb
    posture/      <- hunched back, abnormal body carriage, arched spine
    tail/         <- raised or clamped tail (estrus, pain, digestive upset)
normal/           <- healthy standing, walking, foraging
```

**Why binary instead of multiclass:**

- Dataset too small for reliable 4-class multiclass learning
- Binary classification pools all distress subcategories, tripling effective class size
- Clinical use case: "Is this cow showing ANY distress indicator?" — not which specific type
- Subcategory labels preserved internally for debugging and future expansion

**Critical data integrity rule — video-level split enforced:**
Frames from the same source video must all appear in the same partition. Frame-level random splitting causes the model to memorise video-specific lighting/background features.

---

### 4.4 Custom Cow Pose Estimation Dataset

**Purpose:** Enable skeletal keypoint detection for future pose-based distress features.

**Construction:** Manual CVAT annotation on farm footage frames.

**Scale:**
- Train images: 139
- Validation images: 42
- Keypoints per cow: 12

**Keypoint schema and welfare applications:**

| Index | Keypoint | Welfare Use Case |
|---|---|---|
| 0 | Nose | Head position, ground contact |
| 1 | Right-Eye | Head orientation |
| 2 | Left-Eye | Head orientation |
| 3 | Neck | Posture arch indicator |
| 4 | Left-Front-Hoof | Lameness: weight bearing |
| 5 | Right-Front-Hoof | Lameness: weight bearing |
| 6 | Left-Back-Hoof | Lameness: weight bearing |
| 7 | Right-Back-Hoof | Lameness: weight bearing |
| 8 | Backbone | Spine curvature (hunching) |
| 9 | Tail-Root | Tail posture indicator |
| 10 | Back-Centre | Body length estimation |
| 11 | Stomach | Body condition score proxy |

**Training:** YOLOv8n-pose, 150 epochs, AdamW, imgsz=640, patience=40

---

## 5. Model Details

### 5.1 Detection — YOLOv8m

| Parameter | Value | Rationale |
|---|---|---|
| Weights | `yolov8m.pt` (pretrained COCO) | Medium > nano/small for dense occluded herds |
| Input size | 1280×1280 | Cows occupy 5–15% of frame; 640px loses detail |
| Detection confidence | 0.35 | Permissive enough to recover partial cows at edges |
| IoU threshold | 0.50 | Standard NMS |
| Class filter | COCO class 19 (cow) | Eliminates humans, equipment |
| `persist=True` | ByteTrack state preserved across frames | Required for temporal tracking |

---

### 5.2 Tracker — ByteTrack (Custom Config)

```yaml
# bytetrack_bovineguard.yaml — tuned for dense herds of 20+ cows

track_high_thresh: 0.35   # Matches det_conf — high-confidence confirmed pool
track_low_thresh:  0.10   # Second-pass: re-link lost tracks from weak detections only
new_track_thresh:  0.45   # Above det_conf: prevents noise-spawned ghost IDs
track_buffer:     180     # 6 seconds @ 30fps — cows occluded during dense movement
match_thresh:     0.85    # Strict IoU: prevents ID swap between adjacent cows
fuse_score:       True    # Fuse detection confidence into tracking score
```

**`track_buffer: 180` is the most important parameter.** Standard ByteTrack defaults use 30 frames (~1s). Dense barn occlusions last 3–6 seconds. With the default buffer, reappearing cows always get new IDs. Our 180-frame buffer keeps the dead track alive for our Re-ID gallery to recover it.

---

### 5.3 Re-ID Embedder

| Property | Value |
|---|---|
| Architecture | ResNet backbone, metric learning head |
| Output | 128-dim L2-normalised embedding |
| Similarity metric | Cosine similarity |
| Assignment threshold | 0.45 (conservative) |
| Gallery update | EMA with alpha=0.20 |
| TTL eviction | 30 seconds of inactivity |
| Checkpoint | `models/reid_best.pth` |

---

### 5.4 Behaviour Classifier — EfficientNetB0

**Architecture:**
```
EfficientNetB0 (ImageNet pretrained)
  -> GlobalAveragePooling2D
  -> Dense(256, ReLU)
  -> Dropout(0.4)
  -> Dense(5, softmax)
```

**Two-phase training:**

| Phase | Backbone | LR | Purpose |
|---|---|---|---|
| Phase 1 | Frozen | 1e-3 | Warm up classification head |
| Phase 2 | Fully unfrozen | 1e-5 | Fine-tune on domain-specific cow crops |

**Why EfficientNetB0?** Small dataset makes large models overfit. B0's compound scaling (depth/width/resolution) is optimally efficient. Inference at ~40fps on CPU at 224×224 — fits within our pipeline's throughput budget.

---

### 5.5 Distress Classifier — Binary EfficientNetB0

- Same EfficientNetB0 base with sigmoid output instead of softmax
- Output: P(distress) — probability of distress-associated behaviour
- Training prioritised recall on distress class (missing distress > false alarm)
- Checkpoint: `models/distress_binary_best.keras`

---

### 5.6 Cow Pose Model — YOLOv8n-pose

- Architecture: YOLOv8n-pose (lightweight, real-time capable)
- 12 keypoints per cow
- Training: 150 epochs, AdamW, patience=40
- Status: Trained and validated; awaiting integration into live distress pipeline

---

## 6. Complete Methodology

### 6.1 Dataset Generation — Manual Approach

```
1. Source identification
   -> YouTube: "cattle barn feeding", "cow ruminating", 
      "dairy cow lameness", "cow drinking water"

2. Video-level metadata capture
   -> URL, duration, lighting, breed visible, camera angle

3. Video-level split BEFORE frame extraction (prevent leakage)
   -> 70% train / 15% val / 15% test
   -> Same YouTube channel -> same split (source separation)

4. Frame extraction at 5 FPS (OpenCV)

5. YOLO cow detection -> individual cow crops

6. Manual quality review
   -> Remove: blurry, multi-cow, truncated, extreme lighting

7. Near-duplicate removal (perceptual hashing, Hamming < 5)

8. Class weight computation: weight_k = total / (n_classes * count_k)
```

### 6.2 Behaviour Model Training

```python
# Phase 1: Frozen backbone
base = EfficientNetB0(weights='imagenet', include_top=False)
base.trainable = False
x = GlobalAveragePooling2D()(base.output)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
output = Dense(5, activation='softmax')(x)

model.compile(
    optimizer=Adam(lr=1e-3),
    loss=CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)
# Train until val_loss plateau

# Phase 2: Full fine-tune
base.trainable = True
model.compile(optimizer=Adam(lr=1e-5), ...)
# EarlyStopping on val_accuracy, ModelCheckpoint on val_f1
```

### 6.3 Distress Scoring Algorithm (per cow, per frame)

```python
# 1. Raw distress probability from binary model
raw_d = distress_model.predict(crop)[0]   # sigmoid output

# 2. EMA smoothing (alpha=0.2 => 80% history weight)
if sid in distress_cache:
    distress_cache[sid] = 0.8 * distress_cache[sid] + 0.2 * raw_d
else:
    distress_cache[sid] = raw_d   # initialise on first detection

distress_score = distress_cache[sid]

# 3. Alert thresholds
# CRITICAL:  distress_score >= 0.85  -> red box, audio alarm
# WARNING:   distress_score >= 0.65  -> amber box
# NORMAL:    distress_score <  0.65  -> per-cow colour

# 4. Behaviour pattern anomaly detection
counts = per_id_behaviour_counts[sid]
total  = sum(counts.values())
if total >= 300:   # ~10 seconds of tracking history
    if stand_ratio >= 0.70 and rumination_ratio <= 0.10:
        anomaly_flag = "ANOMALY"   # prolonged standing, no rumination
```

**Why EMA with alpha=0.2?** A cow in genuine distress shows consistent symptoms across many frames. The 0.8 history weight means the score needs approximately 9–12 consecutive elevated-score frames to cross 0.85 threshold. This directly eliminates transient false positives from brief unusual postures.

### 6.4 Re-ID Gallery Assignment Logic

```python
embedding = reid_embedder.embed(crop)   # 128-dim, L2-normalised

# Match ONLY against inactive stable IDs (not currently visible)
candidates = [gid for gid in gallery if gid not in active_ids]

similarities = {
    gid: cosine(embedding, gallery[gid].embedding)
    for gid in candidates
}

# BCIR: behaviour-conditioned adjustment in ambiguous zone
for gid, sim in similarities.items():
    if sim_thresh - 0.05 <= sim <= sim_thresh + 0.10:
        if curr_behaviour in gallery[gid].recent_behaviours:
            sim += 0.03   # behaviour match boost
        elif len(gallery[gid].recent_behaviours) > 5:
            sim -= 0.02   # behaviour mismatch penalty

# Assignment
best_gid = max(similarities, key=similarities.get)
if similarities[best_gid] >= sim_thresh:
    stable_id = best_gid
    is_recovered = True
    # EMA update: new embedding contributes 20%
    gallery[best_gid].embedding = (
        0.80 * gallery[best_gid].embedding + 0.20 * embedding
    )
else:
    stable_id = new_id()   # create fresh stable identity

# TTL eviction
for gid in list(gallery.keys()):
    if time.time() - gallery[gid].last_seen > 30.0:
        del gallery[gid]
```

---

## 7. Inference Pipeline — End-to-End

A single `engine.process_frame(frame)` call executes 7 sequential steps:

### Step 1 — YOLO Track
YOLOv8m detects all cows in the 1280×1280 frame. ByteTrack (custom config) assigns `raw_track_id` values.

### Step 2 — Box Merge + Crop Extract
Fragmented detections from a single occluded cow are merged (IoU > 0.30 or containment > 0.55). `_safe_crop()` extracts each detection with pixel-boundary clamping. Degenerate crops (area ≤ 3px) discarded.

### Step 3 — Batched Behaviour + Distress Inference
All N crops stacked as `(N, 224, 224, 3)` batch. Both EfficientNetB0 models run one `.predict()` each. This amortises Python overhead and GPU memory allocation across all cows in the frame.

### Step 4 — Re-ID Gallery Assignment
Embeddings matched against inactive gallery. BCIR adjustment applied in the ambiguous similarity zone. `stable_id` assigned; `is_recovered` flag set.

### Step 5 — Per-Cow State Update
- Behaviour majority-vote over 15-frame rolling window (deque)
- Distress EMA (alpha=0.2) accumulated
- Box smoothing with velocity prediction (alpha=0.82) + teleport guard (180px threshold prevents smoother from tracking identity-swap artefacts)
- Ghost track filter: suppress tracks with fewer than 3 detections
- Behaviour anomaly detection (prolonged stand + low rumination)
- Alert generation via BehaviourLogger

### Step 6 — Frame Annotation
- Per-cow coloured bounding box (unique hue seeded by `stable_id`)
- Distress-aware colour override: red (CRITICAL), amber (WARN), unique per-cow (OK)
- Label: `#ID [R] RISK SCORE BEH[:3]` where `[R]` = identity recovered flag
- Mini HUD: frame index, cow count, total recovery events

### Step 7 — FPS
EMA FPS: `fps_ema = 0.9 * fps_ema + 0.1 * (1/frame_time)`

---

## 8. Key Engineering Decisions & Rationale

### 8.1 YOLOv8m over YOLOv8n/s
Earlier experiments with `yolov8n` detected 8–12 cows per frame in 20-cow test footage. YOLOv8m consistently detects 18–22. The 85MB size penalty is acceptable for a demo/research system.

### 8.2 1280×1280 Input Resolution
Cows in wide-angle barn footage occupy 5–15% of frame width. At 640×640, sub-100px bounding boxes degrade detection quality significantly. 1280px preserves detail in these small regions.

### 8.3 Conservative Re-ID Threshold (0.45)
A **false identity merge** (two different cows get same `stable_id`) corrupts both cows' complete welfare timeline. A **false fragmentation** (one cow gets two `stable_id` values) is benign — one short track eventually evicts. We strongly prefer false fragmentation over false merge.

### 8.4 EMA Gallery Update (alpha=0.20)
Each new crop contributes 20% to the gallery embedding. ~5 frames needed to meaningfully shift representation. Resists corruption from a single partially-occluded or motion-blurred crop, while adapting to genuine appearance changes (muddy coat, harness).

### 8.5 Behaviour Majority-Vote (15 frames)
The behaviour model is noisy at transitional states (cow moving from foraging to standing). A 15-frame majority-vote (~0.5 seconds) captures the dominant behaviour during a genuine state, not transitional artefacts.

### 8.6 Behaviour Stride = 10
Re-inferring behaviour every 10 frames (every ~0.33s) rather than every frame reduces compute by 10× with negligible information loss — behaviour states last seconds, not frames.

### 8.7 Box Smoothing with Velocity (alpha=0.82)
Raw YOLO boxes jitter between frames due to detection variance. EMA smoothing with a velocity term (`predicted = prev + vel`) stabilises annotations. The **teleport guard** (180px centre-to-centre displacement) detects genuine large position jumps and bypasses smoothing, instead extrapolating from the velocity.

### 8.8 Streamlit State Machine
Any button/selectbox/toggle causes a full script rerun. Without the state machine, selecting a cow in the detail view would restart video processing from frame 0. The `idle → processing → done` pattern gates all interactive widgets: during `processing`, no widgets exist, preventing reruns. Results cache in `st.session_state` and the `done` phase reads from cache.

### 8.9 macOS `afplay` for Audio Alerts
Browser-side audio via Web Audio API requires `AudioContext.resume()` from a user gesture. Streamlit's component model doesn't preserve JS state across reruns — persistent audio is impossible through the browser. `afplay /System/Library/Sounds/Sosumi.aiff` (macOS system command) plays audio directly through the OS audio stack from a Python subprocess. It is independent of the browser, survives Streamlit reruns, and can be stopped via `threading.Event`.

### 8.10 Binary Distress Model (not multiclass)
At current dataset scale, a 4-class multiclass distress model (lameness, posture, tail, normal) has too few samples per class. Binary classification pools all distress subcategories, multiplying effective sample count 3× and producing far more stable decision boundaries. Internal subcategory folders are preserved for future expansion when more data is available.

---

## 9. Metrics Achieved

### 9.1 Behaviour Model — Phase 1 (Frozen Backbone)

| Class | Recall | F1-Score |
|---|---|---|
| drinking_water | 92.47% | 91.32% |
| foraging | 90.29% | 91.37% |
| lying_down | 91.45% | 88.82% |
| rumination | 86.31% | 88.51% |
| stand | 98.84% | 96.05% |
| **Macro average F1** | — | **91.21%** |

### 9.2 Behaviour Model — Phase 2 (Full Fine-tune)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| drinking_water | 96.34% | 99.16% | **97.73%** | 239 |
| foraging | 97.03% | 96.18% | **96.60%** | 340 |
| lying_down | 91.14% | 94.74% | **92.90%** | 152 |
| rumination | 97.79% | 91.70% | **94.65%** | 241 |
| stand | 93.41% | 98.84% | **96.05%** | 86 |
| **Overall Accuracy** | — | — | **95.84%** | 1058 |
| **Macro avg F1** | 95.14% | 96.12% | **95.59%** | 1058 |

**Phase 2 improvement over Phase 1: +4.38 percentage points macro F1 (91.21% → 95.59%)**

### 9.3 Cow Pose Estimation — YOLOv8n-pose

| Metric | Value |
|---|---|
| Box mAP@50 | **97.51%** |
| Box mAP@50-95 | 71.22% |
| Pose mAP@50 | **90.59%** |
| Pose mAP@50-95 | 57.98% |

### 9.4 Re-ID Embedder (OpenCows2020 eval split)

| Metric | Value |
|---|---|
| Rank-1 accuracy | **98.89%** |
| Rank-5 accuracy | **99.78%** |

### 9.5 Pipeline Demo Evidence (from `outputs/phase4_demo.csv`)

470 logged detection rows across a single video clip:

| Observation | Value |
|---|---|
| Stable identity maintained across full clip | Cow #1 tracked for 570 frames without fragmentation |
| Second cow appeared at frame 356 | Correctly assigned stable_id=2 |
| Re-ID similarity on recovery events | 0.875 – 0.975 (cosine) |
| Behaviour classifier confidence (stable states) | 0.96 – 0.999 |
| Behaviour classifier confidence (transitions) | 0.58 – 0.75 |
| Dominant behaviours | `foraging` (majority), `stand` (transitions), `drinking_water` (Cow #2) |
| Embedder mode | `trained_checkpoint` — 100% of rows |

The `reid_similarity=1.0` entries represent frames where the cow was continuously visible (matched to active track, no re-identification needed). Values of 0.87–0.97 represent successful gallery recoveries across short occlusion gaps.

---

## 10. Limitations

### 10.1 Monocular Single-Camera Constraint
Single fixed ceiling-mounted camera provides no depth information. Two cows at similar screen coordinates may be far apart in 3D space, causing occlusion that is fundamentally irresolvable from this viewpoint.

### 10.2 Small Distress Dataset
Manually curated from YouTube + GPT-generated augmentation images. Synthetic augmentation may not fully capture real farm lighting/occlusion conditions. System is positioned as a **behavioural monitoring prototype**, not a clinically validated diagnostic tool.

### 10.3 Proxy Re-ID Evaluation Metrics
Due to absence of frame-by-frame identity ground truth on test footage (manual labelling of every occlusion event would require weeks of work), Re-ID quality is evaluated using:
- `unique_ids`, `track_fragments`, `mean_track_len`, `long_track_ratio`
- `recovered_events` count
- `raw_to_stable_merge_ratio`

These are meaningful indicators but not equivalent to formal IDF1 or HOTA scores against ground-truth identity annotations.

### 10.4 Real-Time Performance
Full pipeline (YOLOv8m 1280px + batch inference + Re-ID gallery) processes at 3–8 FPS on MacBook CPU. Real-time 30 FPS requires GPU acceleration. The `frame_step` parameter (1–4) provides a practical speed-quality tradeoff.

### 10.5 Domain Gap — OpenCows2020 vs. Dense Barn Footage
OpenCows2020 images feature individual cow portraits in semi-controlled conditions. Dense barn footage involves heavy partial occlusion, ceiling-angle perspective, and herds of visually similar individuals. This domain gap causes lower effective Re-ID similarity scores in practice.

### 10.6 Behaviour Model Breed Specificity
CBVD-5 training data is skewed toward Holstein/Friesian breeds and Western European indoor barn footage. Performance on Zebu, Angus, Jersey breeds or outdoor tropical environments has not been validated.

### 10.7 Alert Threshold Calibration
Distress thresholds (WARN: 0.65, CRITICAL: 0.85) are heuristically set based on EMA dynamics and typical model output distributions. They have not been calibrated against veterinary ground truth (Cow Mobility Score, clinical diagnosis).

---

## 11. Future Work & Applications

### 11.1 Immediate Research Strengthening

**Formal Re-ID Evaluation:**
- Manually annotate 5–10 occlusion events per test clip (pre-occlusion identity + post-reappearance ground truth)
- Compute Recovery Success Rate (RSR): `recovered_correctly / total_occlusion_events`
- Compute IDF1 and HOTA on annotated clips using TrackEval

**Distress Dataset Expansion:**
- Partner with veterinary clinics for labelled footage validated against confirmed clinical diagnoses
- Expand to non-Holstein breeds
- Collect footage across seasonal lighting conditions (summer/winter, dawn/dusk)

### 11.2 Technical Roadmap

**Pose-Based Distress Features (near-term):**
The 12-keypoint pose model is trained and validated. Integration would enable:
- Spine curvature angle (hunch detection)
- Limb asymmetry scoring (lameness: uneven weight bearing)
- Tail angle relative to spine (raised = estrus/pain signal)
- Gait stride analysis via temporal keypoint tracking

**Multi-Camera Fusion (medium-term):**
Two cameras at 60°–90° offset would:
- Resolve single-viewpoint occlusions
- Enable triangulation for 3D cow position
- Provide additional appearance angles for Re-ID

**Transformer-Based Re-ID (medium-term):**
Replace ResNet embedder with ViT fine-tuned on combined OpenCows2020 + in-farm data. ViT attention maps naturally focus on discriminative coat pattern regions (spots, patches) vs. local convolution features.

**Edge Deployment (medium-term):**
- INT8 quantisation (TensorFlow Lite): 4× speedup, < 1% accuracy drop
- ONNX export for cross-platform GPU inference
- NVIDIA Jetson Orin or Raspberry Pi 5 NPU target: 15+ FPS real-time

**Temporal Sequence Modelling (long-term):**
Replace 15-frame majority-vote with LSTM or TCN trained on behaviour sequences. Captures longer-range patterns: "cow standing 45 minutes without ruminating" — impossible with the current frame-by-frame classifier.

**Self-Supervised Re-ID Pre-training:**
Use unlabelled barn footage for SimCLR/MoCo pre-training of the Re-ID embedder (positive pairs = crops from same ByteTrack track across time). Then fine-tune on OpenCows2020. Dramatically improves domain specificity.

**Federated Learning Across Farms:**
Train distress model federally — each farm contributes gradients (not raw video) from veterinarian-confirmed distress cases. Solves both data privacy and label scarcity simultaneously.

### 11.3 Clinical & Commercial Applications

**Automated Lameness Scoring:**
The Cow Mobility Scoring (CMS) system is a 1–5 point manual assessment performed by walking behind each cow. Our pose model + gait temporal analysis could perform continuous screening on every cow, every day, eliminating the current periodic-only assessment.

**Estrus Detection:**
Estrus is associated with increased activity, mounting behaviour, raised tail — visible in barn footage. The camera-based approach eliminates the €300M+ wearable sensor market dependency per-animal hardware cost.

**Post-Partum Monitoring:**
Dystocia and post-partum complications (retained placenta, milk fever) create distinctive posture patterns in hours before/after calving. Continuous video monitoring during the pre-calving period reduces calf loss.

**Body Condition Scoring (BCS):**
BCS is the primary nutritional status indicator, currently performed manually every 2 weeks. The pose model's stomach and backbone keypoints + depth sensor could enable automated BCS estimation with daily frequency.

**Herd Behaviour Analytics:**
Aggregate analytics across the full herd:
- Social hierarchy mapping (which cows displace others from feeders)
- Lying time monitoring (inadequate lying reduces milk yield by up to 10%)
- Heat stress detection (cows stand more in hot weather)
- Feeding time distribution analysis

**Integration with Farm Management Systems:**
Alerts exported via MQTT or REST API to DairyComp305, Uniform-Agri, Herd Navigator — enabling automatic veterinary work order generation from AI-detected anomalies.

**Insurance & Audit Trail:**
Per-cow behaviour timelines constitute objective, timestamped evidence of animal welfare compliance — valuable for organic/welfare certification audits and insurance claims following herd health events.

---

## Appendix A — File Reference

| File | Purpose |
|---|---|
| `streamlit_app.py` | Main demo — state machine Streamlit dashboard |
| `scripts/pipeline_engine.py` | Core inference engine — all 7 processing steps |
| `scripts/reid_gallery.py` | Stable ID gallery — assignment, EMA update, TTL |
| `scripts/reid_model.py` | Re-ID embedder wrapper (checkpoint + fallback) |
| `scripts/behaviour_logger.py` | CSV logging, alert detection, timeline graphs |
| `scripts/bytetrack_bovineguard.yaml` | Custom ByteTrack config for dense herds |
| `outputs_efficientnet/phase2_best.keras` | Behaviour model (95.84% accuracy, 1058 test images) |
| `outputs_efficientnet/class_names.json` | Class index to name mapping (5 classes) |
| `models/distress_binary_best.keras` | Binary distress classifier |
| `models/reid_best.pth` | Re-ID embedder checkpoint (Rank-1 98.89%) |
| `yolov8m.pt` | COCO pretrained detection model (52MB) |
| `cow_pose_metrics.json` | Pose model training metrics |
| `data/CBVD-5.csv` | Raw CBVD-5 dataset annotations |
| `outputs/phase4_demo.csv` | Phase 4 full pipeline demo log (470 rows) |

## Appendix B — Environment

| Dependency | Version | Purpose |
|---|---|---|
| Python | 3.11 | Runtime |
| TensorFlow | 2.x | Behaviour + distress models (Keras) |
| PyTorch | 2.x | Re-ID embedder |
| Ultralytics | 8.x | YOLOv8 detection + ByteTrack |
| Streamlit | >= 1.35 | Dashboard |
| OpenCV | 4.x | Video I/O, image processing |
| Altair | 5.x | Interactive distress/behaviour charts |
| NumPy | 1.x | Array operations throughout |
| Pandas | 2.x | Alert log DataFrames |

---

*Report generated: June 2026. All metrics sourced from actual training runs and inference logs on real farm footage. Distress model uses GPT-augmented images — clearly disclosed.*
