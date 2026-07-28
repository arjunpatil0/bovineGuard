#!/usr/bin/env bash
# =============================================================================
# BovineGuard — Phase 0 Freeze Script
# Archives the current working system before any experimental changes.
# Run from: ~/bovineguard/
# =============================================================================

set -e

FREEZE_DIR="$(cd "$(dirname "$0")/.." && pwd)/freeze"
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")

echo "============================================================"
echo "  BovineGuard Phase 0 — System Freeze"
echo "  Timestamp : $TIMESTAMP"
echo "  Freeze dir: $FREEZE_DIR"
echo "============================================================"

mkdir -p "$FREEZE_DIR"

# ── Helper: copy + verify ─────────────────────────────────────────────────────
copy_and_verify() {
    local SRC="$1"
    local DEST="$2"
    local LABEL="$3"

    if [ ! -f "$SRC" ]; then
        echo "  [SKIP] $LABEL — source not found: $SRC"
        return
    fi

    cp "$SRC" "$DEST"
    local ORIG_SHA=$(shasum -a 256 "$SRC"  | awk '{print $1}')
    local COPY_SHA=$(shasum -a 256 "$DEST" | awk '{print $1}')

    if [ "$ORIG_SHA" = "$COPY_SHA" ]; then
        local SIZE=$(du -sh "$DEST" | awk '{print $1}')
        echo "  [OK]   $LABEL ($SIZE)"
    else
        echo "  [FAIL] $LABEL — checksum mismatch!"
        exit 1
    fi
}

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo ""
echo "── Step 1: Copying models ───────────────────────────────────"
copy_and_verify \
    "$ROOT/models/distress_binary_best.keras" \
    "$FREEZE_DIR/distress_binary_best.keras" \
    "Binary distress classifier (Keras)"

copy_and_verify \
    "$ROOT/models/reid_best.pth" \
    "$FREEZE_DIR/reid_best.pth" \
    "ReID embedder weights (PyTorch)"

copy_and_verify \
    "$ROOT/outputs_efficientnet/phase2_best.keras" \
    "$FREEZE_DIR/behaviour_phase2_best.keras" \
    "Behaviour classifier 5-class (Keras)"

copy_and_verify \
    "$ROOT/outputs_efficientnet/class_names.json" \
    "$FREEZE_DIR/class_names.json" \
    "Class names JSON"

echo ""
echo "── Step 2: Copying tracker config ──────────────────────────"
copy_and_verify \
    "$ROOT/scripts/bytetrack_bovineguard.yaml" \
    "$FREEZE_DIR/bytetrack_bovineguard.yaml" \
    "ByteTrack config YAML"

echo ""
echo "── Step 3: Copying baseline demo video ─────────────────────"
copy_and_verify \
    "$ROOT/outputs/clip_02_demo_compare.mp4" \
    "$FREEZE_DIR/demo_baseline_clip02_compare.mp4" \
    "Baseline demo video (clip_02 baseline vs ReID)"

echo ""
echo "── Step 4: Generating freeze manifest (JSON) ────────────────"

MANIFEST_FILE="$FREEZE_DIR/freeze_manifest.json"

FREEZE_DIR_PY="$FREEZE_DIR" python3 - <<'PYEOF'
import json, hashlib, os, sys
from datetime import datetime

freeze_dir = os.environ["FREEZE_DIR_PY"]

files = {
    "distress_binary_best.keras": {
        "description": "Binary distress EfficientNet classifier — trained on distress_dataset_crops",
        "classes": ["normal", "distress"],
        "input_size": 224
    },
    "reid_best.pth": {
        "description": "Re-ID EfficientNet-B0 backbone + 256-d projection head — trained on OpenCows2020",
        "embedding_dim": 256
    },
    "behaviour_phase2_best.keras": {
        "description": "5-class behaviour classifier (phase2 fine-tuned) — trained on CBVD-5 dataset",
        "classes": ["drinking_water", "foraging", "lying_down", "rumination", "stand"],
        "input_size": 224
    },
    "class_names.json": {
        "description": "Class name list for behaviour classifier"
    },
    "bytetrack_bovineguard.yaml": {
        "description": "ByteTrack tracker config — track_buffer=90 (~2.5s at 35fps)"
    },
    "demo_baseline_clip02_compare.mp4": {
        "description": "Baseline demo video: clip_02 side-by-side ByteTrack-only vs ByteTrack+ReID comparison"
    },
}

manifest = {
    "frozen_at": datetime.now().isoformat(),
    "description": "BovineGuard Phase 0 freeze — snapshot of working system before experimental changes",
    "pipeline_entry": "scripts/pipeline.py",
    "run_command": (
        "cd ~/bovineguard/scripts && python pipeline.py "
        "--source <video.mp4> "
        "--yolo-weights ../yolov8n.pt "
        "--reid-checkpoint ../models/reid_best.pth "
        "--behaviour-model ../outputs_efficientnet/phase2_best.keras "
        "--class-names ../outputs_efficientnet/class_names.json "
        "--save-video ../outputs/frozen_output.mp4 "
        "--save-csv ../outputs/frozen_output.csv"
    ),
    "files": {}
}

for fname, meta in files.items():
    fpath = os.path.join(freeze_dir, fname)
    if not os.path.isfile(fpath):
        print(f"  [WARN] {fname} not found in freeze_dir, skipping manifest entry")
        continue
    with open(fpath, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    size_bytes = os.path.getsize(fpath)
    entry = {
        "sha256": sha256,
        "size_bytes": size_bytes,
        "size_human": f"{size_bytes / 1024 / 1024:.1f} MB",
        **meta
    }
    manifest["files"][fname] = entry

manifest_path = os.path.join(freeze_dir, "freeze_manifest.json")
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"  [OK]   freeze_manifest.json written ({len(manifest['files'])} entries)")
PYEOF

echo ""
echo "── Step 5: Writing FREEZE_README.md ─────────────────────────"

cat > "$FREEZE_DIR/FREEZE_README.md" << 'MDEOF'
# BovineGuard — Frozen System Snapshot

This directory contains an immutable snapshot of the BovineGuard system
as it existed before Phase 3–6 experimental work began.

**If anything breaks during pose/risk fusion experiments — restore from here.**

---

## What Is Archived

| File | Role |
|---|---|
| `distress_binary_best.keras` | Binary distress EfficientNet (normal vs distress) |
| `reid_best.pth` | ReID EfficientNet-B0, 256-d embeddings |
| `behaviour_phase2_best.keras` | 5-class behaviour classifier (CBVD-5) |
| `class_names.json` | Class names for behaviour classifier |
| `bytetrack_bovineguard.yaml` | ByteTrack tracker config |
| `demo_baseline_clip02_compare.mp4` | Baseline demo: ByteTrack-only vs ByteTrack+ReID |
| `freeze_manifest.json` | SHA256 checksums + metadata for all files |

---

## How To Restore

If models or configs are accidentally modified, restore with:

```bash
cp ~/bovineguard/freeze/distress_binary_best.keras \
   ~/bovineguard/models/distress_binary_best.keras

cp ~/bovineguard/freeze/reid_best.pth \
   ~/bovineguard/models/reid_best.pth

cp ~/bovineguard/freeze/behaviour_phase2_best.keras \
   ~/bovineguard/outputs_efficientnet/phase2_best.keras

cp ~/bovineguard/freeze/bytetrack_bovineguard.yaml \
   ~/bovineguard/scripts/bytetrack_bovineguard.yaml
```

---

## How To Run The Baseline Pipeline

```bash
cd ~/bovineguard/scripts

python pipeline.py \
  --source <your_video.mp4> \
  --yolo-weights ../yolov8n.pt \
  --reid-checkpoint ../models/reid_best.pth \
  --behaviour-model ../outputs_efficientnet/phase2_best.keras \
  --class-names ../outputs_efficientnet/class_names.json \
  --save-video ../outputs/frozen_output.mp4 \
  --save-csv ../outputs/frozen_output.csv
```

---

## Current Performance Baseline (Phase 0)

| Metric | Value |
|---|---|
| Behaviour classifier val accuracy | See `outputs_efficientnet/metrics_phase2.json` |
| ReID recovery events (clip_02) | See `outputs/clip_02_eval.json` |
| Alert engine | NORMAL / WARNING / CRITICAL states |
| Tracker buffer | 90 frames (~2.5s at 35fps) |
| Similarity threshold | 0.50 primary / 0.38 recency |

---

## Architecture At Freeze Point

```
Video Feed
    |
    ↓
YOLO Detection (yolov8n)
    |
    ↓
ByteTrack (track_buffer=90)
    |
    ↓
ReID Identity Layer (EfficientNet-B0, 256-d)
    |
    ↓
Cow Memory Bank (GalleryEntry per stable ID)
    |
    ├── EfficientNet Behaviour Classifier (5-class)
    |       └── draw_timeline_panel (in-video)
    └── Alert Engine (NORMAL/WARNING/CRITICAL)
```

**Phases to come:**
- Phase 1: Persistent `cow_history.json` + `alerts.csv` + timeline graph generator
- Phase 2: YOLOv8-pose trained on cow keypoint dataset (Kaggle T4)
- Phase 3: Pose feature extraction (tail angle, back curvature, hoof mobility)
- Phase 4: Risk fusion (EfficientNet + Pose + Temporal)
- Phase 5: Final integrated dashboard
MDEOF

echo "  [OK]   FREEZE_README.md written"

echo ""
echo "============================================================"
echo "  Phase 0 COMPLETE"
echo ""
ls -lh "$FREEZE_DIR"
echo "============================================================"
echo ""
echo "  Verify checksums anytime with:"
echo "  python3 -c \""
echo "  import json, hashlib, os"
echo "  m = json.load(open('$FREEZE_DIR/freeze_manifest.json'))"
echo "  for f, d in m['files'].items():"
echo "    p = '$FREEZE_DIR/' + f"
echo "    if os.path.isfile(p):"
echo "      sha = hashlib.sha256(open(p,'rb').read()).hexdigest()"
echo "      status = 'OK' if sha == d['sha256'] else 'CORRUPTED'"
echo "      print(f'{status}: {f}')"
echo "  \""
echo ""
