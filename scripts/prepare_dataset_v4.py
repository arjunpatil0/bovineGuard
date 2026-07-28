"""
Dataset Preparation v4 — BovineGuard
Frame-level labeling with ±2 temporal window expansion.

For each annotated frame, we also copy the 2 frames before
and 2 frames after from the same clip, with the same label.
This is valid because cow behaviour is temporally stable
across 5 consecutive frames (~0.2 seconds at 25fps).

Window size: ±2 (5 frames total per annotation)
Priority (lower = wins): drinking_water > foraging > rumination > lying_down > stand
"""

import csv
import os
import shutil
from collections import defaultdict, Counter

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE        = os.path.expanduser("~/bovineguard/data")
FRAMES_ROOT = os.path.join(BASE, "cbvd_dataset/rawframes_mini")
OUT_ROOT    = os.path.join(BASE, "dataset_v4")
ANN_FILES   = [
    os.path.join(BASE, "cbvd_dataset/miniannotations/ava_train_v2.1.csv"),
    os.path.join(BASE, "cbvd_dataset/miniannotations/ava_val_v2.1.csv"),
]

WINDOW   = 2   # ±2 frames around each annotation
PRIORITY = {"4": 0, "3": 1, "5": 2, "2": 3, "1": 4}
LABEL_MAP = {
    "1": "stand",
    "2": "lying_down",
    "3": "foraging",
    "4": "drinking_water",
    "5": "rumination",
}

# ── Create output folders ─────────────────────────────────────────────────────
for cls in LABEL_MAP.values():
    os.makedirs(os.path.join(OUT_ROOT, cls), exist_ok=True)

# ── Step 1: Parse CSVs → group labels by (clip_id, frame_num) ────────────────
frame_labels = defaultdict(set)

for fpath in ANN_FILES:
    with open(fpath) as f:
        for row in csv.reader(f):
            if len(row) < 7:
                continue
            clip_id   = row[0].strip()
            frame_num = row[1].strip()
            label     = row[6].strip()
            if label in LABEL_MAP:
                frame_labels[(clip_id, frame_num)].add(label)

print(f"Unique annotated frames : {len(frame_labels)}")

# ── Step 2: Assign one label per annotated frame via priority ─────────────────
frame_assignments = {}
for (clip_id, frame_num), labels in frame_labels.items():
    best = sorted(labels, key=lambda l: PRIORITY.get(l, 99))[0]
    frame_assignments[(clip_id, frame_num)] = LABEL_MAP[best]

# ── Step 3: Expand to ±WINDOW frames, copy all ───────────────────────────────
copied       = Counter()
missing      = 0
# Track dst filenames already written to avoid label conflicts
# (if frame 20 is annotated as stand AND nearby frame 20 is targeted
#  by a foraging annotation, first write wins — which is fine at ±2)
written = set()

for (clip_id, frame_num), cls in frame_assignments.items():
    center = int(frame_num)

    for offset in range(-WINDOW, WINDOW + 1):
        target_frame = center + offset
        if target_frame < 1:
            continue

        img_file = f"img_{target_frame:05d}.jpg"
        src      = os.path.join(FRAMES_ROOT, clip_id, img_file)

        if not os.path.exists(src):
            missing += 1
            continue

        dst_name = f"{clip_id}_{img_file}"
        dst      = os.path.join(OUT_ROOT, cls, dst_name)

        # Skip if already written (another annotation claimed this frame)
        if dst_name in written:
            continue

        if not os.path.exists(dst):
            shutil.copy2(src, dst)

        written.add(dst_name)
        copied[cls] += 1

# ── Report ────────────────────────────────────────────────────────────────────
print("\n── Dataset v4 (±2 window) ────────────────────────────────")
total = sum(copied.values())
for cls in ["stand", "lying_down", "foraging", "drinking_water", "rumination"]:
    count = copied[cls]
    pct   = (count / total * 100) if total else 0
    bar   = "█" * int(pct / 2)
    print(f"  {cls:<16} {count:>6} frames  {pct:5.1f}%  {bar}")

print(f"\n  Total frames : {total}")
print(f"  Missing on disk (neighbors) : {missing}")

# ── Imbalance check ───────────────────────────────────────────────────────────
min_cls = min(copied, key=copied.get)
max_cls = max(copied, key=copied.get)
ratio   = copied[max_cls] / max(copied[min_cls], 1)
print(f"\n  Imbalance ratio : {ratio:.2f}x  [{max_cls} / {min_cls}]")
if ratio > 5:
    print("  ⚠️  Weighted loss required.")
else:
    print("  ✅ Ratio acceptable.")

print("\n  Per-class floor check (min 500 recommended):")
for cls in ["stand", "lying_down", "foraging", "drinking_water", "rumination"]:
    count  = copied[cls]
    status = "✅" if count >= 500 else "⚠️ "
    print(f"    {status}  {cls:<16} {count}")

print("──────────────────────────────────────────────────────────\n")
