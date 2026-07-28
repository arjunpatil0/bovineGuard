"""
Dataset Preparation v3 — BovineGuard
Frame-level labeling from AVA annotation CSVs.

Each CSV row = one cow in one specific frame.
We group by (clip_id, frame_num), apply priority rule across
all labels seen in that frame, copy ONLY that annotated frame.

Priority (lower = wins): drinking_water > foraging > rumination > lying_down > stand
Multi-label frames: highest-priority label wins (no frames skipped).
Output: dataset_clean/{class_name}/{clip_id}_{frame_num}.jpg
"""

import csv
import os
import shutil
from collections import defaultdict, Counter

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE        = os.path.expanduser("~/bovineguard/data")
FRAMES_ROOT = os.path.join(BASE, "cbvd_dataset/rawframes_mini")
OUT_ROOT    = os.path.join(BASE, "dataset_clean")
ANN_FILES   = [
    os.path.join(BASE, "cbvd_dataset/miniannotations/ava_train_v2.1.csv"),
    os.path.join(BASE, "cbvd_dataset/miniannotations/ava_val_v2.1.csv"),
]

# ── Label config ──────────────────────────────────────────────────────────────
PRIORITY  = {"4": 0, "3": 1, "5": 2, "2": 3, "1": 4}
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
# Each key = (clip_id, frame_num), value = set of label strings seen
frame_labels = defaultdict(set)

for fpath in ANN_FILES:
    with open(fpath) as f:
        for row in csv.reader(f):
            if len(row) < 7:
                continue
            clip_id   = row[0].strip()
            frame_num = row[1].strip()          # e.g. "2"
            label     = row[6].strip()          # e.g. "1"
            if label in LABEL_MAP:
                frame_labels[(clip_id, frame_num)].add(label)

print(f"Unique annotated frames found: {len(frame_labels)}")

# ── Step 2: Assign one label per frame via priority ───────────────────────────
frame_assignments = {}
for (clip_id, frame_num), labels in frame_labels.items():
    best = sorted(labels, key=lambda l: PRIORITY.get(l, 99))[0]
    frame_assignments[(clip_id, frame_num)] = LABEL_MAP[best]

# ── Step 3: Copy only annotated frames ───────────────────────────────────────
copied  = Counter()
missing = []

for (clip_id, frame_num), cls in frame_assignments.items():
    # Build source path: img_00002.jpg from frame_num "2"
    img_file = f"img_{int(frame_num):05d}.jpg"
    src      = os.path.join(FRAMES_ROOT, clip_id, img_file)

    if not os.path.exists(src):
        missing.append((clip_id, frame_num))
        continue

    # Unique destination filename
    dst_name = f"{clip_id}_{img_file}"
    dst      = os.path.join(OUT_ROOT, cls, dst_name)

    if not os.path.exists(dst):
        shutil.copy2(src, dst)
    copied[cls] += 1

# ── Report ────────────────────────────────────────────────────────────────────
print("\n── Dataset v3 (frame-level clean) ────────────────────────")
total = sum(copied.values())
for cls in ["stand", "lying_down", "foraging", "drinking_water", "rumination"]:
    count = copied[cls]
    pct   = (count / total * 100) if total else 0
    bar   = "█" * int(pct / 2)
    print(f"  {cls:<16} {count:>6} frames  {pct:5.1f}%  {bar}")

print(f"\n  Total frames copied : {total}")
print(f"  Missing on disk     : {len(missing)}")

# ── Imbalance check ───────────────────────────────────────────────────────────
if copied:
    min_cls = min(copied, key=copied.get)
    max_cls = max(copied, key=copied.get)
    ratio   = copied[max_cls] / max(copied[min_cls], 1)
    print(f"\n  Imbalance ratio (max/min) : {ratio:.2f}x  [{max_cls} / {min_cls}]")
    if ratio > 5:
        print("  ⚠️  Weighted loss required during training.")
    else:
        print("  ✅ Ratio acceptable.")

# ── Per-class minimum check ───────────────────────────────────────────────────
print("\n  Per-class floor check (min 500 frames recommended):")
for cls in ["stand", "lying_down", "foraging", "drinking_water", "rumination"]:
    count  = copied[cls]
    status = "✅" if count >= 500 else "⚠️ "
    print(f"    {status}  {cls:<16} {count}")

print("──────────────────────────────────────────────────────────\n")
