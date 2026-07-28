"""
Dataset Preparation v4.1 — BovineGuard
Extends v4 with ±4 window ONLY for underperforming classes:
  - stand (recall=0.54, only 285 frames)
  - lying_down (recall=0.00, only 575 frames)
  - drinking_water (recall=0.07, only 954 frames)

Foraging and rumination keep ±2 window — already healthy.

Output: dataset_v4_1/ (fresh folder, not modifying v4)
"""

import csv
import os
import shutil
from collections import defaultdict, Counter

BASE        = os.path.expanduser("~/bovineguard/data")
FRAMES_ROOT = os.path.join(BASE, "cbvd_dataset/rawframes_mini")
OUT_ROOT    = os.path.join(BASE, "dataset_v4_1")
ANN_FILES   = [
    os.path.join(BASE, "cbvd_dataset/miniannotations/ava_train_v2.1.csv"),
    os.path.join(BASE, "cbvd_dataset/miniannotations/ava_val_v2.1.csv"),
]

PRIORITY  = {"4": 0, "3": 1, "5": 2, "2": 3, "1": 4}
LABEL_MAP = {
    "1": "stand",
    "2": "lying_down",
    "3": "foraging",
    "4": "drinking_water",
    "5": "rumination",
}

# Per-class window: weak classes get ±4, healthy ones keep ±2
WINDOW_MAP = {
    "stand":          6,
    "lying_down":     4,
    "drinking_water": 4,
    "foraging":       2,
    "rumination":     2,
}

for cls in LABEL_MAP.values():
    os.makedirs(os.path.join(OUT_ROOT, cls), exist_ok=True)

# Parse annotations
frame_labels = defaultdict(set)
for fpath in ANN_FILES:
    with open(fpath) as f:
        for row in csv.reader(f):
            if len(row) >= 7:
                clip_id   = row[0].strip()
                frame_num = row[1].strip()
                label     = row[6].strip()
                if label in LABEL_MAP:
                    frame_labels[(clip_id, frame_num)].add(label)

print(f"Unique annotated frames: {len(frame_labels)}")

# Assign label per frame via priority
frame_assignments = {}
for (clip_id, frame_num), labels in frame_labels.items():
    best = sorted(labels, key=lambda l: PRIORITY.get(l, 99))[0]
    frame_assignments[(clip_id, frame_num)] = LABEL_MAP[best]

# Copy with per-class window
copied  = Counter()
missing = 0
written = set()

for (clip_id, frame_num), cls in frame_assignments.items():
    window = WINDOW_MAP[cls]
    center = int(frame_num)

    for offset in range(-window, window + 1):
        target = center + offset
        if target < 1:
            continue

        img_file = f"img_{target:05d}.jpg"
        src      = os.path.join(FRAMES_ROOT, clip_id, img_file)

        if not os.path.exists(src):
            missing += 1
            continue

        dst_name = f"{clip_id}_{img_file}"
        dst      = os.path.join(OUT_ROOT, cls, dst_name)

        if dst_name in written:
            continue

        if not os.path.exists(dst):
            shutil.copy2(src, dst)

        written.add(dst_name)
        copied[cls] += 1

# Report
print("\n── Dataset v4.1 ──────────────────────────────────────────")
total = sum(copied.values())
for cls in ["stand", "lying_down", "foraging", "drinking_water", "rumination"]:
    count = copied[cls]
    pct   = (count / total * 100) if total else 0
    bar   = "█" * int(pct / 2)
    print(f"  {cls:<16} {count:>6} frames  {pct:5.1f}%  {bar}")

print(f"\n  Total        : {total}")
print(f"  Missing      : {missing}")

min_cls = min(copied, key=copied.get)
max_cls = max(copied, key=copied.get)
ratio   = copied[max_cls] / max(copied[min_cls], 1)
print(f"  Imbalance    : {ratio:.2f}x  [{max_cls} / {min_cls}]")

print("\n  Per-class floor (500 minimum):")
for cls in ["stand", "lying_down", "foraging", "drinking_water", "rumination"]:
    count  = copied[cls]
    status = "✅" if count >= 500 else "⚠️ "
    print(f"    {status}  {cls:<16} {count}")
print("──────────────────────────────────────────────────────────\n")
