"""
Dataset Preparation v2 — BovineGuard
Priority-based clip-level labeling from AVA annotation CSVs.
Copies ALL frames from each clip into the correct class folder.

Priority (lower = wins): drinking_water > foraging > rumination > lying_down > stand
Unannotated clips: skipped entirely.
"""

import csv
import os
import shutil
from collections import defaultdict, Counter

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE        = os.path.expanduser("~/bovineguard/data")
FRAMES_ROOT = os.path.join(BASE, "cbvd_dataset/rawframes_mini")
OUT_ROOT    = os.path.join(BASE, "dataset_v2")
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

# ── Build clip → class mapping ────────────────────────────────────────────────
clip_label_sets = defaultdict(set)
for fpath in ANN_FILES:
    with open(fpath) as f:
        for row in csv.reader(f):
            if len(row) >= 7:
                clip_label_sets[row[0].strip()].add(row[6].strip())

clip_assignments = {}
for clip_id, labels in clip_label_sets.items():
    best = sorted(labels, key=lambda l: PRIORITY.get(l, 99))[0]
    clip_assignments[clip_id] = LABEL_MAP[best]

print(f"Clips to process: {len(clip_assignments)}")

# ── Copy frames ───────────────────────────────────────────────────────────────
copied        = Counter()
skipped_clips = []

for clip_id, cls in clip_assignments.items():
    clip_src = os.path.join(FRAMES_ROOT, clip_id)
    if not os.path.exists(clip_src):
        skipped_clips.append(clip_id)
        continue

    frames = [f for f in os.listdir(clip_src) if f.endswith(".jpg")]
    for frame in frames:
        src = os.path.join(clip_src, frame)
        # Prefix clip_id to avoid filename collisions across clips
        dst = os.path.join(OUT_ROOT, cls, f"{clip_id}_{frame}")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        copied[cls] += 1

    if sum(copied.values()) % 10000 == 0:
        print(f"  ... {sum(copied.values())} frames copied")

# ── Report ────────────────────────────────────────────────────────────────────
print("\n── Dataset v2 Complete ───────────────────────────────────")
total = sum(copied.values())
for cls in ["stand", "lying_down", "foraging", "drinking_water", "rumination"]:
    count = copied[cls]
    pct   = (count / total * 100) if total else 0
    bar   = "█" * int(pct / 2)
    print(f"  {cls:<16} {count:>7} frames  {pct:5.1f}%  {bar}")
print(f"\n  Total frames copied : {total}")
print(f"  Skipped clips (folder missing) : {len(skipped_clips)}")
if skipped_clips:
    print(f"  Missing clip IDs : {skipped_clips}")

# ── Class imbalance check ─────────────────────────────────────────────────────
min_cls   = min(copied, key=copied.get)
max_cls   = max(copied, key=copied.get)
ratio     = copied[max_cls] / copied[min_cls] if copied[min_cls] else float("inf")
print(f"\n  Imbalance ratio (max/min) : {ratio:.2f}x")
if ratio > 5:
    print("  ⚠️  Ratio > 5x — weighted loss required during training.")
else:
    print("  ✅ Ratio acceptable — weighted loss recommended but not critical.")
print("──────────────────────────────────────────────────────────\n")
