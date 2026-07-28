"""
Dataset Preparation Script — BovineGuard
Parses CBVD-5.csv and builds a clean class-folder structure for training.

Input : ~/bovineguard/data/cbvd_dataset/rawframes_mini/{clip_id}/img_{frame}.jpg
Output: ~/bovineguard/data/dataset/{class_name}/{image}.jpg

Multi-label policy: first label wins (e.g. "0,4" → class 0 = stand)
NOTE: rumination underrepresentation is a known risk — monitor per-class counts.
"""

import os
import re
import csv
import json
import shutil
from collections import defaultdict

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE         = os.path.expanduser("~/bovineguard/data")
CSV_PATH     = os.path.join(BASE, "CBVD-5.csv")
FRAMES_ROOT  = os.path.join(BASE, "cbvd_dataset/rawframes_mini")
OUT_ROOT     = os.path.join(BASE, "dataset")

# ── Label map (from miniannotations .txt) ─────────────────────────────────────
LABEL_MAP = {
    "0": "stand",
    "1": "lying_down",
    "2": "foraging",
    "3": "drinking_water",
    "4": "rumination",
}

# ── Create output class folders ───────────────────────────────────────────────
for cls in LABEL_MAP.values():
    os.makedirs(os.path.join(OUT_ROOT, cls), exist_ok=True)

# ── Parse CSV ─────────────────────────────────────────────────────────────────
copied   = defaultdict(int)   # per-class copy count
skipped  = 0                  # file not found on disk
malformed = 0                 # rows we couldn't parse

with open(CSV_PATH, "r", encoding="utf-8") as f:
    for raw_line in f:
        line = raw_line.strip()

        # Skip comment lines
        if line.startswith("#") or not line:
            continue

        # CSV rows are comma-separated but fields are quoted — use csv.reader
        try:
            row = next(csv.reader([line]))
        except Exception:
            malformed += 1
            continue

        if len(row) < 6:
            malformed += 1
            continue

        # ── Extract filename from file_list column (index 1) ──────────────
        # Format in CSV: ["618_00002.jpg"]  →  618_00002.jpg
        file_list_raw = row[1].strip()
        filenames = re.findall(r'[\w]+_\d+\.jpg', file_list_raw)
        if not filenames:
            malformed += 1
            continue
        filename = filenames[0]   # e.g. "618_00002.jpg"

        # ── Resolve path in rawframes_mini ────────────────────────────────
        # "618_00002.jpg" → clip_id=618, frame="img_00002.jpg"
        parts = filename.rsplit("_", 1)
        if len(parts) != 2:
            malformed += 1
            continue
        clip_id    = parts[0]                       # "618"
        frame_num  = parts[1]                       # "00002.jpg"
        img_file   = f"img_{frame_num}"             # "img_00002.jpg"
        src_path   = os.path.join(FRAMES_ROOT, clip_id, img_file)

        # ── Extract label from metadata column (index 5) ──────────────────
        # Format: {"1":"0,4"}  → take first token before comma
        metadata_raw = row[5].strip()
        label_match  = re.search(r'"1"\s*:\s*"([^"]+)"', metadata_raw)
        if not label_match:
            malformed += 1
            continue
        label_str    = label_match.group(1).split(",")[0].strip()  # "0,4" → "0"
        class_name   = LABEL_MAP.get(label_str)
        if class_name is None:
            malformed += 1
            continue

        # ── Copy image ────────────────────────────────────────────────────
        if not os.path.exists(src_path):
            skipped += 1
            continue

        # Unique dst filename: clip_frame so no collisions across clips
        dst_name = f"{clip_id}_{img_file}"
        dst_path = os.path.join(OUT_ROOT, class_name, dst_name)

        if not os.path.exists(dst_path):   # skip if already copied (re-run safe)
            shutil.copy2(src_path, dst_path)
        copied[class_name] += 1

# ── Report ────────────────────────────────────────────────────────────────────
print("\n── Dataset Preparation Complete ──────────────────────────")
total = sum(copied.values())
for cls in LABEL_MAP.values():
    count = copied[cls]
    pct   = (count / total * 100) if total else 0
    bar   = "█" * int(pct / 2)
    print(f"  {cls:<16} {count:>6} imgs  {pct:5.1f}%  {bar}")
print(f"\n  Total copied : {total}")
print(f"  Skipped (missing file) : {skipped}")
print(f"  Malformed rows         : {malformed}")

if copied["rumination"] / total < 0.10:
    print("\n  ⚠️  WARNING: rumination < 10% of dataset.")
    print("     Flag for oversampling before training.")
print("──────────────────────────────────────────────────────────\n")
