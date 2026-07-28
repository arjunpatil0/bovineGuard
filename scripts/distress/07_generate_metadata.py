"""
Phase 6 — Generate Master Metadata
==================================
Compiles the cleaned frames into a final, comprehensive master metadata CSV.
Also generates a JSON summary of the dataset statistics.

Output:
    data/distress_dataset/master_metadata.csv
    data/distress_dataset/dataset_statistics.json

Usage:
    python scripts/distress/07_generate_metadata.py
"""

import csv
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import cv2
from tqdm import tqdm

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "distress_dataset"
INPUT_CSV    = DATASET_ROOT / "clean_metadata.csv"
OUTPUT_CSV   = DATASET_ROOT / "master_metadata.csv"
OUTPUT_JSON  = DATASET_ROOT / "dataset_statistics.json"


def main():
    print("\n" + "=" * 65)
    print("  Phase 6 — Generate Master Metadata")
    print("=" * 65)
    
    if not INPUT_CSV.exists():
        print(f"[ERROR] Clean metadata not found: {INPUT_CSV}")
        print("Please run scripts/distress/06_remove_duplicates.py first.")
        sys.exit(1)
        
    master_records = []
    
    # Statistics trackers
    stats = {
        "total_frames": 0,
        "splits": defaultdict(int),
        "class_distribution": defaultdict(int),
        "subtype_distribution": defaultdict(int),
    }
    
    # Read the cleaned frames
    with open(INPUT_CSV, "r") as f:
        reader = list(csv.DictReader(f))
        
    print(f"\n[INFO] Processing {len(reader)} frames...")
    
    for row in tqdm(reader, desc="Generating Metadata"):
        frame_rel_path = row["frame_path"]
        frame_abs_path = DATASET_ROOT / frame_rel_path
        
        # Verify file exists
        if not frame_abs_path.exists():
            print(f"\n[WARN] Frame missing on disk: {frame_abs_path}")
            continue
            
        # Get physical properties
        file_size_kb = round(frame_abs_path.stat().st_size / 1024, 1)
        
        # Fast way to get image dimensions without decoding entire JPEG
        # We'll just use cv2.imread for robustness, it's fast enough for 3700 images
        img = cv2.imread(str(frame_abs_path))
        if img is None:
            print(f"\n[WARN] Corrupted image file: {frame_abs_path}")
            continue
            
        height, width = img.shape[:2]
        
        # Construct master record
        cls = row["class"]
        subtype = row["subtype"]
        split = row["split"]
        
        master_records.append({
            "frame_path": frame_rel_path,
            "filename": frame_abs_path.name,
            "source_video": row["source_video"],
            "frame_number": row["frame_number"],
            "timestamp_sec": row["timestamp_sec"],
            "split": split,
            "class": cls,
            "binary_class": cls,  # Explicit mapping for binary classifier
            "subtype": subtype,
            "width": width,
            "height": height,
            "file_size_kb": file_size_kb
        })
        
        # Update statistics
        stats["total_frames"] += 1
        stats["splits"][split] += 1
        stats["class_distribution"][cls] += 1
        if cls == "distress":
            stats["subtype_distribution"][subtype] += 1
            
    # Write Master CSV
    print(f"\n[INFO] Writing Master CSV to {OUTPUT_CSV}")
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=master_records[0].keys())
        writer.writeheader()
        writer.writerows(master_records)
        
    # Write Statistics JSON
    # Convert defaultdicts to regular dicts for JSON serialization
    stats["splits"] = dict(stats["splits"])
    stats["class_distribution"] = dict(stats["class_distribution"])
    stats["subtype_distribution"] = dict(stats["subtype_distribution"])
    
    print(f"[INFO] Writing Statistics JSON to {OUTPUT_JSON}")
    with open(OUTPUT_JSON, "w") as f:
        json.dump(stats, f, indent=4)
        
    print(f"\n{'─' * 65}")
    print("[DONE] Metadata generation complete.")
    print(f"       Total valid frames: {stats['total_frames']}")
    print(json.dumps(stats, indent=2))
    print("\nNext step: run  python scripts/distress/08_generate_cow_crops.py\n")

if __name__ == "__main__":
    main()
