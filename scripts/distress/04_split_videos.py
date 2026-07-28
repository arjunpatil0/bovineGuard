"""
Phase 3 — Video-Level Train/Val/Test Split
==========================================
Splits the standardized videos into train (70%), val (15%), and test (15%)
sets. CRITICALLY, this is done at the VIDEO level (before frame extraction)
to prevent data leakage.

It preserves the class and subtype folder structures and creates a
`split_metadata.csv` file for complete dataset traceability.

Usage:
    python scripts/distress/04_split_videos.py
"""

import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT     = PROJECT_ROOT / "data" / "raw_videos_renamed"
DST_ROOT     = PROJECT_ROOT / "data" / "distress_dataset"
METADATA_CSV = DST_ROOT / "split_metadata.csv"

# Accepted video extensions
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Target splits
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}

def collect_videos_by_category(src_dir: Path) -> dict:
    """Finds all videos and groups them by (class, subtype)."""
    categories = {}
    
    if not src_dir.exists():
        return categories
        
    for file_path in src_dir.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in VIDEO_EXTS:
            # Determine class and subtype based on folder structure
            # e.g., distress_dataset/normal -> class: normal, subtype: none
            # e.g., distress_dataset/distress/lameness -> class: distress, subtype: lameness
            
            parts = file_path.relative_to(src_dir).parts
            if len(parts) >= 2 and parts[0] == "distress":
                cls = "distress"
                subtype = parts[1]
            elif len(parts) >= 1 and parts[0] == "normal":
                cls = "normal"
                subtype = "none"
            else:
                continue
                
            key = (cls, subtype)
            if key not in categories:
                categories[key] = []
            categories[key].append(file_path)
            
    return categories

def split_list(items: list, ratios: dict) -> dict:
    """Splits a list into dictionary buckets based on the specified ratios."""
    random.shuffle(items)
    
    total = len(items)
    train_end = int(total * ratios["train"])
    val_end = train_end + int(total * ratios["val"])
    
    return {
        "train": items[:train_end],
        "val": items[train_end:val_end],
        "test": items[val_end:]
    }

def main():
    parser = argparse.ArgumentParser(description="Split videos into train/val/test sets.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()
    
    print("\n" + "=" * 65)
    print("  Phase 3 — Video-Level Train/Val/Test Split")
    print("=" * 65)
    
    random.seed(args.seed)
    print(f"[INFO] Using random seed: {args.seed}")
    
    if not SRC_ROOT.exists():
        print(f"[ERROR] Renamed videos folder not found: {SRC_ROOT}")
        print("Please run scripts/distress/03_rename_videos.py first.")
        sys.exit(1)
        
    categories = collect_videos_by_category(SRC_ROOT)
    
    if not categories:
        print("[WARN] No valid videos found in renamed folder.")
        sys.exit(0)
        
    # Calculate total files
    total_files = sum(len(v) for v in categories.values())
    print(f"\nFound {total_files} videos across {len(categories)} categories.")
    
    metadata_rows = []
    
    # Process each category
    for (cls, subtype), videos in categories.items():
        print(f"\nSplitting [{cls} / {subtype}] ({len(videos)} videos):")
        
        splits = split_list(videos, SPLITS)
        
        for split_name, split_videos in splits.items():
            print(f"  - {split_name.upper():<5}: {len(split_videos)} videos")
            
            for src_path in split_videos:
                # Construct destination path preserving class and subtype
                if cls == "normal":
                    rel_dir = Path("normal")
                else:
                    rel_dir = Path("distress") / subtype
                    
                dst_dir = DST_ROOT / split_name / rel_dir
                dst_dir.mkdir(parents=True, exist_ok=True)
                
                dst_path = dst_dir / src_path.name
                
                # Copy the file
                shutil.copy2(src_path, dst_path)
                
                # Record metadata
                metadata_rows.append({
                    "video_name": src_path.name,
                    "original_renamed_path": str(src_path),
                    "split_path": str(dst_path),
                    "split": split_name,
                    "class": cls,
                    "subtype": subtype
                })
                
    # Write metadata CSV
    print(f"\n[INFO] Writing metadata to {METADATA_CSV}")
    with open(METADATA_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "video_name", "original_renamed_path", "split_path", 
            "split", "class", "subtype"
        ])
        writer.writeheader()
        writer.writerows(metadata_rows)
        
    print(f"\n{'─' * 65}")
    print("[DONE] Video splitting complete.")
    print(f"       Total videos processed: {len(metadata_rows)}")
    print(f"       Destination → {DST_ROOT}")
    print("\nNext step: run  python scripts/distress/05_extract_frames.py\n")

if __name__ == "__main__":
    main()
