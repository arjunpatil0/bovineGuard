"""
Phase 5 — Duplicate Frame Removal (Safety & Class-Aware)
========================================================
Removes near-duplicate frames using SSIM.
Uses different thresholds for normal vs distress classes to prevent
accidentally pruning sustained abnormal postures.

Duplicates are NOT deleted; they are moved to a backup directory.

Usage:
    python scripts/distress/06_remove_duplicates.py
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "distress_dataset"
INPUT_CSV    = DATASET_ROOT / "extraction_metadata.csv"
REPORT_CSV   = DATASET_ROOT / "duplicate_removal_report.csv"
CLEAN_CSV    = DATASET_ROOT / "clean_metadata.csv"
BACKUP_ROOT  = DATASET_ROOT / "duplicate_backups"


def calculate_ssim(img1, img2):
    """Calculates SSIM between two grayscale images."""
    return ssim(img1, img2, data_range=img2.max() - img2.min())


def process_video_frames(video_name: str, frames: list[dict], threshold: float) -> tuple[list[dict], int]:
    """
    Processes chronologically sorted frames for a single video.
    Returns (kept_frames, removed_count).
    """
    if not frames:
        return [], 0
        
    kept_frames = []
    removed_count = 0
    
    # Sort chronologically by frame number just to be safe
    frames.sort(key=lambda x: int(x["frame_number"]))
    
    # Load first frame as baseline
    baseline_record = frames[0]
    baseline_path = DATASET_ROOT / baseline_record["frame_path"]
    
    baseline_img = cv2.imread(str(baseline_path), cv2.IMREAD_GRAYSCALE)
    if baseline_img is None:
        print(f"\n[WARN] Could not read baseline frame: {baseline_path}")
        return frames, 0  # Fallback to keeping everything if read fails
        
    # Resize to small resolution for faster SSIM computation
    target_size = (128, 128)
    baseline_img = cv2.resize(baseline_img, target_size)
    kept_frames.append(baseline_record)
    
    for current_record in frames[1:]:
        rel_path = current_record["frame_path"]
        current_path = DATASET_ROOT / rel_path
        current_img = cv2.imread(str(current_path), cv2.IMREAD_GRAYSCALE)
        
        if current_img is None:
            continue
            
        current_img = cv2.resize(current_img, target_size)
        
        similarity = calculate_ssim(baseline_img, current_img)
        
        if similarity > threshold:
            # It's a duplicate. MOVE it to backup instead of deleting.
            backup_path = BACKUP_ROOT / rel_path
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.move(str(current_path), str(backup_path))
                removed_count += 1
            except Exception as e:
                print(f"\n[WARN] Failed to move {current_path} to backup: {e}")
        else:
            # Significant change, keep it and update baseline
            kept_frames.append(current_record)
            baseline_img = current_img
            
    return kept_frames, removed_count


def main():
    parser = argparse.ArgumentParser(description="Remove duplicate frames using SSIM with backups.")
    parser.add_argument("--threshold-normal", type=float, default=0.92, 
                        help="SSIM threshold for normal videos (default: 0.92)")
    parser.add_argument("--threshold-distress", type=float, default=0.95, 
                        help="SSIM threshold for distress videos (more lenient, default: 0.95)")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  Phase 5 — Duplicate Frame Removal (With Backups)")
    print(f"  Normal Threshold   : > {args.threshold_normal} = Duplicate")
    print(f"  Distress Threshold : > {args.threshold_distress} = Duplicate")
    print("=" * 65)
    
    if not INPUT_CSV.exists():
        print(f"[ERROR] Metadata not found: {INPUT_CSV}")
        print("Please run scripts/distress/05_extract_frames.py first.")
        sys.exit(1)
        
    # Group frames by source video
    videos_to_frames = defaultdict(list)
    with open(INPUT_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            videos_to_frames[row["source_video"]].append(row)
            
    total_original = sum(len(f) for f in videos_to_frames.values())
    print(f"\n[INFO] Loaded {total_original} total frames across {len(videos_to_frames)} videos.")
    print(f"[INFO] Duplicates will be safely moved to: {BACKUP_ROOT}\n")
    
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    
    reports = []
    all_kept_records = []
    
    # Process video by video
    video_names = sorted(videos_to_frames.keys())
    pbar = tqdm(video_names, desc="Filtering Videos")
    
    for video_name in pbar:
        frames = videos_to_frames[video_name]
        original_count = len(frames)
        
        # Determine class for threshold logic
        video_class = frames[0]["class"].lower()
        threshold = args.threshold_distress if video_class == "distress" else args.threshold_normal
        
        pbar.set_postfix({"vid": video_name[:12], "cls": video_class, "t": threshold})
        
        kept, removed = process_video_frames(video_name, frames, threshold)
        
        all_kept_records.extend(kept)
        
        pct_removed = (removed / original_count) * 100 if original_count > 0 else 0
        
        reports.append({
            "video_name": video_name,
            "class": video_class,
            "original_frame_count": original_count,
            "removed_count": removed,
            "final_count": len(kept),
            "removal_percentage": round(pct_removed, 2)
        })
        
    pbar.close()
    
    # Write removal report
    print(f"\n[INFO] Writing report to {REPORT_CSV}")
    with open(REPORT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "video_name", "class", "original_frame_count", "removed_count", 
            "final_count", "removal_percentage"
        ])
        writer.writeheader()
        writer.writerows(reports)
        
    # Write clean metadata
    print(f"[INFO] Writing clean metadata to {CLEAN_CSV}")
    if all_kept_records:
        with open(CLEAN_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_kept_records[0].keys())
            writer.writeheader()
            writer.writerows(all_kept_records)
            
    total_removed = total_original - len(all_kept_records)
    total_pct = (total_removed / total_original) * 100 if total_original > 0 else 0
    
    print(f"\n{'─' * 65}")
    print(f"[DONE] Duplicate removal complete.")
    print(f"       Original Frames: {total_original}")
    print(f"       Removed Frames : {total_removed} ({total_pct:.1f}%)")
    print(f"       Final Frames   : {len(all_kept_records)}")
    print(f"       Cleaned CSV    → {CLEAN_CSV}")
    print("\nNext step: run  python scripts/distress/07_generate_metadata.py\n")

if __name__ == "__main__":
    main()
