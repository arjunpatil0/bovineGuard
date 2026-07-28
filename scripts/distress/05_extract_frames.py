"""
Phase 4 — Frame Extraction
==========================
Extracts frames from the split dataset videos at 5 FPS.
Frames are saved in the same folder as their parent video to preserve
the train/val/test and class/subtype hierarchy.

Naming convention:
    NORMAL_001_f00023.jpg
    DISTRESS_LAME_003_f00122.jpg

Output:
    data/distress_dataset/extraction_metadata.csv

Usage:
    python scripts/distress/05_extract_frames.py --fps 5
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "distress_dataset"
METADATA_CSV = DATASET_ROOT / "extraction_metadata.csv"

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def parse_video_metadata(video_path: Path) -> dict:
    """Extracts (split, class, subtype) based on the file path relative to dataset_root."""
    rel = video_path.relative_to(DATASET_ROOT)
    parts = rel.parts
    
    split = parts[0] if len(parts) > 0 else "unknown"
    
    if len(parts) >= 3 and parts[1] == "distress":
        cls = "distress"
        subtype = parts[2]
    elif len(parts) >= 2 and parts[1] == "normal":
        cls = "normal"
        subtype = "none"
    else:
        cls = "unknown"
        subtype = "unknown"
        
    return {"split": split, "class": cls, "subtype": subtype}


def extract_frames(video_path: Path, target_fps: int) -> list[dict]:
    """Extracts frames from a video at target_fps and returns metadata."""
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"\n[ERROR] Cannot open video: {video_path}")
        return []
        
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if native_fps <= 0:
        native_fps = 30.0  # Fallback assumption if reading fails
        
    # Calculate how many original frames to skip to achieve target_fps
    frame_interval = max(1, int(round(native_fps / target_fps)))
    
    meta = parse_video_metadata(video_path)
    extracted_records = []
    
    current_frame = 0
    saved_count = 0
    video_stem = video_path.stem
    
    # Progress bar for the current video
    pbar = tqdm(total=total_frames, desc=f"  {video_path.name:<25}", leave=False)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if current_frame % frame_interval == 0:
            timestamp_sec = current_frame / native_fps
            
            # Format: {VIDEO_NAME}_f{FRAME_NUMBER:05d}.jpg
            frame_filename = f"{video_stem}_f{current_frame:05d}.jpg"
            frame_path = video_path.parent / frame_filename
            
            # Save frame
            cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            # Record metadata
            extracted_records.append({
                "frame_path": str(frame_path.relative_to(DATASET_ROOT)),
                "source_video": video_path.name,
                "frame_number": current_frame,
                "timestamp_sec": round(timestamp_sec, 3),
                "split": meta["split"],
                "class": meta["class"],
                "subtype": meta["subtype"]
            })
            saved_count += 1
            
        current_frame += 1
        pbar.update(1)
        
    pbar.close()
    cap.release()
    return extracted_records


def main():
    parser = argparse.ArgumentParser(description="Extract frames from dataset videos.")
    parser.add_argument("--fps", type=int, default=5, help="Target extraction FPS (default: 5)")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print(f"  Phase 4 — Frame Extraction (Target: {args.fps} FPS)")
    print("=" * 65)
    
    if not DATASET_ROOT.exists():
        print(f"[ERROR] Dataset root not found: {DATASET_ROOT}")
        sys.exit(1)
        
    videos = []
    for split in ["train", "val", "test"]:
        split_dir = DATASET_ROOT / split
        if split_dir.exists():
            videos.extend([f for f in split_dir.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTS])
            
    if not videos:
        print("[WARN] No videos found in dataset directory.")
        sys.exit(0)
        
    print(f"\nFound {len(videos)} videos. Starting extraction...")
    
    all_records = []
    for i, video_path in enumerate(videos, start=1):
        print(f"[{i}/{len(videos)}] Processing: {video_path.relative_to(DATASET_ROOT)}")
        records = extract_frames(video_path, args.fps)
        all_records.extend(records)
        
    print(f"\n[INFO] Extracted {len(all_records)} frames total.")
    print(f"[INFO] Writing metadata to {METADATA_CSV}")
    
    with open(METADATA_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "frame_path", "source_video", "frame_number", 
            "timestamp_sec", "split", "class", "subtype"
        ])
        writer.writeheader()
        writer.writerows(all_records)
        
    print(f"\n{'─' * 65}")
    print("[DONE] Frame extraction complete.")
    print(f"       Metadata CSV → {METADATA_CSV}")
    print("\nNext step: run  python scripts/distress/06_remove_duplicates.py\n")

if __name__ == "__main__":
    main()
