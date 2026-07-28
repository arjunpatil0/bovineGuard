
"""
Phase 7 — Cow Detection and Crop Generation
===========================================
Uses YOLOv8 and ByteTrack to detect cows in the extracted frames, assigns stable IDs,
and extracts cow-centric crops with 10% padding.

Output:
    data/distress_dataset_crops/ (cropped images)
    data/distress_dataset_crops/crop_metadata.csv

Usage:
    python scripts/distress/08_generate_cow_crops.py
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics is required. pip install ultralytics")
    sys.exit(1)

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "distress_dataset"
MASTER_CSV   = DATASET_ROOT / "master_metadata.csv"
CROPS_ROOT   = PROJECT_ROOT / "data" / "distress_dataset_crops"
CROP_CSV     = CROPS_ROOT / "crop_metadata.csv"

COCO_COW_CLASS_ID = 19


def get_padded_bbox(x1, y1, x2, y2, img_width, img_height, padding=0.1):
    """Adds percentage padding to bounding box and clamps to image boundaries."""
    w = x2 - x1
    h = y2 - y1
    
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    
    new_x1 = max(0, x1 - pad_x)
    new_y1 = max(0, y1 - pad_y)
    new_x2 = min(img_width, x2 + pad_x)
    new_y2 = min(img_height, y2 + pad_y)
    
    return new_x1, new_y1, new_x2, new_y2


def main():
    parser = argparse.ArgumentParser(description="Generate cow crops from frames.")
    parser.add_argument("--conf-threshold", type=float, default=0.5, help="YOLO confidence threshold")
    parser.add_argument("--padding", type=float, default=0.1, help="Crop padding percentage (default: 0.1)")
    parser.add_argument("--weights", default="yolov8n.pt", help="YOLO model weights")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  Phase 7 — Cow Detection and Crop Generation")
    print(f"  Confidence : >= {args.conf_threshold}")
    print(f"  Padding    : {int(args.padding * 100)}%")
    print("=" * 65)
    
    if not MASTER_CSV.exists():
        print(f"[ERROR] Master metadata not found: {MASTER_CSV}")
        sys.exit(1)
        
    CROPS_ROOT.mkdir(parents=True, exist_ok=True)
    
    # Group frames by source video for sequential tracking
    video_frames = defaultdict(list)
    with open(MASTER_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_frames[row["source_video"]].append(row)
            
    print(f"\n[INFO] Loaded frames for {len(video_frames)} videos.")
    
    crop_records = []
    
    # Process video by video
    video_names = sorted(video_frames.keys())
    pbar_videos = tqdm(video_names, desc="Processing Videos")
    
    for video_name in pbar_videos:
        frames = video_frames[video_name]
        # Sort chronologically for ByteTrack
        frames.sort(key=lambda x: int(x["frame_number"]))
        
        # Instantiate a fresh YOLO model per video to reset tracker state completely
        yolo = YOLO(args.weights)
        
        pbar_videos.set_postfix({"video": video_name[:15], "frames": len(frames)})
        
        for frame_record in frames:
            img_path = DATASET_ROOT / frame_record["frame_path"]
            img = cv2.imread(str(img_path))
            
            if img is None:
                continue
                
            img_h, img_w = img.shape[:2]
            
            # Run tracking
            results = yolo.track(
                source=img, 
                conf=args.conf_threshold, 
                classes=[COCO_COW_CLASS_ID], 
                tracker="bytetrack.yaml", 
                persist=True, 
                verbose=False
            )
            
            if not results or len(results) == 0:
                continue
                
            result = results[0]
            boxes = result.boxes
            
            if boxes is None or boxes.id is None:
                continue
                
            # Extract tracking results
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int)
            
            for box, conf, tid in zip(xyxy, confs, ids):
                orig_x1, orig_y1, orig_x2, orig_y2 = box.tolist()
                
                # Apply padding
                x1, y1, x2, y2 = get_padded_bbox(orig_x1, orig_y1, orig_x2, orig_y2, img_w, img_h, args.padding)
                
                # Valid crop check
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                crop_img = img[y1:y2, x1:x2]
                
                # Build destination path
                # Pattern: {VIDEO}_ID{id}_{FRAME}.jpg
                stem = Path(frame_record["filename"]).stem
                crop_filename = f"{stem}_ID{tid:02d}.jpg"
                
                split = frame_record["split"]
                cls = frame_record["class"]
                subtype = frame_record["subtype"]
                
                if cls == "normal":
                    rel_dir = Path(split) / "normal"
                else:
                    rel_dir = Path(split) / "distress" / subtype
                    
                crop_dir = CROPS_ROOT / rel_dir
                crop_dir.mkdir(parents=True, exist_ok=True)
                crop_path = crop_dir / crop_filename
                
                # Save crop
                cv2.imwrite(str(crop_path), crop_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                
                # Record metadata
                crop_records.append({
                    "crop_path": str(crop_path.relative_to(CROPS_ROOT)),
                    "source_frame": frame_record["frame_path"],
                    "source_video": video_name,
                    "cow_id": int(tid),
                    "bbox_x1": orig_x1,
                    "bbox_y1": orig_y1,
                    "bbox_x2": orig_x2,
                    "bbox_y2": orig_y2,
                    "confidence": round(float(conf), 3),
                    "split": split,
                    "class": cls,
                    "binary_class": frame_record["binary_class"],
                    "subtype": subtype
                })
                
    pbar_videos.close()
    
    # Write Crop CSV
    print(f"\n[INFO] Extracted {len(crop_records)} cow crops.")
    print(f"[INFO] Writing Crop Metadata to {CROP_CSV}")
    
    if crop_records:
        with open(CROP_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=crop_records[0].keys())
            writer.writeheader()
            writer.writerows(crop_records)
            
    print(f"\n{'─' * 65}")
    print("[DONE] Crop generation complete.")
    print(f"       Total Crops : {len(crop_records)}")
    print(f"       Dest Folder : {CROPS_ROOT}")
    print(f"       Crop CSV    : {CROP_CSV}")
    print("\nNext step: run  python scripts/distress/09_train_distress_classifier.py\n")

if __name__ == "__main__":
    main()
