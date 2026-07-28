"""
Phase 9/10 — Temporal Distress Scoring (Inference Engine)
=========================================================
Runs the full pipeline on an input video:
1. YOLOv8 + ByteTrack for cow detection and identity tracking.
2. EfficientNetB0 for binary distress classification (Normal vs Distress).
3. Temporal Moving Average to smooth predictions and prevent false positive spikes.

Usage:
    python scripts/distress/10_temporal_scoring.py --source /path/to/video.mp4 --save-video output.mp4
"""

import argparse
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

# Suppress TF logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics is required. pip install ultralytics")
    sys.exit(1)

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR   = PROJECT_ROOT / "models"
DISTRESS_MODEL_PATH = MODELS_DIR / "distress_binary_best.keras"

COCO_COW_CLASS_ID = 19
IMG_SIZE = (224, 224)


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


class TemporalScorer:
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.history = defaultdict(lambda: deque(maxlen=window_size))
        
    def update_and_get_score(self, cow_id: int, raw_score: float) -> float:
        """Adds new score to the rolling window and returns the moving average."""
        self.history[cow_id].append(raw_score)
        
        # Calculate moving average
        scores = self.history[cow_id]
        if not scores:
            return 0.0
        return sum(scores) / len(scores)


def main():
    parser = argparse.ArgumentParser(description="Full Pipeline: Tracking + Temporal Distress Classification")
    parser.add_argument("--source", required=True, help="Path to input video")
    parser.add_argument("--save-video", required=True, help="Path to save annotated output video")
    parser.add_argument("--yolo-weights", default="yolov8n.pt", help="YOLO model weights")
    parser.add_argument("--window-size", type=int, default=30, help="Frames for moving average (default: 30)")
    parser.add_argument("--alert-threshold", type=float, default=0.70, help="Smoothed score to trigger alert (default: 0.70)")
    parser.add_argument("--frame-step", type=int, default=1, help="Process every Nth frame (default: 1)")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  BovineGuard — Temporal Distress Inference Engine")
    print("=" * 65)
    
    if not os.path.exists(args.source):
        print(f"[ERROR] Source video not found: {args.source}")
        sys.exit(1)
        
    if not DISTRESS_MODEL_PATH.exists():
        print(f"[ERROR] Distress model not found: {DISTRESS_MODEL_PATH}")
        print("Please ensure you downloaded the Kaggle model to models/distress_binary_best.keras")
        sys.exit(1)

    print("\n[INFO] Loading Models...")
    yolo_detector = YOLO(args.yolo_weights)
    distress_classifier = tf.keras.models.load_model(DISTRESS_MODEL_PATH)
    scorer = TemporalScorer(window_size=args.window_size)
    
    # Keras expects batches, we'll process cows in a batch per frame
    # Preprocessing function for EfficientNet
    preprocess_input = tf.keras.applications.efficientnet.preprocess_input

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    out_fps = max(1.0, fps / args.frame_step)
    
    os.makedirs(os.path.dirname(args.save_video) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.save_video, fourcc, out_fps, (width, height))
    
    print(f"\n[INFO] Processing Video: {os.path.basename(args.source)}")
    print(f"       Resolution: {width}x{height} | FPS: {fps}")
    print(f"       Window Size: {args.window_size} frames")
    print(f"       Alert Threshold: {args.alert_threshold}")
    
    frame_idx = 0
    processed = 0
    t0 = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        if (frame_idx % args.frame_step) != 0:
            continue
            
        processed += 1
        vis_frame = frame.copy()
        
        # 1. Detection and Tracking
        results = yolo_detector.track(
            source=frame, 
            conf=0.4, 
            classes=[COCO_COW_CLASS_ID], 
            tracker="bytetrack.yaml", 
            persist=True, 
            verbose=False
        )
        
        if results and len(results) > 0 and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int)
            
            cow_crops = []
            cow_ids = []
            cow_bboxes = []
            
            # Extract valid padded crops
            for box, tid in zip(xyxy, ids):
                orig_x1, orig_y1, orig_x2, orig_y2 = box.tolist()
                x1, y1, x2, y2 = get_padded_bbox(orig_x1, orig_y1, orig_x2, orig_y2, width, height, padding=0.1)
                
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                crop = frame[y1:y2, x1:x2]
                crop_resized = cv2.resize(crop, IMG_SIZE)
                crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)
                
                cow_crops.append(crop_rgb)
                cow_ids.append(int(tid))
                cow_bboxes.append((orig_x1, orig_y1, orig_x2, orig_y2))
                
            # 2. Classification Batch Prediction
            if cow_crops:
                batch_tensor = np.array(cow_crops, dtype=np.float32)
                batch_tensor = preprocess_input(batch_tensor)
                
                # Predict probabilities (Shape: [N, 1])
                # Class 0: Distress, Class 1: Normal (Based on your Kaggle output)
                # Wait, Kaggle output showed Distress (0) and Normal (1) alphabetically.
                # Since Dense(1, sigmoid) outputs probability of class 1.
                # So prob is the probability of Normal!
                # Therefore, Distress Probability = 1.0 - preds
                preds = distress_classifier.predict(batch_tensor, verbose=0)
                
                for i, tid in enumerate(cow_ids):
                    # Convert to Distress Probability
                    normal_prob = float(preds[i][0])
                    raw_distress_prob = 1.0 - normal_prob
                    
                    # 3. Temporal Smoothing
                    smoothed_score = scorer.update_and_get_score(tid, raw_distress_prob)
                    
                    # 4. Visualization
                    bx1, by1, bx2, by2 = cow_bboxes[i]
                    
                    is_distressed = smoothed_score > args.alert_threshold
                    color = (0, 0, 255) if is_distressed else (0, 255, 0)  # Red for distress, Green for normal
                    status = "DISTRESS" if is_distressed else "NORMAL"
                    
                    # Draw BBox
                    cv2.rectangle(vis_frame, (bx1, by1), (bx2, by2), color, 2)
                    
                    # Draw Label Background
                    label = f"ID {tid} | {status} ({smoothed_score:.2f})"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(vis_frame, (bx1, max(0, by1 - 30)), (bx1 + tw, by1), color, -1)
                    
                    # Draw Label Text
                    cv2.putText(vis_frame, label, (bx1, max(15, by1 - 10)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                                
        # HUD
        cv2.putText(vis_frame, f"BovineGuard Distress Inference", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(vis_frame, f"Frame: {frame_idx}/{total_frames} | Cows: {len(results[0].boxes) if results and results[0].boxes else 0}", 
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
                    
        writer.write(vis_frame)
        
        # Log progress every 50 frames
        if processed % 50 == 0:
            print(f"  Processed {processed}/{total_frames} frames...")
            
    elapsed = max(1e-6, time.time() - t0)
    print(f"\n[DONE] Processing complete in {elapsed:.2f}s ({processed/elapsed:.2f} FPS).")
    print(f"       Saved annotated video to: {args.save_video}")
    
    cap.release()
    writer.release()


if __name__ == "__main__":
    main()
