"""
Phase 11 — Alert Generation System & Detailed Logging
=====================================================
The final tier of the pipeline.
1. Tracks cows & predicts distress.
2. Smooths scores temporally.
3. Identifies continuous periods of distress and generates ALERTS.
4. Outputs highly detailed logs for debugging ID switches.

Usage:
    python scripts/distress/11_alert_engine.py --source /path/to/video.mp4
"""

import argparse
import csv
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics is required.")
    sys.exit(1)

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR   = PROJECT_ROOT / "models"
DISTRESS_MODEL_PATH = MODELS_DIR / "distress_binary_best.keras"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs_distress"

COCO_COW_CLASS_ID = 19
IMG_SIZE = (224, 224)


def compute_iou(box1, box2):
    """Computes Intersection over Union (IoU) for two boxes [x1, y1, x2, y2]."""
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection = (x_right - x_left) * (y_bottom - y_top)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0


def get_padded_bbox(x1, y1, x2, y2, img_width, img_height, padding=0.1):
    w, h = x2 - x1, y2 - y1
    pad_x, pad_y = int(w * padding), int(h * padding)
    return (max(0, x1 - pad_x), max(0, y1 - pad_y), 
            min(img_width, x2 + pad_x), min(img_height, y2 + pad_y))


class AlertEngine:
    def __init__(self, fps, window_size=30, alert_threshold=0.70, alert_duration_sec=3.0):
        self.fps = fps
        self.window_size = window_size
        self.alert_threshold = alert_threshold
        
        # How many consecutive frames the smoothed score must be > threshold to trigger an alert
        self.alert_trigger_frames = int(alert_duration_sec * fps)
        
        # State
        self.history = defaultdict(lambda: deque(maxlen=window_size))
        self.distress_streaks = defaultdict(int)
        self.active_alerts = set()
        
        # Spatial Memory Patch (to fix ByteTrack ID drops temporarily)
        self.last_seen_boxes = {}  # cow_id -> (box, timestamp)
        self.id_mapping = {}       # new_id -> original_id
        
    def resolve_id(self, cow_id, box, current_frame):
        """A spatial fallback to bridge ByteTrack ID swaps until the Re-ID model is integrated."""
        # Follow existing mappings
        while cow_id in self.id_mapping:
            cow_id = self.id_mapping[cow_id]
            
        # If this is a brand new ID, check if it spatially overlaps a recently lost ID
        if cow_id not in self.last_seen_boxes:
            best_iou = 0.0
            best_lost_id = None
            
            for lost_id, (lost_box, lost_frame) in self.last_seen_boxes.items():
                # If we lost it within the last 15 frames (0.5 secs)
                if current_frame - lost_frame < 15:
                    iou = compute_iou(box, lost_box)
                    if iou > 0.60 and iou > best_iou:
                        best_iou = iou
                        best_lost_id = lost_id
                        
            if best_lost_id is not None:
                self.id_mapping[cow_id] = best_lost_id
                cow_id = best_lost_id

        # Update last seen location
        self.last_seen_boxes[cow_id] = (box, current_frame)
        return cow_id

    def update(self, raw_id, box, raw_score, frame_idx):
        # 1. Resolve ID flickering
        cow_id = self.resolve_id(raw_id, box, frame_idx)
        
        # 2. Moving Average
        self.history[cow_id].append(raw_score)
        smoothed_score = sum(self.history[cow_id]) / len(self.history[cow_id])
        
        # 3. Alert State Machine
        if smoothed_score >= self.alert_threshold:
            self.distress_streaks[cow_id] += 1
        else:
            self.distress_streaks[cow_id] = 0
            if cow_id in self.active_alerts:
                self.active_alerts.remove(cow_id)
                
        # Trigger Alert?
        triggered_now = False
        if self.distress_streaks[cow_id] == self.alert_trigger_frames:
            self.active_alerts.add(cow_id)
            triggered_now = True
            
        return cow_id, smoothed_score, (cow_id in self.active_alerts), triggered_now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Path to input video")
    parser.add_argument("--alert-duration", type=float, default=3.0, help="Seconds of distress needed to alert")
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    video_name = Path(args.source).stem
    
    save_video = OUTPUTS_DIR / f"alert_demo_{video_name}.mp4"
    log_csv = OUTPUTS_DIR / f"detailed_log_{video_name}.csv"
    alerts_csv = OUTPUTS_DIR / f"alerts_{video_name}.csv"

    print("\n[INFO] Loading Models...")
    yolo_detector = YOLO("yolov8n.pt")
    distress_classifier = tf.keras.models.load_model(DISTRESS_MODEL_PATH)
    preprocess_input = tf.keras.applications.efficientnet.preprocess_input

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    engine = AlertEngine(fps, window_size=int(fps), alert_threshold=0.70, alert_duration_sec=args.alert_duration)
    
    writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    
    f_log = open(log_csv, "w", newline="")
    csv_log = csv.writer(f_log)
    csv_log.writerow(["frame", "raw_id", "resolved_id", "raw_score", "smoothed_score", "is_alerting"])
    
    f_alert = open(alerts_csv, "w", newline="")
    csv_alert = csv.writer(f_alert)
    csv_alert.writerow(["frame", "timestamp_sec", "cow_id", "smoothed_score", "event"])
    
    print(f"\n[INFO] Processing Video: {video_name}")
    print(f"       FPS: {fps} | Alert trigger requires {args.alert_duration}s of continuous distress.")
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        vis_frame = frame.copy()
        
        results = yolo_detector.track(frame, conf=0.4, classes=[COCO_COW_CLASS_ID], tracker="bytetrack.yaml", persist=True, verbose=False)
        
        if results and len(results) > 0 and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            cow_crops, raw_ids, orig_boxes = [], [], []
            
            for box, tid in zip(boxes, ids):
                ox1, oy1, ox2, oy2 = box.tolist()
                x1, y1, x2, y2 = get_padded_bbox(ox1, oy1, ox2, oy2, width, height)
                if x2 <= x1 or y2 <= y1: continue
                
                crop_rgb = cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], IMG_SIZE), cv2.COLOR_BGR2RGB)
                cow_crops.append(crop_rgb)
                raw_ids.append(int(tid))
                orig_boxes.append((ox1, oy1, ox2, oy2))
                
            if cow_crops:
                batch = preprocess_input(np.array(cow_crops, dtype=np.float32))
                preds = distress_classifier.predict(batch, verbose=0)
                
                for i, raw_id in enumerate(raw_ids):
                    raw_prob = 1.0 - float(preds[i][0])
                    box = orig_boxes[i]
                    
                    # Update Alert Engine
                    resolved_id, smoothed, is_alert, triggered_now = engine.update(raw_id, box, raw_prob, frame_idx)
                    
                    # Logging
                    csv_log.writerow([frame_idx, raw_id, resolved_id, round(raw_prob, 3), round(smoothed, 3), is_alert])
                    
                    if triggered_now:
                        ts = frame_idx / fps
                        csv_alert.writerow([frame_idx, round(ts, 2), resolved_id, round(smoothed, 3), "HIGH_RISK_ALERT"])
                        print(f"  [ALERT] Frame {frame_idx} ({ts:.1f}s) -> Cow {resolved_id} in sustained distress!")
                    
                    # Visualization
                    bx1, by1, bx2, by2 = box
                    color = (0, 0, 255) if is_alert else ((0, 165, 255) if smoothed > 0.70 else (0, 255, 0))
                    status = "ALERT!" if is_alert else ("WARNING" if smoothed > 0.70 else "NORMAL")
                    
                    cv2.rectangle(vis_frame, (bx1, by1), (bx2, by2), color, 2)
                    label = f"ID {resolved_id} | {status} ({smoothed:.2f})"
                    cv2.putText(vis_frame, label, (bx1, max(15, by1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
                                
        writer.write(vis_frame)
        if frame_idx % 100 == 0: print(f"  Processed {frame_idx}/{total_frames}...")
            
    print(f"\n[DONE] Saved annotated video : {save_video}")
    print(f"       Saved detailed logs   : {log_csv}")
    print(f"       Saved alerts registry : {alerts_csv}")
    
    f_log.close()
    f_alert.close()
    cap.release()
    writer.release()

if __name__ == "__main__":
    main()
