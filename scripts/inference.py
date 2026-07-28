"""
Real-Time Inference Loop — BovineGuard Step 7
Runs on video file or webcam feed.
Integrates: EfficientNetB0 classifier + AlertEngine + Event Logger

Usage:
  python scripts/inference.py --source 0          # webcam
  python scripts/inference.py --source video.mp4  # video file
  python scripts/inference.py --source 0 --arduino /dev/tty.usbserial-XXXX
"""

import os
import sys
import cv2
import csv
import json
import argparse
import numpy as np
import tensorflow as tf
from datetime import datetime
from collections import deque

# ── Allow importing alert_engine from scripts/ ────────────────────────────────
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from alert_engine import AlertEngine, ANOMALY_SCORE_THRESH

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.expanduser("~/bovineguard/outputs_efficientnet")
MODEL_PATH = os.path.join(OUTPUT_DIR, "phase2_best.keras")
LOG_DIR    = os.path.expanduser("~/bovineguard/logs")
os.makedirs(LOG_DIR, exist_ok=True)

IMG_SIZE    = (224, 224)
CLASS_NAMES = json.load(open(os.path.join(OUTPUT_DIR, "class_names.json")))

# ── Alert state → display config ──────────────────────────────────────────────
STATE_STYLE = {
    "NORMAL"  : {"color": (0, 200, 0),   "label": "NORMAL"},
    "WARNING" : {"color": (0, 165, 255),  "label": "WARNING"},
    "CRITICAL": {"color": (0, 0, 255),   "label": "!!! CRITICAL !!!"},
}

# ── Argument parser ───────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="BovineGuard Inference")
parser.add_argument("--source",  default="0",
                    help="Video file path or 0 for webcam")
parser.add_argument("--arduino", default=None,
                    help="Arduino serial port e.g. /dev/tty.usbserial-XXXX")
parser.add_argument("--skip",    type=int, default=2,
                    help="Process every Nth frame (default=2, reduces load)")
args = parser.parse_args()

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

# ── Arduino setup (optional) ──────────────────────────────────────────────────
arduino = None
if args.arduino:
    try:
        import serial
        arduino = serial.Serial(args.arduino, 9600, timeout=1)
        print(f"Arduino connected: {args.arduino}")
    except Exception as e:
        print(f"Arduino connection failed: {e}")
        print("Continuing without hardware trigger.")

def send_arduino(state: str):
    """Send single-byte command to Arduino."""
    if arduino is None:
        return
    cmd = {"NORMAL": b'N', "WARNING": b'W', "CRITICAL": b'C'}
    try:
        arduino.write(cmd.get(state, b'N'))
    except Exception:
        pass

# ── Event logger ──────────────────────────────────────────────────────────────
log_path = os.path.join(
    LOG_DIR, f"events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
log_file   = open(log_path, "w", newline="")
log_writer = csv.writer(log_file)
log_writer.writerow([
    "timestamp", "frame", "current_class", "confidence",
    "anomaly_score", "anomaly_counter", "dominant_class",
    "window_confidence", "alert_state"
])

last_logged_state = "NORMAL"

def log_event(snap: dict):
    """Only log when state changes or every 30 frames."""
    global last_logged_state
    if snap["alert_state"] != last_logged_state or snap["frame"] % 30 == 0:
        log_writer.writerow([
            datetime.now().isoformat(),
            snap["frame"],
            snap["current_class"],
            snap["current_conf"],
            snap["anomaly_score"],
            snap["anomaly_counter"],
            snap["dominant_class"],
            snap["window_confidence"],
            snap["alert_state"],
        ])
        log_file.flush()
        last_logged_state = snap["alert_state"]

# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess_frame(frame):
    """BGR frame → (1, 224, 224, 3) float32 in [0, 255] for EfficientNet."""
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_SIZE)
    return np.expand_dims(resized.astype(np.float32), axis=0)

# ── Alert engine ──────────────────────────────────────────────────────────────
engine = AlertEngine(CLASS_NAMES)

# ── Open video source ─────────────────────────────────────────────────────────
source = int(args.source) if args.source == "0" else args.source
cap    = cv2.VideoCapture(source)

if not cap.isOpened():
    print(f"Error: cannot open source '{args.source}'")
    sys.exit(1)

fps    = cap.get(cv2.CAP_PROP_FPS) or 25
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Source: {args.source} | {width}x{height} @ {fps:.1f}fps")
print(f"Event log: {log_path}")
print("Press Q to quit.\n")

# ── Last known state (held between skipped frames) ────────────────────────────
last_snap = {
    "current_class"    : "...",
    "current_conf"     : 0.0,
    "anomaly_score"    : 0.0,
    "anomaly_counter"  : 0,
    "dominant_class"   : "...",
    "window_confidence": 0.0,
    "alert_state"      : "NORMAL",
    "frame"            : 0,
}
last_probs = np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))

# ── Class switching detection (Phase 1 improvement) ───────────────────────────
recent_classes = deque(maxlen=10)

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1

    # ── Inference (every Nth frame) ───────────────────────────────────────
    if frame_idx % args.skip == 0:
        img_tensor = preprocess_frame(frame)
        probs      = model.predict(img_tensor, verbose=0)[0]
        last_probs = probs

        # Class switching detection
        recent_classes.append(int(np.argmax(probs)))
        high_switching = len(set(recent_classes)) >= 4

        # Override anomaly counter if high switching detected
        if high_switching:
            probs_modified = probs.copy()
            # Force anomaly score above threshold by suppressing max
            probs_modified *= 0.5   # reduce all confidences
            snap = engine.update(probs_modified)
        else:
            snap = engine.update(probs)

        last_snap = snap
        log_event(snap)
        send_arduino(snap["alert_state"])

    # ── Draw overlay ──────────────────────────────────────────────────────
    display = frame.copy()
    state   = last_snap["alert_state"]
    style   = STATE_STYLE[state]
    color   = style["color"]

    # Alert border
    if state != "NORMAL":
        cv2.rectangle(display, (0, 0),
                      (display.shape[1], display.shape[0]), color, 6)

    # Top-left info panel background
    cv2.rectangle(display, (0, 0), (400, 160), (0, 0, 0), -1)
    cv2.rectangle(display, (0, 0), (400, 160), color, 2)

    # Text lines
    lines = [
        f"Class    : {last_snap['current_class']}",
        f"Conf     : {last_snap['current_conf']:.2%}",
        f"Anomaly  : {last_snap['anomaly_score']:.2f}",
        f"Dominant : {last_snap['dominant_class']}",
        f"Counter  : {last_snap['anomaly_counter']}",
        f"STATE    : {style['label']}",
    ]
    for i, line in enumerate(lines):
        y = 25 + i * 23
        cv2.putText(display, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

    # Frame counter bottom right
    cv2.putText(display,
                f"Frame {frame_idx}",
                (display.shape[1] - 130, display.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.imshow("BovineGuard", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ── Cleanup ───────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
log_file.close()
if arduino:
    arduino.close()

print(f"\nSession complete.")
print(f"Events logged to: {log_path}")
