"""
Alert Engine — BovineGuard Step 5 + 6
Combines:
  - Anomaly score  : 1 - max(softmax)  → how uncertain the model is
  - Temporal window: sliding 10-frame majority vote
  - Alert states   : NORMAL / WARNING / CRITICAL

Designed to be imported by the inference loop (Step 7).
Also has a standalone test function at the bottom.
"""

from collections import deque
import numpy as np
import json
import os

# ── Config ────────────────────────────────────────────────────────────────────
WINDOW_SIZE       = 10     # frames in sliding window
WARNING_THRESHOLD  = 5     # consecutive anomaly frames → WARNING
CRITICAL_THRESHOLD = 10    # consecutive anomaly frames → CRITICAL
ANOMALY_SCORE_THRESH = 0.35  # above this = uncertain / out-of-distribution

# Behaviours that are NOT inherently distress signals but
# whose sustained absence or unusual duration triggers alerts.
# For Phase 1 we flag any sustained low-confidence prediction.
# Phase 1C will add duration-based logic per class.
NORMAL_BEHAVIOURS  = {"foraging", "rumination", "drinking_water",
                      "lying_down", "stand"}


class AlertEngine:
    """
    Stateful alert engine. Feed one prediction at a time via .update().
    Query current alert state via .state, .anomaly_score, .dominant_class.
    """

    def __init__(self, class_names, window_size=WINDOW_SIZE):
        self.class_names         = class_names
        self.window_size         = window_size
        self.prediction_window   = deque(maxlen=window_size)
        self.confidence_window   = deque(maxlen=window_size)
        self.anomaly_counter     = 0   # consecutive high-anomaly frames
        self.frame_count         = 0

        # Current state (updated on each .update() call)
        self.state               = "NORMAL"
        self.dominant_class      = None
        self.anomaly_score       = 0.0
        self.window_confidence   = 0.0

    def update(self, softmax_probs: np.ndarray):
        """
        softmax_probs: 1D array of length num_classes, sums to 1.
        Returns: dict with current state snapshot.
        """
        self.frame_count += 1

        # ── Anomaly score ─────────────────────────────────────────────────
        max_prob           = float(np.max(softmax_probs))
        self.anomaly_score = 1.0 - max_prob
        pred_class_idx     = int(np.argmax(softmax_probs))
        pred_class_name    = self.class_names[pred_class_idx]

        # ── Update windows ────────────────────────────────────────────────
        self.prediction_window.append(pred_class_idx)
        self.confidence_window.append(max_prob)

        # ── Dominant class in window (majority vote) ──────────────────────
        if self.prediction_window:
            counts = np.bincount(
                list(self.prediction_window),
                minlength=len(self.class_names))
            dominant_idx        = int(np.argmax(counts))
            self.dominant_class = self.class_names[dominant_idx]
            self.window_confidence = float(np.mean(self.confidence_window))

        # ── Anomaly counter logic ─────────────────────────────────────────
        if self.anomaly_score > ANOMALY_SCORE_THRESH:
            self.anomaly_counter += 1
        else:
            # Cool down: reduce counter, don't reset instantly
            self.anomaly_counter = max(0, self.anomaly_counter - 1)

        # ── Alert state ───────────────────────────────────────────────────
        if self.anomaly_counter >= CRITICAL_THRESHOLD:
            self.state = "CRITICAL"
        elif self.anomaly_counter >= WARNING_THRESHOLD:
            self.state = "WARNING"
        else:
            self.state = "NORMAL"

        return self._snapshot(pred_class_name, max_prob)

    def _snapshot(self, current_class, current_conf):
        return {
            "frame"            : self.frame_count,
            "current_class"    : current_class,
            "current_conf"     : round(current_conf, 4),
            "anomaly_score"    : round(self.anomaly_score, 4),
            "anomaly_counter"  : self.anomaly_counter,
            "dominant_class"   : self.dominant_class,
            "window_confidence": round(self.window_confidence, 4),
            "alert_state"      : self.state,
        }

    def reset(self):
        self.prediction_window.clear()
        self.confidence_window.clear()
        self.anomaly_counter  = 0
        self.frame_count      = 0
        self.state            = "NORMAL"
        self.dominant_class   = None
        self.anomaly_score    = 0.0
        self.window_confidence = 0.0


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    CLASS_NAMES = json.load(open(os.path.expanduser(
        "~/bovineguard/outputs_efficientnet/class_names.json")))

    engine = AlertEngine(CLASS_NAMES)

    print("── Alert Engine Test ─────────────────────────────────────")
    print("Scenario 1: 15 normal high-confidence foraging predictions")
    foraging_idx = CLASS_NAMES.index("foraging")
    for i in range(15):
        probs = np.full(len(CLASS_NAMES), 0.02)
        probs[foraging_idx] = 0.92
        snap = engine.update(probs)
        if i in [0, 4, 9, 14]:
            print(f"  Frame {snap['frame']:>3} | "
                  f"{snap['current_class']:<16} conf={snap['current_conf']:.2f} | "
                  f"anomaly={snap['anomaly_score']:.2f} | "
                  f"counter={snap['anomaly_counter']} | "
                  f"state={snap['alert_state']}")

    print()
    print("Scenario 2: 12 consecutive low-confidence uncertain frames")
    engine.reset()
    for i in range(12):
        # Uniform distribution = maximally uncertain
        probs = np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
        # Add small noise
        probs += np.random.uniform(-0.02, 0.02, len(CLASS_NAMES))
        probs = np.clip(probs, 0, 1)
        probs /= probs.sum()
        snap = engine.update(probs)
        print(f"  Frame {snap['frame']:>3} | "
              f"{snap['current_class']:<16} conf={snap['current_conf']:.2f} | "
              f"anomaly={snap['anomaly_score']:.2f} | "
              f"counter={snap['anomaly_counter']} | "
              f"state={snap['alert_state']}")

    print()
    print("Scenario 3: 5 uncertain then recovery to normal")
    engine.reset()
    for i in range(5):
        probs = np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
        snap  = engine.update(probs)
        print(f"  Frame {snap['frame']:>3} [uncertain] "
              f"counter={snap['anomaly_counter']} state={snap['alert_state']}")

    rumination_idx = CLASS_NAMES.index("rumination")
    for i in range(8):
        probs = np.full(len(CLASS_NAMES), 0.02)
        probs[rumination_idx] = 0.91
        snap = engine.update(probs)
        print(f"  Frame {snap['frame']:>3} [normal]    "
              f"counter={snap['anomaly_counter']} state={snap['alert_state']}")

    print()
    print("── Engine Test Complete ──────────────────────────────────")
    print("Expected:")
    print("  Scenario 1: all NORMAL, counter stays 0")
    print("  Scenario 2: WARNING at frame 5, CRITICAL at frame 10+")
    print("  Scenario 3: counter rises to 5, then cools down to 0")
    print("─────────────────────────────────────────────────────────\n")
