"""
BovineGuard — Phase 3: Pose Feature Extractor
==============================================
Extracts behavioural features from YOLOv8-pose keypoints.

Keypoint index map (12 keypoints):
    0  Nose
    1  Right Eye
    2  Left Eye
    3  Neck
    4  Left Front Hoof
    5  Right Front Hoof
    6  Left Back Hoof
    7  Right Back Hoof
    8  Backbone
    9  Tail Root
    10 Backpose Center
    11 Stomach

Features extracted:
    tail_angle         — tail elevation relative to back centreline
    back_curvature     — spine bow angle (Neck→Backbone→TailRoot)
    head_drop          — nose drop below neck level (0=level, 1=fully dropped)
    leg_asymmetry      — front/rear stance width imbalance
    movement_score     — normalised hoof displacement per frame

All features are in [0, 1] range (or None if keypoints insufficient).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

import numpy as np


# ── Keypoint indices ──────────────────────────────────────────────────────────
KP_NOSE         = 0
KP_R_EYE        = 1
KP_L_EYE        = 2
KP_NECK         = 3
KP_LF_HOOF      = 4
KP_RF_HOOF      = 5
KP_LB_HOOF      = 6
KP_RB_HOOF      = 7
KP_BACKBONE     = 8
KP_TAIL_ROOT    = 9
KP_BACKPOSE_CTR = 10
KP_STOMACH      = 11

# Visibility threshold — keypoints below this confidence are ignored
# Set conservatively low: Tail-Root avg conf ~0.26 in this camera angle
VIS_THRESH = 0.25


# ── Data class ────────────────────────────────────────────────────────────────

@dataclass
class PoseFeatures:
    """
    All pose-derived features for one cow in one frame.
    None = keypoints not visible / insufficient.
    """
    tail_angle:        Optional[float] = None   # 0=flat, 1=fully raised
    back_curvature:    Optional[float] = None   # 0=straight, 1=strongly bowed
    head_drop:         Optional[float] = None   # 0=head up, 1=head dropped
    leg_asymmetry:     Optional[float] = None   # 0=symmetric, 1=highly asymmetric
    movement_score:    Optional[float] = None   # 0=still, 1=fast movement

    # Summary score — pose abnormality index [0, 1]
    pose_score:        float = 0.0

    # Keypoints that were visible this frame (for debug)
    visible_kpts:      int  = 0

    def to_dict(self) -> dict:
        return {
            "tail_angle":     round(self.tail_angle,     3) if self.tail_angle     is not None else None,
            "back_curvature": round(self.back_curvature, 3) if self.back_curvature is not None else None,
            "head_drop":      round(self.head_drop,      3) if self.head_drop      is not None else None,
            "leg_asymmetry":  round(self.leg_asymmetry,  3) if self.leg_asymmetry  is not None else None,
            "movement_score": round(self.movement_score, 3) if self.movement_score is not None else None,
            "pose_score":     round(self.pose_score,     3),
            "visible_kpts":   self.visible_kpts,
        }


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _vec_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
    """Angle at vertex B formed by points A–B–C, in degrees [0, 180]."""
    ba = a - b
    bc = c - b
    n_ba = np.linalg.norm(ba)
    n_bc = np.linalg.norm(bc)
    if n_ba < 1e-6 or n_bc < 1e-6:
        return None
    cos_a = np.clip(np.dot(ba, bc) / (n_ba * n_bc), -1.0, 1.0)
    return float(math.degrees(math.acos(cos_a)))


def _signed_angle_from_horizontal(p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Signed angle of vector p1→p2 relative to the positive X axis, in degrees.
    Positive = upward (in image coords Y increases downward, so we negate).
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]   # image Y increases downward
    return float(math.degrees(math.atan2(-dy, abs(dx) + 1e-9)))


def _kp_ok(kp: np.ndarray, vis: float) -> bool:
    """True if the keypoint is visible enough to use."""
    return vis >= VIS_THRESH


def _kp_xy(keypoints_xy: np.ndarray, keypoints_conf: np.ndarray,
           idx: int) -> Optional[np.ndarray]:
    """Return (x, y) array if keypoint is visible, else None."""
    if idx >= len(keypoints_conf):
        return None
    if keypoints_conf[idx] < VIS_THRESH:
        return None
    return keypoints_xy[idx].copy()


# ── Feature calculations ──────────────────────────────────────────────────────

def _tail_angle(kp_xy: np.ndarray, kp_conf: np.ndarray) -> Optional[float]:
    """
    Tail elevation angle.

    Primary:  Backpose Center (10) → Tail Root (9)
    Fallback: Backbone (8) → Tail Root (9)

    Returns [0, 1]: 0=flat/down, 1=raised (≥60°)
    Returns None if TailRoot is not visible.
    """
    tail = _kp_xy(kp_xy, kp_conf, KP_TAIL_ROOT)
    if tail is None:
        return None  # Need real tail root — no proxy

    # Base point: prefer Backpose Center, fallback to Backbone
    ctr = _kp_xy(kp_xy, kp_conf, KP_BACKPOSE_CTR)
    if ctr is None:
        ctr = _kp_xy(kp_xy, kp_conf, KP_BACKBONE)
    if ctr is None:
        return None

    angle = _signed_angle_from_horizontal(ctr, tail)
    return float(np.clip(angle / 60.0, 0.0, 1.0))


def _back_curvature(kp_xy: np.ndarray, kp_conf: np.ndarray) -> Optional[float]:
    """
    Spine bow angle at Backbone vertex: Neck (3) – Backbone (8) – Tail Root (9).

    Returns [0, 1]: 0=straight back, 1=severely bowed.
    Returns None if any of the three keypoints are not visible.
    """
    neck     = _kp_xy(kp_xy, kp_conf, KP_NECK)
    backbone = _kp_xy(kp_xy, kp_conf, KP_BACKBONE)
    tail     = _kp_xy(kp_xy, kp_conf, KP_TAIL_ROOT)

    if neck is None or backbone is None or tail is None:
        return None  # Need all three real spine points

    angle = _vec_angle_deg(neck, backbone, tail)
    if angle is None:
        return None

    curvature = (180.0 - angle) / 60.0
    return float(np.clip(curvature, 0.0, 1.0))


def _head_drop(kp_xy: np.ndarray, kp_conf: np.ndarray,
               img_height: float = 1.0) -> Optional[float]:
    """
    Head drop score: how far the nose has dropped below neck level.

    Normal: nose ≈ same height or above neck.
    Distress/sick: nose well below neck (grazing is ok, but sustained drop matters).

    Uses: Nose (0), Neck (3).
    Y in image coords: larger Y = lower in frame.

    Returns [0, 1]:
        0.0 = nose at or above neck (head up)
        1.0 = nose dropped by ≥ 30% of frame height
    """
    nose = _kp_xy(kp_xy, kp_conf, KP_NOSE)
    neck = _kp_xy(kp_xy, kp_conf, KP_NECK)

    if nose is None or neck is None:
        return None

    # Positive drop = nose below neck (larger y = lower in image)
    drop_px = float(nose[1] - neck[1])
    drop_norm = drop_px / max(1.0, img_height)
    return float(np.clip(drop_norm / 0.30, 0.0, 1.0))


def _leg_asymmetry(kp_xy: np.ndarray, kp_conf: np.ndarray) -> Optional[float]:
    """
    Leg stance asymmetry.

    Uses front hoof pair (4, 5) and rear hoof pair (6, 7).
    Computes width of front stance vs rear stance.
    High asymmetry = possible lameness / abnormal weight distribution.

    Returns [0, 1]:
        0.0 = perfectly symmetric
        1.0 = severe asymmetry (one side very narrow, the other wide)
    """
    lf = _kp_xy(kp_xy, kp_conf, KP_LF_HOOF)
    rf = _kp_xy(kp_xy, kp_conf, KP_RF_HOOF)
    lb = _kp_xy(kp_xy, kp_conf, KP_LB_HOOF)
    rb = _kp_xy(kp_xy, kp_conf, KP_RB_HOOF)

    scores = []
    if lf is not None and rf is not None:
        front_w = abs(float(lf[0] - rf[0]))
        scores.append(front_w)
    if lb is not None and rb is not None:
        rear_w = abs(float(lb[0] - rb[0]))
        scores.append(rear_w)

    if len(scores) < 2:
        return None

    # Ratio of imbalance between front and rear width
    mean_w = np.mean(scores)
    if mean_w < 1e-6:
        return 0.0
    diff = abs(scores[0] - scores[1])
    asymmetry = diff / mean_w
    return float(np.clip(asymmetry, 0.0, 1.0))


# ── Movement tracker ─────────────────────────────────────────────────────────

class HoofMovementTracker:
    """
    Tracks hoof positions across frames to compute movement score.
    One instance per stable_id.
    """

    def __init__(self, history_len: int = 10):
        # Store last N (x, y) positions for each hoof
        self._histories: Dict[int, Deque[np.ndarray]] = {
            KP_LF_HOOF: deque(maxlen=history_len),
            KP_RF_HOOF: deque(maxlen=history_len),
            KP_LB_HOOF: deque(maxlen=history_len),
            KP_RB_HOOF: deque(maxlen=history_len),
        }

    def update(self, kp_xy: np.ndarray, kp_conf: np.ndarray) -> Optional[float]:
        """
        Update with new keypoints, return movement score [0, 1] or None.

        Score of 0 = stationary hooves.
        Score of 1 = hooves moving at "fast run" speed (≥ 80px/frame normalised).
        """
        any_updated = False
        for idx in [KP_LF_HOOF, KP_RF_HOOF, KP_LB_HOOF, KP_RB_HOOF]:
            kp = _kp_xy(kp_xy, kp_conf, idx)
            if kp is not None:
                self._histories[idx].append(kp)
                any_updated = True

        if not any_updated:
            return None

        displacements = []
        for idx, hist in self._histories.items():
            if len(hist) >= 2:
                d = np.linalg.norm(hist[-1] - hist[-2])
                displacements.append(float(d))

        if not displacements:
            return None

        avg_disp = float(np.mean(displacements))
        # Normalise: 0 px/frame → 0, 80 px/frame → 1.0
        return float(np.clip(avg_disp / 80.0, 0.0, 1.0))

    def reset(self) -> None:
        for h in self._histories.values():
            h.clear()


# ── Main extractor ────────────────────────────────────────────────────────────

class PoseFeatureExtractor:
    """
    Stateful per-cow pose feature extractor.

    One instance per pipeline run. Maintains per-cow HoofMovementTrackers.

    Usage:
        extractor = PoseFeatureExtractor()

        # Per frame, after pose model inference:
        for cow in detected_cows:
            features = extractor.extract(
                stable_id   = cow.stable_id,
                keypoints_xy   = kp_xy,    # shape [12, 2], pixel coords
                keypoints_conf = kp_conf,  # shape [12],   visibility confidence
                img_height  = frame.shape[0],
            )
            # features.pose_score, features.tail_angle, etc.
    """

    # Weights for each feature contributing to pose_score
    WEIGHTS = {
        "tail_angle":      0.35,
        "back_curvature":  0.25,
        "head_drop":       0.20,
        "leg_asymmetry":   0.10,
        "movement_score":  0.10,   # low movement is suspicious too (see below)
    }

    # For movement: very low movement is also a concern (immobility flag)
    IMMOBILITY_THRESH = 0.03   # below this movement = flagged

    def __init__(self):
        self._trackers: Dict[int, HoofMovementTracker] = {}

    def _get_tracker(self, stable_id: int) -> HoofMovementTracker:
        if stable_id not in self._trackers:
            self._trackers[stable_id] = HoofMovementTracker()
        return self._trackers[stable_id]

    def extract(
        self,
        stable_id: int,
        keypoints_xy: np.ndarray,    # [N_kpts, 2] in pixel coords
        keypoints_conf: np.ndarray,  # [N_kpts]
        img_height: float = 720.0,
    ) -> PoseFeatures:
        """
        Extract all pose features for one cow in one frame.

        keypoints_xy and keypoints_conf must be in the 12-keypoint order
        defined at the top of this file.
        """
        if keypoints_xy is None or len(keypoints_xy) == 0:
            return PoseFeatures()

        kp_xy   = np.asarray(keypoints_xy,   dtype=np.float32)
        kp_conf = np.asarray(keypoints_conf, dtype=np.float32)

        visible = int(np.sum(kp_conf >= VIS_THRESH))

        # ── Individual features ───────────────────────────────────────────
        tail     = _tail_angle(kp_xy, kp_conf)
        curv     = _back_curvature(kp_xy, kp_conf)
        head     = _head_drop(kp_xy, kp_conf, img_height)
        asym     = _leg_asymmetry(kp_xy, kp_conf)

        tracker  = self._get_tracker(stable_id)
        movement = tracker.update(kp_xy, kp_conf)

        # ── Movement score: immobility is also a warning signal ───────────
        movement_risk = None
        if movement is not None:
            if movement < self.IMMOBILITY_THRESH:
                # Very still: flag as moderate concern
                movement_risk = 0.4
            else:
                # High movement: normal locomotion = low concern
                movement_risk = max(0.0, 1.0 - movement)

        # ── Composite pose score ──────────────────────────────────────────
        feature_map = {
            "tail_angle":     tail,
            "back_curvature": curv,
            "head_drop":      head,
            "leg_asymmetry":  asym,
            "movement_score": movement_risk,
        }

        total_w = 0.0
        weighted_sum = 0.0
        for key, val in feature_map.items():
            if val is not None:
                w = self.WEIGHTS[key]
                weighted_sum += w * val
                total_w += w

        pose_score = float(weighted_sum / total_w) if total_w > 0 else 0.0

        return PoseFeatures(
            tail_angle=tail,
            back_curvature=curv,
            head_drop=head,
            leg_asymmetry=asym,
            movement_score=movement,
            pose_score=pose_score,
            visible_kpts=visible,
        )

    def remove_cow(self, stable_id: int) -> None:
        """Clean up tracker for a cow that has left the scene."""
        self._trackers.pop(stable_id, None)


# ── Skeleton drawing ──────────────────────────────────────────────────────────

# Skeleton connections: (kpt_A, kpt_B, BGR_colour)
SKELETON_EDGES = [
    (KP_NOSE,     KP_NECK,         (180, 220, 255)),  # nose - neck
    (KP_R_EYE,    KP_NECK,         (180, 220, 255)),  # eye - neck
    (KP_L_EYE,    KP_NECK,         (180, 220, 255)),
    (KP_NECK,     KP_BACKBONE,     (120, 220, 120)),  # neck - backbone (spine)
    (KP_BACKBONE, KP_BACKPOSE_CTR, (120, 220, 120)),
    (KP_BACKPOSE_CTR, KP_TAIL_ROOT,(255, 160, 80)),   # spine - tail
    (KP_BACKBONE, KP_STOMACH,      (180, 180, 80)),   # backbone - stomach
    (KP_NECK,     KP_LF_HOOF,      (80, 200, 255)),   # front legs
    (KP_NECK,     KP_RF_HOOF,      (80, 200, 255)),
    (KP_TAIL_ROOT,KP_LB_HOOF,      (200, 120, 255)),  # rear legs
    (KP_TAIL_ROOT,KP_RB_HOOF,      (200, 120, 255)),
]

KPT_COLORS_BGR = [
    (255, 200, 180),  # 0  Nose
    (180, 220, 255),  # 1  R-Eye
    (180, 220, 255),  # 2  L-Eye
    (120, 255, 120),  # 3  Neck
    (80,  200, 255),  # 4  L-Front-Hoof
    (80,  200, 255),  # 5  R-Front-Hoof
    (200, 120, 255),  # 6  L-Back-Hoof
    (200, 120, 255),  # 7  R-Back-Hoof
    (100, 255, 180),  # 8  Backbone
    (255, 160, 80),   # 9  Tail-Root
    (255, 200, 80),   # 10 Backpose-Center
    (180, 180, 80),   # 11 Stomach
]

KPT_NAMES = [
    "Nose", "R-Eye", "L-Eye", "Neck",
    "LF-Hoof", "RF-Hoof", "LB-Hoof", "RB-Hoof",
    "Backbone", "Tail-Root", "BP-Ctr", "Stomach",
]


def draw_skeleton(
    frame: np.ndarray,
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    features: Optional[PoseFeatures] = None,
    draw_labels: bool = False,
) -> None:
    """
    Draw skeleton overlay on frame IN-PLACE.

    keypoints_xy:   [12, 2] pixel coords
    keypoints_conf: [12]    visibility confidence
    """
    if keypoints_xy is None or len(keypoints_xy) == 0:
        return

    kp_xy   = np.asarray(keypoints_xy,   dtype=np.float32)
    kp_conf = np.asarray(keypoints_conf, dtype=np.float32)

    # Draw edges
    for (a, b, color) in SKELETON_EDGES:
        if a >= len(kp_conf) or b >= len(kp_conf):
            continue
        if kp_conf[a] < VIS_THRESH or kp_conf[b] < VIS_THRESH:
            continue
        p1 = tuple(kp_xy[a].astype(int).tolist())
        p2 = tuple(kp_xy[b].astype(int).tolist())
        cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)

    # Draw keypoints
    for i in range(min(12, len(kp_conf))):
        if kp_conf[i] < VIS_THRESH:
            continue
        px, py = int(kp_xy[i, 0]), int(kp_xy[i, 1])
        color = KPT_COLORS_BGR[i] if i < len(KPT_COLORS_BGR) else (200, 200, 200)
        cv2.circle(frame, (px, py), 5, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)

        if draw_labels:
            name = KPT_NAMES[i] if i < len(KPT_NAMES) else f"k{i}"
            cv2.putText(
                frame, name, (px + 6, py - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, color, 1, cv2.LINE_AA
            )

    # Draw feature annotations
    if features is not None and features.tail_angle is not None:
        tail_xy = _kp_xy(kp_xy, kp_conf, KP_TAIL_ROOT)
        if tail_xy is not None:
            ta = features.tail_angle
            label = f"tail:{ta:.2f}"
            col = (80, 80, 255) if ta > 0.6 else (0, 200, 255) if ta > 0.3 else (100, 220, 100)
            cv2.putText(
                frame, label,
                (int(tail_xy[0]) + 8, int(tail_xy[1]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA
            )


# Import cv2 only when drawing is needed
try:
    import cv2
except ImportError:
    pass  # draw_skeleton will fail gracefully without cv2
