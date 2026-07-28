"""
BovineGuard — Phase 4: Risk Fusion Engine
==========================================
Combines three evidence streams into a single, explainable risk score:

    1. EfficientNet distress score  (visual appearance)
    2. Pose features score          (body geometry)
    3. Temporal score               (history trend)

Formula:
    risk = 0.6 * visual_score + 0.2 * pose_score + 0.2 * temporal_score

The engine is stateful per-cow. It maintains a short distress history
to compute the temporal trend, meaning a cow whose distress is *rising*
gets penalised harder than one with a stable low score.

Risk levels:
    LOW      < 0.35
    MEDIUM   0.35 – 0.65
    HIGH     > 0.65

Usage:
    engine = RiskEngine()

    risk_result = engine.update(
        stable_id     = 5,
        distress_score = 0.72,    # from distress_binary_best.keras
        pose_features  = features, # PoseFeatures from pose_features.py (or None)
    )

    print(risk_result.risk_score)   # 0.0 – 1.0
    print(risk_result.risk_level)   # "LOW" / "MEDIUM" / "HIGH"
    print(risk_result.explanation)  # human-readable string
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np

# Optional import — only needed for draw_risk_hud
try:
    from pose_features import PoseFeatures
except ImportError:
    PoseFeatures = None  # type: ignore


# ── Constants ─────────────────────────────────────────────────────────────────

RISK_LOW_THRESH    = 0.35
RISK_HIGH_THRESH   = 0.65

# Fusion weights — must sum to 1.0
WEIGHT_VISUAL      = 0.60
WEIGHT_POSE        = 0.20
WEIGHT_TEMPORAL    = 0.20

# Temporal window: how many past frames to look at for trend
TEMPORAL_WINDOW    = 30

# Temporal trend: how much history slope amplifies the score
TREND_SENSITIVITY  = 2.0   # multiply slope contribution


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class RiskResult:
    """Output of RiskEngine.update() for one cow in one frame."""
    stable_id:      int
    frame_idx:      int

    risk_score:     float           # final fused score [0, 1]
    risk_level:     str             # "LOW" / "MEDIUM" / "HIGH"

    visual_score:   float           # raw EfficientNet distress score
    pose_score:     float           # pose abnormality score (0 if no pose)
    temporal_score: float           # history trend score

    # Explanation strings for UI/dashboard
    explanation:    str             = ""
    flags:          List[str]       = field(default_factory=list)

    # Whether this frame should trigger an alert check
    alert_worthy:   bool            = False

    def to_dict(self) -> dict:
        return {
            "stable_id":      self.stable_id,
            "frame_idx":      self.frame_idx,
            "risk_score":     round(self.risk_score,    4),
            "risk_level":     self.risk_level,
            "visual_score":   round(self.visual_score,  4),
            "pose_score":     round(self.pose_score,    4),
            "temporal_score": round(self.temporal_score,4),
            "explanation":    self.explanation,
            "flags":          self.flags,
        }


# ── Per-cow state ─────────────────────────────────────────────────────────────

@dataclass
class CowRiskState:
    """Rolling state kept for each stable_id."""
    history:          Deque[float] = field(
        default_factory=lambda: deque(maxlen=TEMPORAL_WINDOW)
    )
    last_risk_score:  float = 0.0
    alert_count:      int   = 0


# ── Engine ────────────────────────────────────────────────────────────────────

class RiskEngine:
    """
    Stateful multi-source risk fusion engine.
    Maintains per-cow rolling history for temporal trend analysis.
    """

    def __init__(
        self,
        weight_visual:   float = WEIGHT_VISUAL,
        weight_pose:     float = WEIGHT_POSE,
        weight_temporal: float = WEIGHT_TEMPORAL,
        risk_low:        float = RISK_LOW_THRESH,
        risk_high:       float = RISK_HIGH_THRESH,
    ):
        # Normalise weights
        total = weight_visual + weight_pose + weight_temporal
        self.w_visual   = weight_visual   / total
        self.w_pose     = weight_pose     / total
        self.w_temporal = weight_temporal / total

        self.risk_low   = risk_low
        self.risk_high  = risk_high

        self._states: Dict[int, CowRiskState] = {}

    # ── Public API ────────────────────────────────────────────────────────

    def update(
        self,
        stable_id:      int,
        frame_idx:      int,
        distress_score: float,
        pose_features:  Optional["PoseFeatures"] = None,
    ) -> RiskResult:
        """
        Compute fused risk score for one cow in one frame.

        distress_score: [0, 1] from binary distress EfficientNet
        pose_features:  PoseFeatures object (or None if pose model not loaded)
        """
        state = self._get_state(stable_id)

        # ── 1. Visual score (EfficientNet distress) ───────────────────────
        visual_score = float(np.clip(distress_score, 0.0, 1.0))

        # ── 2. Pose score ─────────────────────────────────────────────────
        if pose_features is not None and pose_features.visible_kpts >= 3:
            pose_score = float(np.clip(pose_features.pose_score, 0.0, 1.0))
        else:
            # No pose model or insufficient keypoints:
            # redistribute its weight to visual
            pose_score = 0.0

        # ── 3. Temporal score (rising trend = higher danger) ──────────────
        temporal_score = self._temporal_score(state, visual_score)

        # ── 4. Fuse ───────────────────────────────────────────────────────
        if pose_features is None or pose_features.visible_kpts < 3:
            # No pose — split weight between visual and temporal only
            w_vis = self.w_visual + self.w_pose * 0.7
            w_tmp = self.w_temporal + self.w_pose * 0.3
            risk_score = float(np.clip(
                w_vis * visual_score + w_tmp * temporal_score,
                0.0, 1.0
            ))
        else:
            risk_score = float(np.clip(
                self.w_visual * visual_score
                + self.w_pose * pose_score
                + self.w_temporal * temporal_score,
                0.0, 1.0
            ))

        # ── 5. Update state ───────────────────────────────────────────────
        state.history.append(visual_score)
        state.last_risk_score = risk_score

        # ── 6. Risk level ─────────────────────────────────────────────────
        if risk_score >= self.risk_high:
            risk_level = "HIGH"
        elif risk_score >= self.risk_low:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # ── 7. Build explanation + flags ──────────────────────────────────
        flags, explanation = self._explain(
            visual_score, pose_score, temporal_score,
            pose_features, risk_level
        )

        alert_worthy = risk_level == "HIGH"
        if alert_worthy:
            state.alert_count += 1

        return RiskResult(
            stable_id=stable_id,
            frame_idx=frame_idx,
            risk_score=risk_score,
            risk_level=risk_level,
            visual_score=visual_score,
            pose_score=pose_score,
            temporal_score=temporal_score,
            explanation=explanation,
            flags=flags,
            alert_worthy=alert_worthy,
        )

    def get_last_risk(self, stable_id: int) -> float:
        """Quick lookup of last computed risk score for a cow."""
        return self._states.get(stable_id, CowRiskState()).last_risk_score

    def remove_cow(self, stable_id: int) -> None:
        """Drop state when a cow leaves the scene permanently."""
        self._states.pop(stable_id, None)

    # ── Internal ──────────────────────────────────────────────────────────

    def _get_state(self, stable_id: int) -> CowRiskState:
        if stable_id not in self._states:
            self._states[stable_id] = CowRiskState()
        return self._states[stable_id]

    def _temporal_score(self, state: CowRiskState, current_score: float) -> float:
        """
        Compute temporal risk contribution.

        Two components:
        a) Rolling mean: sustained high scores matter
        b) Trend (slope): rising distress amplified
        """
        history = list(state.history)

        if len(history) == 0:
            return current_score

        rolling_mean = float(np.mean(history))

        # Trend: linear slope of recent history
        if len(history) >= 4:
            x = np.arange(len(history), dtype=np.float32)
            y = np.array(history, dtype=np.float32)
            # Simple least-squares slope
            slope = float(np.polyfit(x, y, 1)[0])
            # Positive slope = rising distress (dangerous)
            trend_contrib = float(np.clip(slope * TREND_SENSITIVITY, -0.2, 0.3))
        else:
            trend_contrib = 0.0

        temporal = float(np.clip(rolling_mean + trend_contrib, 0.0, 1.0))
        return temporal

    def _explain(
        self,
        visual: float,
        pose: float,
        temporal: float,
        pf: Optional["PoseFeatures"],
        risk_level: str,
    ):
        flags = []
        parts = []

        # Visual flags
        if visual >= 0.65:
            flags.append("HIGH_VISUAL_DISTRESS")
            parts.append(f"visual distress={visual:.0%}")
        elif visual >= 0.35:
            flags.append("MODERATE_VISUAL_DISTRESS")
            parts.append(f"visual distress={visual:.0%}")

        # Pose flags
        if pf is not None and pf.visible_kpts >= 3:
            if pf.tail_angle is not None and pf.tail_angle > 0.5:
                flags.append("RAISED_TAIL")
                parts.append(f"raised tail={pf.tail_angle:.2f}")
            if pf.back_curvature is not None and pf.back_curvature > 0.5:
                flags.append("BOWED_BACK")
                parts.append(f"back bow={pf.back_curvature:.2f}")
            if pf.head_drop is not None and pf.head_drop > 0.5:
                flags.append("HEAD_DROPPED")
                parts.append(f"head drop={pf.head_drop:.2f}")
            if pf.leg_asymmetry is not None and pf.leg_asymmetry > 0.4:
                flags.append("LEG_ASYMMETRY")
                parts.append(f"leg asym={pf.leg_asymmetry:.2f}")
            if pf.movement_score is not None and pf.movement_score < 0.05:
                flags.append("IMMOBILITY")
                parts.append("immobile")

        # Temporal flags
        if temporal >= 0.60:
            flags.append("SUSTAINED_DISTRESS")
            parts.append(f"sustained={temporal:.0%}")
        elif temporal >= 0.40 and temporal > visual + 0.10:
            flags.append("RISING_TREND")
            parts.append("rising trend")

        if risk_level == "HIGH":
            prefix = "⚠ HIGH RISK: "
        elif risk_level == "MEDIUM":
            prefix = "⚡ MEDIUM: "
        else:
            prefix = "✓ "

        explanation = prefix + (", ".join(parts) if parts else "normal")
        return flags, explanation


# ── HUD drawing helper ────────────────────────────────────────────────────────

def draw_risk_hud(
    frame,              # np.ndarray
    rows: list,         # list of dicts from pipeline (with risk_result key)
    font_scale: float = 0.45,
) -> None:
    """
    Draw a compact risk summary panel in the top-left corner.
    Call AFTER draw_overlay().

    rows: pipeline rows — each must have 'stable_id' and 'risk_result' key.
    """
    import cv2
    import numpy as np

    high_risk = [r for r in rows if r.get("risk_result") and r["risk_result"].risk_level == "HIGH"]
    med_risk  = [r for r in rows if r.get("risk_result") and r["risk_result"].risk_level == "MEDIUM"]

    # Compact top bar
    h, w = frame.shape[:2]
    bar_y = 115
    bar_h = 28

    # Background
    cv2.rectangle(frame, (0, bar_y), (w, bar_y + bar_h), (10, 10, 20), -1)

    status_text = f"RISK ENGINE | HIGH:{len(high_risk)}  MED:{len(med_risk)}"
    status_col  = (0, 0, 220) if high_risk else (0, 180, 255) if med_risk else (80, 200, 80)
    cv2.putText(
        frame, status_text, (12, bar_y + 19),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_col, 2, cv2.LINE_AA
    )

    # Risk scores inline with cow labels are drawn in draw_overlay (pipeline)
