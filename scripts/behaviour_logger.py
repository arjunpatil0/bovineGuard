"""
BovineGuard — Phase 1: Persistent Behaviour Logger
====================================================
Writes two output files during pipeline run:
  1. alerts.csv         — one row per alert event (WARNING/CRITICAL transitions)
  2. cow_history.json   — full per-cow timeline: distress, behaviour, tail_angle placeholder

Also provides:
  - TimelineGraphGenerator: creates matplotlib per-cow timeline plots after run

Usage (in pipeline.py):
    from behaviour_logger import BehaviourLogger
    logger = BehaviourLogger(output_dir="outputs/run_001")

    # Per frame, after ReID assignment:
    logger.update(
        frame_idx=frame_idx,
        timestamp_sec=frame_idx / src_fps,
        stable_id=sid,
        behaviour=behaviour,
        behaviour_conf=behaviour_conf,
        distress_score=distress_score,   # 0.0–1.0 from binary classifier
        anomaly_flag=anomaly_flag,        # "NORMAL" / "ANOMALY"
    )

    # At end of run:
    logger.finalise()
    logger.generate_timeline_graphs()
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np


# ── Data structures ───────────────────────────────────────────────────────────

class CowTimelineEntry:
    """One timestep snapshot for a single cow."""
    __slots__ = [
        "frame", "timestamp_sec", "stable_id",
        "behaviour", "behaviour_conf",
        "distress_score", "anomaly_flag"
    ]

    def __init__(
        self,
        frame: int,
        timestamp_sec: float,
        stable_id: int,
        behaviour: str,
        behaviour_conf: float,
        distress_score: float = 0.0,
        anomaly_flag: str = "NORMAL",
    ):
        self.frame            = frame
        self.timestamp_sec    = timestamp_sec
        self.stable_id        = stable_id
        self.behaviour        = behaviour
        self.behaviour_conf   = behaviour_conf
        self.distress_score   = distress_score
        self.anomaly_flag     = anomaly_flag

    def to_dict(self) -> dict:
        return {
            "frame":           self.frame,
            "timestamp_sec":   round(self.timestamp_sec, 3),
            "stable_id":       self.stable_id,
            "behaviour":       self.behaviour,
            "behaviour_conf":  round(self.behaviour_conf, 4),
            "distress_score":  round(self.distress_score, 4),
            "anomaly_flag":    self.anomaly_flag,
        }


class AlertEvent:
    """Logged when a cow transitions to WARNING or CRITICAL."""
    __slots__ = ["timestamp_sec", "frame", "stable_id", "alert_level",
                 "trigger_behaviour", "distress_score"]

    def __init__(
        self,
        timestamp_sec: float,
        frame: int,
        stable_id: int,
        alert_level: str,          # "WARNING" or "CRITICAL"
        trigger_behaviour: str,
        distress_score: float = 0.0,
    ):
        self.timestamp_sec    = timestamp_sec
        self.frame            = frame
        self.stable_id        = stable_id
        self.alert_level      = alert_level
        self.trigger_behaviour = trigger_behaviour
        self.distress_score   = distress_score

    def to_dict(self) -> dict:
        ts = datetime.fromtimestamp(self.timestamp_sec).strftime("%M:%S") if self.timestamp_sec >= 0 else "00:00"
        return {
            "time_in_video":   f"{int(self.timestamp_sec // 60):02d}:{int(self.timestamp_sec % 60):02d}",
            "timestamp_sec":   round(self.timestamp_sec, 3),
            "frame":           self.frame,
            "stable_id":       self.stable_id,
            "cow_label":       f"Cow_{self.stable_id:02d}",
            "alert_level":     self.alert_level,
            "trigger_behaviour": self.trigger_behaviour,
            "distress_score":  round(self.distress_score, 4),
        }


# ── BehaviourLogger ──────────────────────────────────────────────────────────

class BehaviourLogger:
    """
    Persistent logger for per-cow behaviour history and alert events.

    Outputs:
        <output_dir>/alerts.csv        — alert event log
        <output_dir>/cow_history.json  — full per-cow timeline
    """

    # Alert thresholds: how many consecutive ANOMALY frames before escalating
    WARNING_FRAMES  = 15   # ~0.5s at 30fps
    CRITICAL_FRAMES = 90   # ~3.0s at 30fps
    DISTRESS_ALERT_THRESHOLD = 0.85  # increased from 0.65 to reduce false positives

    def __init__(self, output_dir: str, fps: float = 30.0):
        self.output_dir = output_dir
        self.fps = fps
        os.makedirs(output_dir, exist_ok=True)

        # Per-cow history: stable_id → list of CowTimelineEntry
        self._history: Dict[int, List[CowTimelineEntry]] = defaultdict(list)

        # Alert tracking per cow
        self._alert_state: Dict[int, str] = defaultdict(lambda: "NORMAL")
        self._anomaly_counter: Dict[int, int] = defaultdict(int)
        self._alert_events: List[AlertEvent] = []

        # Open alerts.csv for streaming writes
        self._alerts_path = os.path.join(output_dir, "alerts.csv")
        self._alerts_file = open(self._alerts_path, "w", newline="")
        self._alerts_writer = csv.DictWriter(self._alerts_file, fieldnames=[
            "time_in_video", "timestamp_sec", "frame", "stable_id", "cow_label",
            "alert_level", "trigger_behaviour", "distress_score"
        ])
        self._alerts_writer.writeheader()

        self._total_frames_seen = 0
        self._finalised = False

    # ── Public API ────────────────────────────────────────────────────────────

    def update(
        self,
        frame_idx: int,
        timestamp_sec: float,
        stable_id: int,
        behaviour: str,
        behaviour_conf: float,
        distress_score: float = 0.0,
        anomaly_flag: str = "NORMAL",
    ) -> Optional[AlertEvent]:
        """
        Record one frame observation for one cow.
        Returns an AlertEvent if an alert was triggered this frame, else None.
        """
        entry = CowTimelineEntry(
            frame=frame_idx,
            timestamp_sec=timestamp_sec,
            stable_id=stable_id,
            behaviour=behaviour,
            behaviour_conf=behaviour_conf,
            distress_score=distress_score,
            anomaly_flag=anomaly_flag,
        )
        self._history[stable_id].append(entry)
        self._total_frames_seen += 1

        # ── Alert logic ───────────────────────────────────────────────────
        is_distress = (
            anomaly_flag == "ANOMALY"
            or distress_score >= self.DISTRESS_ALERT_THRESHOLD
        )

        if is_distress:
            self._anomaly_counter[stable_id] += 1
        else:
            self._anomaly_counter[stable_id] = max(0, self._anomaly_counter[stable_id] - 1)

        prev_state = self._alert_state[stable_id]
        counter = self._anomaly_counter[stable_id]

        if counter >= self.CRITICAL_FRAMES:
            new_state = "CRITICAL"
        elif counter >= self.WARNING_FRAMES:
            new_state = "WARNING"
        else:
            new_state = "NORMAL"

        self._alert_state[stable_id] = new_state

        # Emit alert event on escalation
        if new_state != "NORMAL" and (prev_state == "NORMAL" or
                                       (prev_state == "WARNING" and new_state == "CRITICAL")):
            event = AlertEvent(
                timestamp_sec=timestamp_sec,
                frame=frame_idx,
                stable_id=stable_id,
                alert_level=new_state,
                trigger_behaviour=behaviour,
                distress_score=distress_score,
            )
            self._alert_events.append(event)
            self._alerts_writer.writerow(event.to_dict())
            self._alerts_file.flush()
            return event

        return None

    def current_alert_state(self, stable_id: int) -> str:
        """Query current alert level for a cow: NORMAL / WARNING / CRITICAL."""
        return self._alert_state.get(stable_id, "NORMAL")

    def finalise(self) -> None:
        """Flush and close files, write cow_history.json."""
        if self._finalised:
            return
        self._finalised = True
        self._alerts_file.close()

        # Write cow_history.json
        history_out = {}
        for sid, entries in sorted(self._history.items()):
            history_out[f"Cow_{sid:02d}"] = {
                "stable_id": sid,
                "total_frames": len(entries),
                "duration_sec": round(
                    entries[-1].timestamp_sec - entries[0].timestamp_sec, 2
                ) if entries else 0.0,
                "first_seen_frame": entries[0].frame if entries else 0,
                "last_seen_frame":  entries[-1].frame if entries else 0,
                "dominant_behaviour": self._dominant_behaviour(entries),
                "max_distress_score": round(max((e.distress_score for e in entries), default=0.0), 4),
                "alert_count": sum(
                    1 for ev in self._alert_events if ev.stable_id == sid
                ),
                "timeline": [e.to_dict() for e in entries],
            }

        history_path = os.path.join(self.output_dir, "cow_history.json")
        with open(history_path, "w") as f:
            json.dump(history_out, f, indent=2)

        print(f"[BehaviourLogger] Saved cow_history.json ({len(history_out)} cows)")
        print(f"[BehaviourLogger] Saved alerts.csv ({len(self._alert_events)} events)")

    def generate_timeline_graphs(self, top_n: int = 8) -> List[str]:
        """
        Generate per-cow distress timeline matplotlib plots.
        Returns list of saved PNG paths.
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
        except ImportError:
            print("[BehaviourLogger] matplotlib not available — skipping graphs")
            return []

        if not self._history:
            return []

        graphs_dir = os.path.join(self.output_dir, "timeline_graphs")
        os.makedirs(graphs_dir, exist_ok=True)
        saved = []

        # Sort by total duration seen (most tracked cow first)
        sorted_ids = sorted(
            self._history.keys(),
            key=lambda sid: len(self._history[sid]),
            reverse=True
        )[:top_n]

        for sid in sorted_ids:
            entries = self._history[sid]
            if len(entries) < 2:
                continue

            times      = [e.timestamp_sec for e in entries]
            distress   = [e.distress_score for e in entries]
            behaviours = [e.behaviour for e in entries]
            flags      = [e.anomaly_flag for e in entries]

            # ── Figure layout ─────────────────────────────────────────────
            fig, (ax1, ax2) = plt.subplots(
                2, 1, figsize=(14, 6),
                gridspec_kw={"height_ratios": [3, 1]},
                sharex=True
            )
            fig.patch.set_facecolor("#0f0f1a")
            for ax in (ax1, ax2):
                ax.set_facecolor("#15152a")
                ax.tick_params(colors="#aaaacc", labelsize=9)
                for spine in ax.spines.values():
                    spine.set_edgecolor("#333355")

            # ── Top panel: distress score ─────────────────────────
            ax1.fill_between(times, 0, distress, color="#e05050", alpha=0.25, label="Distress score")
            ax1.plot(times, distress, color="#e05050", linewidth=1.5)

            # Alert threshold lines
            ax1.axhline(0.85, color="#ff4444", linestyle=":", linewidth=1, alpha=0.7, label="CRITICAL threshold")
            ax1.axhline(0.65, color="#ffaa00", linestyle=":", linewidth=1, alpha=0.7, label="WARNING threshold")

            # Shade CRITICAL regions
            in_critical = False
            crit_start = None
            for t, d in zip(times, distress):
                if d >= 0.85 and not in_critical:
                    in_critical = True
                    crit_start = t
                elif d < 0.85 and in_critical:
                    ax1.axvspan(crit_start, t, color="#ff2222", alpha=0.12)
                    in_critical = False
            if in_critical and crit_start is not None:
                ax1.axvspan(crit_start, times[-1], color="#ff2222", alpha=0.12)

            # Alert event markers
            cow_alerts = [ev for ev in self._alert_events if ev.stable_id == sid]
            for ev in cow_alerts:
                color = "#ff4444" if ev.alert_level == "CRITICAL" else "#ffaa00"
                ax1.axvline(ev.timestamp_sec, color=color, linewidth=2, alpha=0.8)
                ax1.text(
                    ev.timestamp_sec, 0.97, f"⚠ {ev.alert_level}",
                    transform=ax1.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.5, color=color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#15152a", ec=color, alpha=0.8)
                )

            ax1.set_ylim(0, 1.05)
            ax1.set_ylabel("Score", color="#aaaacc", fontsize=10)
            ax1.legend(loc="upper left", fontsize=8, framealpha=0.3,
                       facecolor="#15152a", edgecolor="#333355", labelcolor="#ccccee")
            ax1.set_title(
                f"Cow_{sid:02d} — Distress & Risk Timeline",
                color="#e0e0ff", fontsize=13, fontweight="bold", pad=10
            )

            # ── Bottom panel: behaviour bar ───────────────────────────────
            BEH_COLORS = {
                "drinking_water": "#ff8c00",
                "foraging":       "#3cb371",
                "lying_down":     "#4169e1",
                "rumination":     "#ba55d3",
                "stand":          "#ffd700",
                "distress":       "#ff4444",
                "unknown":        "#666688",
            }

            unique_beh = list(dict.fromkeys(behaviours))
            beh_to_idx = {b: i for i, b in enumerate(unique_beh)}

            prev_t = times[0]
            for i in range(len(times) - 1):
                beh = behaviours[i]
                ax2.barh(
                    0,
                    width=times[i+1] - times[i],
                    left=times[i],
                    color=BEH_COLORS.get(beh, "#666688"),
                    height=0.6,
                    edgecolor="none",
                )
            # Last segment
            if len(times) > 1:
                ax2.barh(0, width=0.1, left=times[-1],
                         color=BEH_COLORS.get(behaviours[-1], "#666688"), height=0.6)

            ax2.set_yticks([])
            ax2.set_ylabel("Behaviour", color="#aaaacc", fontsize=9)

            # Legend for behaviours
            patches = [
                mpatches.Patch(color=BEH_COLORS.get(b, "#666688"), label=b)
                for b in unique_beh
            ]
            ax2.legend(handles=patches, loc="upper left", fontsize=7.5,
                       ncol=min(6, len(patches)), framealpha=0.3,
                       facecolor="#15152a", edgecolor="#333355", labelcolor="#ccccee")

            # X axis: time labels
            ax2.set_xlabel("Time in video (seconds)", color="#aaaacc", fontsize=10)

            # Format x ticks as MM:SS
            def fmt_sec(x, _):
                m, s = divmod(int(x), 60)
                return f"{m}:{s:02d}"
            import matplotlib.ticker as ticker
            ax2.xaxis.set_major_formatter(ticker.FuncFormatter(fmt_sec))

            plt.tight_layout()

            out_path = os.path.join(graphs_dir, f"cow_{sid:02d}_timeline.png")
            plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
            plt.close(fig)
            saved.append(out_path)
            print(f"[BehaviourLogger] Timeline graph: {out_path}")

        # ── Combined overview graph (all cows) ────────────────────────────
        if len(sorted_ids) > 1:
            self._generate_overview_graph(sorted_ids, graphs_dir, saved)

        return saved

    def _generate_overview_graph(self, sorted_ids: list, graphs_dir: str, saved: list) -> None:
        """Multi-cow risk overview heatmap."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.colors as mcolors
        except ImportError:
            return

        n = len(sorted_ids)
        fig, ax = plt.subplots(figsize=(16, max(4, n * 0.9)))
        fig.patch.set_facecolor("#0f0f1a")
        ax.set_facecolor("#15152a")

        # Find global time range
        all_times = [e.timestamp_sec for entries in self._history.values() for e in entries]
        t_min, t_max = min(all_times), max(all_times)
        n_bins = 200

        cmap = plt.cm.RdYlGn_r  # green=normal, red=distress

        for row_idx, sid in enumerate(sorted_ids):
            entries = self._history[sid]
            if not entries:
                continue

            # Bin distress scores into time buckets
            bins = np.zeros(n_bins)
            counts = np.zeros(n_bins)
            for e in entries:
                t_norm = (e.timestamp_sec - t_min) / max(1, t_max - t_min)
                b = min(n_bins - 1, int(t_norm * n_bins))
                score = e.distress_score
                bins[b] += score
                counts[b] += 1

            with np.errstate(invalid="ignore"):
                avg = np.where(counts > 0, bins / counts, 0)

            for b in range(n_bins):
                color = cmap(avg[b])
                ax.barh(
                    row_idx, width=1.0, left=b,
                    color=color, height=0.85, edgecolor="none"
                )

        ax.set_yticks(range(n))
        ax.set_yticklabels([f"Cow_{sid:02d}" for sid in sorted_ids],
                            color="#ccccee", fontsize=9)
        ax.set_xlabel("Time (relative, binned)", color="#aaaacc", fontsize=10)
        ax.set_title("BovineGuard — Risk Overview Heatmap (All Cows)",
                     color="#e0e0ff", fontsize=13, fontweight="bold")
        ax.tick_params(colors="#aaaacc")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

        # Colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, orientation="vertical", fraction=0.02)
        cbar.set_label("Risk Score", color="#aaaacc", fontsize=9)
        cbar.ax.tick_params(colors="#aaaacc")

        plt.tight_layout()
        out_path = os.path.join(graphs_dir, "overview_heatmap.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
        plt.close(fig)
        saved.append(out_path)
        print(f"[BehaviourLogger] Overview heatmap: {out_path}")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _dominant_behaviour(self, entries: List[CowTimelineEntry]) -> str:
        counts: Dict[str, int] = defaultdict(int)
        for e in entries:
            counts[e.behaviour] += 1
        return max(counts, key=counts.get, default="unknown")

    def __repr__(self) -> str:
        return (
            f"BehaviourLogger(cows={len(self._history)}, "
            f"frames={self._total_frames_seen}, "
            f"alerts={len(self._alert_events)})"
        )
