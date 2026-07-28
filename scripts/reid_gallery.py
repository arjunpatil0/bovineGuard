"""
Identity recovery gallery for BovineGuard.

Key improvements over previous version
---------------------------------------
1. Two-stage recency matching
   - Stage 1: standard threshold against all inactive entries.
   - Stage 2: lower "recency" threshold for entries lost within recency_frames
     (≈ 2–3 s).  A cow that vanished 1–2 s ago is almost certainly the same
     animal; we should accept weaker embedding matches for it.

2. Per-frame stale raw_to_stable cleanup
   Old raw_track_id→stable_id mappings are pruned each frame so "ghost" tracks
   from ByteTrack's Kalman buffer do not keep entries erroneously marked active.

3. EMA update guards
   The stored embedding is only updated when det_conf is high AND the new
   embedding is self-consistent (prevents partial-occlusion crop corruption).

4. Verbose match logging
   Set verbose_match=True to see the top-3 candidates + scores on every
   failed match, making threshold tuning data-driven.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from reid_model import cosine_similarity


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class GalleryEntry:
    stable_id:       int
    embedding:       np.ndarray
    last_seen_frame: int
    active:          bool            = True
    raw_track_id:    Optional[int]   = None
    hit_count:       int             = 1
    last_bbox:       Optional[Tuple] = None   # (x1,y1,x2,y2) at last seen frame
    behavior_history: Deque[Tuple[str, float]] = field(
        default_factory=lambda: deque(maxlen=20)
    )


@dataclass
class AssignmentResult:
    stable_id:   int
    is_recovered: bool
    similarity:  float
    created_new: bool


# ── Gallery ───────────────────────────────────────────────────────────────────

@dataclass
class ReIDGallery:
    # ── Core thresholds ────────────────────────────────────────────────────────
    # Primary threshold for matching against any inactive entry.
    # Lowered to 0.45 for crowded herds where embedding quality is lower
    # due to occlusion or poor lighting at frame edges.
    similarity_threshold: float = 0.45

    # Recency threshold: used when the entry was lost within recency_frames.
    # A cow that disappeared 1–3 s ago is almost certainly the same animal;
    # accept a weaker embedding match rather than creating a new identity.
    recency_threshold: float = 0.30

    # Source-frame window considered "recent" (≈ 5 s at 30 fps).
    # Widened from 110 to 150 to cover larger herds where cows may be
    # obscured by others for longer periods.
    recency_frames: int = 150

    # ── EMA & TTL ──────────────────────────────────────────────────────────────
    ema_alpha:   float = 0.20    # lower → gallery stays more stable under occlusion
    ttl_seconds: float = 30.0   # 30 s — enough for dense-herd occlusions
    fps:         float = 30.0

    # ── EMA update guards ──────────────────────────────────────────────────────
    # Only apply EMA when the detection is confident AND the new embedding
    # is still self-consistent with the stored identity.  Prevents partially-
    # occluded crops from corrupting the gallery.
    min_update_det_conf:  float = 0.40
    min_self_sim_for_ema: float = 0.28

    # ── BCIR params ────────────────────────────────────────────────────────────
    bcir_enabled:        bool  = True
    bcir_ambiguous_low:  float = 0.50   # wider ambiguous band
    bcir_ambiguous_high: float = 0.80
    bcir_match_boost:    float = 1.03
    # Mismatch penalty softened: a freshly re-emerged cow often shows a
    # transient behaviour; don't punish it too hard.
    bcir_mismatch_penalty: float = 0.94
    bcir_min_conf:       float  = 0.45

    # ── Diagnostics ────────────────────────────────────────────────────────────
    # Print top-3 candidates on every failed match so threshold can be tuned
    # from real similarity numbers.
    verbose_match: bool = False

    # Spatial edge-proximity bonus — helps re-link cows that exit and re-enter at the same edge.
    frame_w:    int   = 1920
    frame_h:    int   = 1080
    edge_margin: int  = 150    # wider margin for large herds where cows cluster at edges
    edge_bonus: float = 0.18   # larger bonus to strongly prefer same-edge matches

    # ── Internal state ─────────────────────────────────────────────────────────
    entries:        Dict[int, GalleryEntry] = field(default_factory=dict)
    raw_to_stable:  Dict[int, int]          = field(default_factory=dict)
    next_stable_id: int                     = 1

    # ── Helpers ───────────────────────────────────────────────────────────────

    def ttl_frames(self) -> int:
        return max(1, int(self.ttl_seconds * self.fps))

    def _l2(self, v: np.ndarray) -> np.ndarray:
        return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)

    def _evict_stale(self, frame_idx: int) -> None:
        ttl = self.ttl_frames()
        keep: Dict[int, GalleryEntry] = {
            sid: ent for sid, ent in self.entries.items()
            if frame_idx - ent.last_seen_frame <= ttl
        }
        self.entries = keep
        valid_sids = set(self.entries.keys())
        self.raw_to_stable = {
            rid: sid for rid, sid in self.raw_to_stable.items()
            if sid in valid_sids
        }

    def _prune_stale_raw_ids(self, active_raw_ids: Set[int]) -> None:
        """
        Remove raw_to_stable entries whose raw_track_id is no longer visible.
        This prevents ByteTrack Kalman-ghost tracks from keeping gallery entries
        erroneously marked active after the track is truly dropped.
        The gallery ENTRY (with its embedding) is preserved; only the stale
        raw_track_id → stable_id pointer is cleared.
        """
        stale_rids = [rid for rid in self.raw_to_stable if rid not in active_raw_ids]
        for rid in stale_rids:
            del self.raw_to_stable[rid]

    def _mark_active(self, active_stable_ids: Set[int]) -> None:
        for sid, ent in self.entries.items():
            ent.active = sid in active_stable_ids

    def _dominant_behavior(self, ent: GalleryEntry) -> Optional[str]:
        if not ent.behavior_history:
            return None
        scores: Dict[str, float] = {}
        for b, c in ent.behavior_history:
            scores[b] = scores.get(b, 0.0) + float(c)
        return max(scores.items(), key=lambda x: x[1])[0]

    def _behavior_prior(self, ent: GalleryEntry,
                        curr_behavior: Optional[str], curr_conf: float) -> float:
        if not self.bcir_enabled:
            return 1.0
        if curr_behavior is None or curr_conf < self.bcir_min_conf:
            return 1.0
        dom = self._dominant_behavior(ent)
        if dom is None:
            return 1.0
        return self.bcir_match_boost if curr_behavior == dom else self.bcir_mismatch_penalty

    def _edge_zone(self, bbox: Optional[Tuple]) -> Optional[str]:
        """Return which frame edge the bbox is near, or None."""
        if bbox is None:
            return None
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if cx < self.edge_margin:                 return "left"
        if cx > self.frame_w - self.edge_margin:  return "right"
        if cy < self.edge_margin:                 return "top"
        if cy > self.frame_h - self.edge_margin:  return "bottom"
        return None

    def _score_candidates(
        self,
        emb:           np.ndarray,
        forbid:        Set[int],
        frame_idx:     int,
        curr_behavior: Optional[str],
        curr_conf:     float,
        new_bbox:      Optional[Tuple] = None,
    ) -> List[Tuple[int, float, bool]]:
        """
        Score all inactive, non-forbidden gallery entries.
        Returns list of (stable_id, adjusted_score, is_recent).
        """
        new_edge = self._edge_zone(new_bbox)
        results  = []
        for sid, ent in self.entries.items():
            if ent.active or sid in forbid:
                continue
            base_sim = cosine_similarity(emb, ent.embedding)
            score    = base_sim
            if self.bcir_ambiguous_low <= base_sim <= self.bcir_ambiguous_high:
                score = base_sim * self._behavior_prior(ent, curr_behavior, curr_conf)
            # Edge-proximity bonus: same-edge exit/re-entry
            if new_edge is not None and self._edge_zone(ent.last_bbox) == new_edge:
                score = min(1.0, score + self.edge_bonus)
            is_recent = (frame_idx - ent.last_seen_frame) <= self.recency_frames
            results.append((sid, score, is_recent))
        return results

    def _update_entry(
        self,
        sid:          int,
        emb:          np.ndarray,
        frame_idx:    int,
        raw_track_id: int,
        curr_behavior: Optional[str],
        curr_conf:    float,
        det_conf:     float = 1.0,
        bbox:         Optional[Tuple] = None,
    ) -> None:
        ent = self.entries[sid]
        self_sim = cosine_similarity(emb, ent.embedding)
        if det_conf >= self.min_update_det_conf and self_sim >= self.min_self_sim_for_ema:
            ent.embedding = self._l2(
                (1.0 - self.ema_alpha) * ent.embedding + self.ema_alpha * emb
            )
        ent.last_seen_frame = frame_idx
        ent.active          = True
        ent.raw_track_id    = raw_track_id
        ent.hit_count      += 1
        if bbox is not None:
            ent.last_bbox = bbox
        if curr_behavior is not None:
            ent.behavior_history.append((curr_behavior, float(curr_conf)))

    def _create_entry(
        self,
        emb:          np.ndarray,
        frame_idx:    int,
        raw_track_id: int,
        curr_behavior: Optional[str],
        curr_conf:    float,
        bbox:         Optional[Tuple] = None,
    ) -> int:
        sid = self.next_stable_id
        self.next_stable_id += 1
        ent = GalleryEntry(
            stable_id=sid,
            embedding=self._l2(emb),
            last_seen_frame=frame_idx,
            active=True,
            raw_track_id=raw_track_id,
            hit_count=1,
            last_bbox=bbox,
        )
        if curr_behavior is not None:
            ent.behavior_history.append((curr_behavior, float(curr_conf)))
        self.entries[sid] = ent
        return sid

    # ── Main assignment ───────────────────────────────────────────────────────

    def assign_batch(self, frame_idx: int, tracks: List[dict]) -> List[AssignmentResult]:
        """
        Assign stable identities to a batch of detected tracks.

        Required keys per track:
          raw_track_id: int
          embedding:    np.ndarray

        Optional keys:
          curr_behavior:      str
          curr_behavior_conf: float
          det_conf:           float
        """
        self._evict_stale(frame_idx)

        # Build active raw-id set from current frame tracks.
        active_raw_ids: Set[int] = {int(trk["raw_track_id"]) for trk in tracks}

        # Prune stale raw_to_stable pointers so ghost tracks don't keep
        # gallery entries erroneously active.
        self._prune_stale_raw_ids(active_raw_ids)

        # Mark each gallery entry active/inactive based on pruned raw_to_stable.
        active_sids: Set[int] = set()
        for trk in tracks:
            rid = int(trk["raw_track_id"])
            if rid in self.raw_to_stable:
                active_sids.add(self.raw_to_stable[rid])
        self._mark_active(active_sids)

        results:         List[AssignmentResult] = []
        newly_used_sids: Set[int]               = set()

        for trk in tracks:
            rid           = int(trk["raw_track_id"])
            emb           = self._l2(np.asarray(trk["embedding"], dtype=np.float32))
            curr_behavior = trk.get("curr_behavior")
            curr_conf     = float(trk.get("curr_behavior_conf", 0.0))
            det_conf      = float(trk.get("det_conf",           1.0))

            # ── Fast path: known raw_track_id ────────────────────────────────
            if rid in self.raw_to_stable and self.raw_to_stable[rid] in self.entries:
                sid = self.raw_to_stable[rid]
                self._update_entry(sid, emb, frame_idx, rid,
                                   curr_behavior, curr_conf, det_conf,
                                   bbox=trk.get("bbox"))
                newly_used_sids.add(sid)
                results.append(AssignmentResult(
                    sid, is_recovered=False, similarity=1.0, created_new=False
                ))
                continue

            # ── Two-stage recovery matching ───────────────────────────────────
            candidates = self._score_candidates(
                emb, forbid=newly_used_sids,
                frame_idx=frame_idx,
                curr_behavior=curr_behavior, curr_conf=curr_conf,
                new_bbox=trk.get("bbox"),
            )

            # Stage 1: standard threshold — any inactive entry
            best_std = max(
                (c for c in candidates),
                key=lambda c: c[1], default=None
            )

            # Stage 2: recency threshold — recently-lost entries only
            best_rec = max(
                (c for c in candidates if c[2]),  # is_recent flag
                key=lambda c: c[1], default=None
            )

            matched_sid  = None
            matched_score = -1.0

            if best_std is not None and best_std[1] >= self.similarity_threshold:
                matched_sid, matched_score, _ = best_std
            elif best_rec is not None and best_rec[1] >= self.recency_threshold:
                # Accept the lower-confidence match for recently-lost identity
                matched_sid, matched_score, _ = best_rec

            if matched_sid is not None:
                self.raw_to_stable[rid] = matched_sid
                self._update_entry(matched_sid, emb, frame_idx, rid,
                                   curr_behavior, curr_conf, det_conf,
                                   bbox=trk.get("bbox"))
                newly_used_sids.add(matched_sid)
                results.append(AssignmentResult(
                    matched_sid, is_recovered=True,
                    similarity=matched_score, created_new=False
                ))
                continue

            # ── No match — create new stable identity ─────────────────────────
            if self.verbose_match and candidates:
                top3    = sorted(candidates, key=lambda c: c[1], reverse=True)[:3]
                top_str = "  ".join(
                    f"sid={s} sim={v:.3f}{'(recent)' if r else ''}"
                    for s, v, r in top3
                )
                best_score_any = top3[0][1] if top3 else -1.0
                print(
                    f"[ReIDGallery] frame={frame_idx} raw_tid={rid}  NO MATCH "
                    f"(std_thresh={self.similarity_threshold:.2f} "
                    f"rec_thresh={self.recency_threshold:.2f})  "
                    f"top: {top_str}  best={best_score_any:.3f}"
                )

            sid_new = self._create_entry(emb, frame_idx, rid, curr_behavior, curr_conf,
                                         bbox=trk.get("bbox"))
            self.raw_to_stable[rid] = sid_new
            newly_used_sids.add(sid_new)
            last_score = best_std[1] if best_std else -1.0
            results.append(AssignmentResult(
                sid_new, is_recovered=False,
                similarity=last_score, created_new=True
            ))

        return results
