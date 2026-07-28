"""
BovineGuard Pipeline Engine
============================
A stateful, frame-by-frame inference engine designed for live Streamlit streaming.

All tracking state (YOLO tracker, ReID gallery, behaviour cache, smoothed boxes,
distress cache, velocity vectors) is preserved inside the engine between frames.

Usage:
    engine = PipelineEngine.from_config(config)

    cap = cv2.VideoCapture(video_path)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        result = engine.process_frame(frame)
        # result.annotated_frame  — numpy BGR frame ready to display
        # result.cows             — list of per-cow dicts
        # result.alerts           — any new alert events this frame
        # result.fps              — running processing FPS
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

from behaviour_logger import BehaviourLogger
from reid_gallery import ReIDGallery
from reid_model import ReIDEmbedder

# ── Constants ─────────────────────────────────────────────────────────────────
COCO_COW_CLASS_ID = 19
TRACKER_YAML = os.path.join(os.path.dirname(__file__), "bytetrack_bovineguard.yaml")


# ── Config dataclass ──────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    yolo_weights:        str   = "yolov8m.pt"
    yolo_imgsz:          int   = 1280
    reid_checkpoint:     str   = ""
    behaviour_model:     str   = "outputs_efficientnet/phase2_best.keras"
    class_names_path:    str   = "outputs_efficientnet/class_names.json"
    distress_model:      str   = "models/distress_binary_best.keras"
    tracker_config:      str   = TRACKER_YAML
    img_size:            int   = 224
    det_conf:            float = 0.35
    det_iou:             float = 0.50
    behaviour_stride:    int   = 10
    min_track_frames:    int   = 3
    box_smooth_alpha:    float = 0.82
    teleport_threshold:  int   = 180
    sim_thresh:          float = 0.45
    recency_thresh:      float = 0.30
    recency_frames:      int   = 150
    ema_alpha:           float = 0.20
    ttl_seconds:         float = 30.0
    log_dir:             str   = "outputs/live_run"


# ── Per-frame result ──────────────────────────────────────────────────────────

@dataclass
class CowInfo:
    stable_id:      int
    bbox:           Tuple[int, int, int, int]
    behaviour:      str
    behaviour_conf: float
    distress_score: float
    det_conf:       float
    is_recovered:   bool


@dataclass
class FrameResult:
    annotated_frame: np.ndarray
    frame_idx:       int
    cows:            List[CowInfo]     = field(default_factory=list)
    alerts:          list              = field(default_factory=list)
    fps:             float             = 0.0
    recovery_events: int               = 0


# ── Helper functions ──────────────────────────────────────────────────────────

def _color_for_id(stable_id: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(stable_id + 2026)
    c = rng.integers(70, 255, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def _safe_crop(frame: np.ndarray, box: np.ndarray):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box.astype(int).tolist()
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8), (x1, y1, x2, y2)
    return frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def _preprocess_crop(crop_bgr: np.ndarray, img_size: int) -> np.ndarray:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return rgb.astype(np.float32)


def _box_iou(a, b) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def _containment(a, b) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area_b


def _merge_boxes(xyxy, confs, tids, iou_thresh=0.30, contain_thresh=0.55):
    if len(xyxy) == 0:
        return xyxy, confs, tids
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    order = np.argsort(-areas)
    xyxy, confs, tids = xyxy[order], confs[order], tids[order]
    keep = np.ones(len(xyxy), dtype=bool)
    for i in range(len(xyxy)):
        if not keep[i]: continue
        for j in range(i + 1, len(xyxy)):
            if not keep[j]: continue
            if _box_iou(xyxy[i], xyxy[j]) >= iou_thresh or _containment(xyxy[i], xyxy[j]) >= contain_thresh:
                xyxy[i, 0] = min(xyxy[i, 0], xyxy[j, 0])
                xyxy[i, 1] = min(xyxy[i, 1], xyxy[j, 1])
                xyxy[i, 2] = max(xyxy[i, 2], xyxy[j, 2])
                xyxy[i, 3] = max(xyxy[i, 3], xyxy[j, 3])
                if confs[j] > confs[i]:
                    confs[i] = confs[j]; tids[i] = tids[j]
                keep[j] = False
    return xyxy[keep], confs[keep], tids[keep]


def _smooth_bbox(prev_box, curr_box, alpha, velocity=None):
    p   = np.asarray(prev_box, dtype=np.float32)
    c   = np.asarray(curr_box, dtype=np.float32)
    vel = velocity if velocity is not None else np.zeros(4, dtype=np.float32)
    predicted = p + vel
    blended   = alpha * predicted + (1.0 - alpha) * c
    new_vel   = 0.5 * vel + 0.5 * (blended - p)
    return tuple(blended.astype(int).tolist()), new_vel


def _is_teleport(prev_box, curr_box, threshold) -> bool:
    cx_p = (prev_box[0] + prev_box[2]) / 2.0
    cy_p = (prev_box[1] + prev_box[3]) / 2.0
    cx_c = (curr_box[0] + curr_box[2]) / 2.0
    cy_c = (curr_box[1] + curr_box[3]) / 2.0
    return ((cx_c - cx_p)**2 + (cy_c - cy_p)**2) ** 0.5 > threshold


def _draw_frame(frame, cows, frame_idx, recovery_events):
    """Draw clean bounding boxes + compact label on annotated frame."""
    vis = frame.copy()
    for cow in cows:
        x1, y1, x2, y2 = cow.bbox
        ds = cow.distress_score
        color = _color_for_id(cow.stable_id)
        if ds >= 0.85:
            box_color = (0, 0, 220)        # red
        elif ds >= 0.65:
            box_color = (0, 165, 255)      # amber
        else:
            box_color = color              # unique per-cow

        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)

        recov_tag = " R" if cow.is_recovered else ""
        risk_tag  = "CRITICAL" if ds >= 0.85 else "WARN" if ds >= 0.65 else "OK"
        tag = f"#{cow.stable_id}{recov_tag} {risk_tag} {ds:.2f} {cow.behaviour[:3].upper()}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        fs, th = 0.42, 1
        (tw, th_px), _ = cv2.getTextSize(tag, font, fs, th)
        pad = 3
        lh  = th_px + 2 * pad
        bx0 = max(0, min(x1, vis.shape[1] - tw - 2 * pad - 2))
        by0 = y1 - lh if y1 - lh >= 0 else y1 + 2
        bx1 = min(vis.shape[1] - 1, bx0 + tw + 2 * pad)
        by1 = min(vis.shape[0] - 1, by0 + lh)
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), (15, 15, 15), -1)
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), box_color, 1)
        txt_col = (80, 80, 255) if ds >= 0.85 else (0, 200, 255) if ds >= 0.65 else (200, 230, 200)
        cv2.putText(vis, tag, (bx0 + pad, by0 + pad + th_px), font, fs, txt_col, th, cv2.LINE_AA)

    # Mini HUD
    cv2.rectangle(vis, (0, 0), (320, 56), (0, 0, 0), -1)
    cv2.rectangle(vis, (0, 0), (320, 56), (60, 60, 60), 1)
    cv2.putText(vis, "BovineGuard Live", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"frame={frame_idx}  cows={len(cows)}  recov={recovery_events}",
                (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
    return vis


# ── Main Engine ───────────────────────────────────────────────────────────────

class PipelineEngine:
    """
    Stateful BovineGuard engine for frame-by-frame processing.
    All state persists between calls to process_frame().
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._loaded = False

        # Per-frame state
        self._frame_idx      = 0
        self._recovery_events = 0
        self._t_start        = time.time()
        self._fps_ema        = 0.0

        # Tracking state
        self._smoothed_boxes:  Dict[int, Tuple] = {}        # sid → (box, velocity)
        self._behaviour_cache: Dict[int, dict]  = {}
        self._behaviour_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=15))
        self._distress_cache: Dict[int, float]  = {}
        self._track_frame_counts: Dict[int, int] = defaultdict(int)
        self._per_id_behaviour_counts = defaultdict(lambda: defaultdict(int))

        # Accumulated for dashboard
        self.all_alerts: list = []
        self.cow_history: Dict[int, list] = defaultdict(list)  # sid → list of distress scores

    def load_models(self):
        """Load all ML models. Call once before processing frames."""
        cfg = self.cfg

        print("[Engine] Loading YOLO...")
        self._yolo = YOLO(cfg.yolo_weights)

        print("[Engine] Loading ReID embedder...")
        self._reid = ReIDEmbedder(
            checkpoint_path=cfg.reid_checkpoint or None,
            input_size=cfg.img_size,
        )

        print("[Engine] Loading behaviour model...")
        self._behaviour_model = tf.keras.models.load_model(cfg.behaviour_model)
        self._class_names = json.load(open(cfg.class_names_path))

        print("[Engine] Loading distress model...")
        self._distress_model = None
        if os.path.isfile(cfg.distress_model):
            self._distress_model = tf.keras.models.load_model(cfg.distress_model)

        print("[Engine] Initialising ReID gallery...")
        self._gallery = ReIDGallery(
            similarity_threshold=cfg.sim_thresh,
            recency_threshold=cfg.recency_thresh,
            recency_frames=cfg.recency_frames,
            ema_alpha=cfg.ema_alpha,
            ttl_seconds=cfg.ttl_seconds,
        )

        print("[Engine] Initialising behaviour logger...")
        os.makedirs(cfg.log_dir, exist_ok=True)
        self._logger = BehaviourLogger(output_dir=cfg.log_dir)

        self._loaded = True
        print("[Engine] Ready.")

    def reset(self):
        """Reset all tracking state (call when starting a new video)."""
        self._frame_idx       = 0
        self._recovery_events = 0
        self._t_start         = time.time()
        self._fps_ema         = 0.0
        self._smoothed_boxes  = {}
        self._behaviour_cache = {}
        self._behaviour_history = defaultdict(lambda: deque(maxlen=15))
        self._distress_cache  = {}
        self._track_frame_counts = defaultdict(int)
        self._per_id_behaviour_counts = defaultdict(lambda: defaultdict(int))
        self.all_alerts = []
        self.cow_history = defaultdict(list)

        # Re-initialise gallery and logger for the new video
        self._gallery = ReIDGallery(
            similarity_threshold=self.cfg.sim_thresh,
            recency_threshold=self.cfg.recency_thresh,
            recency_frames=self.cfg.recency_frames,
            ema_alpha=self.cfg.ema_alpha,
            ttl_seconds=self.cfg.ttl_seconds,
        )
        os.makedirs(self.cfg.log_dir, exist_ok=True)
        self._logger = BehaviourLogger(output_dir=self.cfg.log_dir)

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """Process one BGR video frame. Returns FrameResult with annotated frame + metadata."""
        assert self._loaded, "Call load_models() first"

        t0 = time.time()
        self._frame_idx += 1
        frame_idx = self._frame_idx
        cfg = self.cfg

        # ── 1. YOLO track ──────────────────────────────────────────────────────
        result = self._yolo.track(
            source=frame,
            conf=cfg.det_conf,
            iou=cfg.det_iou,
            imgsz=cfg.yolo_imgsz,
            classes=[COCO_COW_CLASS_ID],
            tracker=cfg.tracker_config,
            persist=True,
            verbose=False,
        )[0]

        # ── 2. Extract & merge boxes ───────────────────────────────────────────
        tracks = []
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy  = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            tids  = boxes.id.cpu().numpy().astype(int)

            xyxy, confs, tids = _merge_boxes(xyxy, confs, tids)

            for box, det_conf, raw_tid in zip(xyxy, confs, tids):
                crop, bbox = _safe_crop(frame, box)
                if crop.size <= 3:
                    continue
                emb = self._reid.embed(crop)
                tracks.append({
                    "raw_track_id": int(raw_tid),
                    "embedding": emb,
                    "bbox": bbox,
                    "det_conf": float(det_conf),
                    "crop": crop,
                })

        # ── 3. Behaviour + distress inference ──────────────────────────────────
        if tracks:
            beh_batch = np.stack([_preprocess_crop(t["crop"], cfg.img_size) for t in tracks])
            beh_probs = self._behaviour_model.predict(beh_batch, verbose=0)
            for trk, probs in zip(tracks, beh_probs):
                trk["curr_behavior"]      = self._class_names[int(np.argmax(probs))]
                trk["curr_behavior_conf"] = float(np.max(probs))

            if self._distress_model is not None:
                dist_probs = self._distress_model.predict(beh_batch, verbose=0)
                for trk, dp in zip(tracks, dist_probs):
                    trk["distress_score"] = float(dp[1]) if len(dp) >= 2 else float(dp[0])
            else:
                for trk in tracks:
                    trk["distress_score"] = 0.0

        # ── 4. ReID gallery assignment ─────────────────────────────────────────
        assign_results = self._gallery.assign_batch(frame_idx=frame_idx, tracks=tracks)

        # Store crops for Grad-CAM / detail view
        self._store_crops(tracks, assign_results)

        # ── 5. Per-cow state update ────────────────────────────────────────────
        cows: List[CowInfo] = []
        frame_alerts = []

        for trk, assign in zip(tracks, assign_results):
            sid = int(assign.stable_id)

            # Behaviour majority-vote (15-frame window)
            curr_b = trk.get("curr_behavior")
            if curr_b:
                self._behaviour_history[sid].append(curr_b)
            cached = self._behaviour_cache.get(sid)
            curr_c = float(trk.get("curr_behavior_conf", 0.0))
            if self._behaviour_history[sid] and (cached is None or assign.created_new or
               (frame_idx - int(cached["last_frame"])) >= cfg.behaviour_stride):
                hist  = list(self._behaviour_history[sid])
                mode  = max(set(hist), key=hist.count)
                cached = {"behaviour": mode, "behaviour_conf": curr_c, "last_frame": frame_idx}
                self._behaviour_cache[sid] = cached
            if cached is None:
                cached = {"behaviour": "unknown", "behaviour_conf": curr_c, "last_frame": frame_idx}
                self._behaviour_cache[sid] = cached

            behaviour      = str(cached["behaviour"])
            behaviour_conf = float(cached["behaviour_conf"])
            self._per_id_behaviour_counts[sid][behaviour] += 1

            # Distress EMA
            raw_d = float(trk.get("distress_score", 0.0))
            self._distress_cache[sid] = (0.8 * self._distress_cache[sid] + 0.2 * raw_d
                                          if sid in self._distress_cache else raw_d)
            distress_score = self._distress_cache[sid]

            if assign.is_recovered:
                self._recovery_events += 1

            self._track_frame_counts[sid] += 1

            # Box smoothing with velocity + teleport guard
            curr_bbox = trk["bbox"]
            if sid in self._smoothed_boxes:
                prev_box, prev_vel = self._smoothed_boxes[sid]
                if _is_teleport(prev_box, curr_bbox, cfg.teleport_threshold):
                    extrap = tuple((np.asarray(prev_box, np.float32) + prev_vel).astype(int).tolist())
                    self._smoothed_boxes[sid] = (extrap, prev_vel * 0.85)
                    draw_bbox = extrap
                else:
                    draw_bbox, new_vel = _smooth_bbox(prev_box, curr_bbox, cfg.box_smooth_alpha, prev_vel)
                    self._smoothed_boxes[sid] = (draw_bbox, new_vel)
            else:
                draw_bbox = curr_bbox
                self._smoothed_boxes[sid] = (curr_bbox, np.zeros(4, np.float32))

            # Skip ghost tracks
            if self._track_frame_counts[sid] < cfg.min_track_frames:
                continue

            # Behaviour logger + alert detection
            anomaly_flag = "NORMAL"
            counts = self._per_id_behaviour_counts[sid]
            total  = max(1, sum(counts.values()))
            if total >= 300 and (counts.get("stand", 0) / total) >= 0.70 and (counts.get("rumination", 0) / total) <= 0.10:
                anomaly_flag = "ANOMALY"

            alert_ev = self._logger.update(
                frame_idx=frame_idx,
                timestamp_sec=frame_idx / 30.0,
                stable_id=sid,
                behaviour=behaviour,
                behaviour_conf=behaviour_conf,
                distress_score=distress_score,
                anomaly_flag=anomaly_flag,
            )
            if alert_ev:
                alert_dict = alert_ev.to_dict()
                self.all_alerts.append(alert_dict)
                frame_alerts.append(alert_dict)

            # Accumulate history for charts
            self.cow_history[sid].append({
                "frame":         frame_idx,
                "distress_score": round(distress_score, 4),
                "behaviour":     behaviour,
            })

            cows.append(CowInfo(
                stable_id=sid,
                bbox=draw_bbox,
                behaviour=behaviour,
                behaviour_conf=behaviour_conf,
                distress_score=distress_score,
                det_conf=float(trk["det_conf"]),
                is_recovered=assign.is_recovered,
            ))

        # ── 6. Draw annotated frame ────────────────────────────────────────────
        annotated = _draw_frame(frame, cows, frame_idx, self._recovery_events)

        # ── 7. FPS ─────────────────────────────────────────────────────────────
        elapsed = time.time() - t0
        instant_fps = 1.0 / max(elapsed, 1e-6)
        self._fps_ema = 0.9 * self._fps_ema + 0.1 * instant_fps if self._fps_ema else instant_fps

        return FrameResult(
            annotated_frame=annotated,
            frame_idx=frame_idx,
            cows=cows,
            alerts=frame_alerts,
            fps=round(self._fps_ema, 1),
            recovery_events=self._recovery_events,
        )

    def finalise(self):
        """Flush logs and generate timeline graphs. Call after all frames processed."""
        try:
            self._logger.finalise()
            self._logger.generate_timeline_graphs()
        except Exception as e:
            print(f"[Engine] finalise warning: {e}")

    # ── Explainability (Input-Gradient Saliency) ──────────────────────────────
    # Uses vanilla gradient of the predicted class w.r.t. the input image.
    # This is equivalent to Grad-CAM but works on ANY Keras model regardless
    # of architecture (EfficientNet, ResNet, custom) — no layer name lookup needed.

    def generate_gradcam_overlay(
        self,
        crop_bgr: np.ndarray,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Integrated Gradients explainability overlay.

        Why Integrated Gradients (not vanilla/guided gradients):
          - Vanilla gradients on EfficientNet produce PADDING ARTIFACTS — the
            convolution border pixels accumulate large gradient magnitudes that
            have nothing to do with the semantics of the image, causing the
            "always top-left red blob" bug.
          - Integrated Gradients is provably attribution-complete: it measures
            how much each pixel contributed to the prediction COMPARED TO a
            black (zero) baseline, by integrating gradients along the linear
            path from baseline → input.
          - This naturally highlights the body part most diagnostic for the
            predicted behaviour, e.g.:
              grazing    → head / nose pointing toward ground
              walking    → legs / hooves
              ruminating → jaw / neck area
              distress   → abnormal posture / hunched body

        Algorithm:
          1. Interpolate 20 images from black → actual crop
          2. Run one batched forward+backward pass for all 20
          3. Average gradients (trapezoidal rule)
          4. Multiply by (input - baseline) — "how much each pixel moved"
          5. Sum absolute values across RGB → single importance map
          6. Normalise, blur, JET-colourise, alpha-blend

        Falls back to raw crop on any error.
        """
        try:
            model   = self._behaviour_model
            img     = _preprocess_crop(crop_bgr, self.cfg.img_size)   # float32, [0,255], (H,W,3)
            baseline= np.zeros_like(img)                               # black image

            # Get predicted class from the actual input
            inp0 = tf.cast(img[np.newaxis], tf.float32)
            preds0 = model(inp0, training=False).numpy()[0]
            if class_idx is None:
                class_idx = int(np.argmax(preds0))

            # ── Build interpolated batch ───────────────────────────────────
            n_steps = 20                                    # 20 steps is fast & accurate
            alphas  = np.linspace(0.0, 1.0, n_steps + 1)   # (21,)
            interp  = np.stack(
                [baseline + a * (img - baseline) for a in alphas],
                axis=0,
            ).astype(np.float32)                            # (21, H, W, 3)

            # ── One batched forward + gradient pass ────────────────────────
            interp_t = tf.cast(interp, tf.float32)
            with tf.GradientTape() as tape:
                tape.watch(interp_t)
                preds_all = model(interp_t, training=False)
                loss = preds_all[:, class_idx]

            grads = tape.gradient(loss, interp_t).numpy()   # (21, H, W, 3)

            # ── Trapezoidal integration ────────────────────────────────────
            avg_grads = (grads[:-1] + grads[1:]) / 2.0     # (20, H, W, 3)
            avg_grads = np.mean(avg_grads, axis=0)          # (H, W, 3)

            # ── Attribution = avg_grad × (input − baseline) ───────────────
            ig = avg_grads * (img - baseline)               # (H, W, 3)

            # ── Collapse to scalar importance map ──────────────────────────
            heatmap = np.sum(np.abs(ig), axis=-1)           # (H, W)

            # ── Normalise to [0, 1] ────────────────────────────────────────
            mx = heatmap.max()
            if mx > 0:
                heatmap = heatmap / mx
            else:
                # Flat attribution — nothing meaningful to show
                return crop_bgr

            # ── Gaussian smoothing to remove speckling ─────────────────────
            heatmap = cv2.GaussianBlur(heatmap.astype(np.float32), (11, 11), 0)

            # ── Resize, colourise, blend ───────────────────────────────────
            h, w    = crop_bgr.shape[:2]
            heat_u8 = np.uint8(255 * heatmap)
            heat_rs = cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_LINEAR)
            heat_cl = cv2.applyColorMap(heat_rs, cv2.COLORMAP_JET)

            # 45 % original + 55 % heatmap so colours pop clearly
            overlay = cv2.addWeighted(crop_bgr, 0.45, heat_cl, 0.55, 0)
            return overlay

        except Exception as e:
            print(f"[Engine] Integrated-Gradients error: {e}")
            import traceback; traceback.print_exc()
            return crop_bgr



    def get_last_crops(self) -> Dict[int, np.ndarray]:
        """Return the most recent crop image for each tracked cow."""
        return dict(self._last_crops) if hasattr(self, "_last_crops") else {}

    def _store_crops(self, tracks, assign_results):
        """Store most recent crop per stable ID for Grad-CAM / detail view."""
        if not hasattr(self, "_last_crops"):
            self._last_crops: Dict[int, np.ndarray] = {}
        for trk, assign in zip(tracks, assign_results):
            self._last_crops[int(assign.stable_id)] = trk.get("crop", np.zeros((1,1,3), np.uint8))



