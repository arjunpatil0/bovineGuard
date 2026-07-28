"""
Full BovineGuard pipeline (Phase 0→1→2→3→4):
YOLOv8 + ByteTrack + Re-ID + behaviour classification
+ binary distress scoring
+ YOLOv8-pose skeleton overlay + pose feature extraction
+ risk fusion engine (visual + pose + temporal)
+ persistent behaviour logging (cow_history.json, alerts.csv, timeline graphs)

Outputs:
- Annotated video with distress bar + skeleton overlay + risk scores
- CSV with raw_track_id, stable_id, distress_score, risk_score
- alerts.csv           — per-alert event log
- cow_history.json     — full per-cow distress + behaviour timeline
- timeline_graphs/     — matplotlib per-cow distress plots
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

from behaviour_logger import BehaviourLogger
from reid_gallery import ReIDGallery
from reid_model import ReIDEmbedder

COCO_COW_CLASS_ID = 19


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BovineGuard full pipeline")
    p.add_argument("--source", required=True, help="Video path")
    p.add_argument("--yolo-weights", default="yolov8m.pt",
                   help="YOLO weights (yolov8m recommended for dense herds — best accuracy/speed on Mac M-series)")
    p.add_argument("--yolo-imgsz", type=int, default=1280,
                   help="YOLO inference image size — larger catches small/distant cows (640/1280/1920)")
    p.add_argument("--reid-checkpoint", default="", help="Path to reid_best.pth (optional for now)")

    # Confidence: 0.35 is a better sweet-spot — low enough to catch most cows,
    # high enough to avoid fragment detections (partial heads, tails, shadows).
    p.add_argument("--det-conf", type=float, default=0.35)
    p.add_argument("--det-iou",  type=float, default=0.5)
    p.add_argument("--tracker-config",
                   default=os.path.join(os.path.dirname(__file__), "bytetrack_bovineguard.yaml"),
                   help="Path to tracker YAML config (default: bytetrack_bovineguard.yaml with track_buffer=90)")

    p.add_argument("--sim-thresh",    type=float, default=0.50,
                   help="Primary cosine-similarity threshold for Re-ID matching")
    p.add_argument("--recency-thresh", type=float, default=0.38,
                   help="Lower threshold for recently-lost identities (within --recency-frames)")
    p.add_argument("--recency-frames", type=int,   default=110,
                   help="Source-frame window considered 'recent' for stage-2 matching (~3 s at 35 fps)")
    p.add_argument("--ema-alpha",   type=float, default=0.25)
    p.add_argument("--ttl-seconds", type=float, default=25.0)
    p.add_argument("--verbose-match", action="store_true",
                   help="Print top-3 Re-ID candidates on every failed match (for threshold tuning)")
    p.add_argument("--min-update-det-conf",  type=float, default=0.40,
                   help="Minimum YOLO det_conf to apply EMA gallery update")
    p.add_argument("--min-self-sim-for-ema", type=float, default=0.28,
                   help="Minimum self-similarity to apply EMA gallery update (prevents occlusion corruption)")

    p.add_argument("--behaviour-model", default=os.path.expanduser("~/bovineguard/outputs_efficientnet/phase2_best.keras"))
    p.add_argument("--class-names",     default=os.path.expanduser("~/bovineguard/outputs_efficientnet/class_names.json"))
    p.add_argument("--img-size",         type=int, default=224)
    p.add_argument("--behaviour-stride", type=int, default=10)
    p.add_argument("--bcir-enabled",          type=int,   default=1)
    p.add_argument("--bcir-amb-low",          type=float, default=0.50)
    p.add_argument("--bcir-amb-high",         type=float, default=0.80)
    p.add_argument("--bcir-match-boost",      type=float, default=1.03)
    p.add_argument("--bcir-mismatch-penalty", type=float, default=0.94)
    p.add_argument("--bcir-min-conf",         type=float, default=0.45)

    # ── Phase 1: Persistent logging + distress model ──────────────────────
    p.add_argument("--distress-model",
                   default=os.path.expanduser("~/bovineguard/models/distress_binary_best.keras"),
                   help="Path to binary distress .keras model (optional — skipped if not found)")
    p.add_argument("--log-dir", default="",
                   help="Directory for cow_history.json, alerts.csv, timeline graphs. "
                        "Defaults to same dir as --save-video.")
    p.add_argument("--no-timeline-graphs", action="store_true",
                   help="Skip generating matplotlib timeline graphs at end of run")

    # Requested viz controls
    p.add_argument("--viz-behaviour-label-every", type=int, default=10)
    p.add_argument("--viz-box-smooth-alpha", type=float, default=0.82,
                   help="EMA alpha for box smoothing [0,1] — higher = smoother/slower boxes")
    p.add_argument("--teleport-threshold", type=int, default=180,
                   help="Max centroid jump (pixels) per frame before rejecting box update as a teleport/swap")
    p.add_argument("--export-fps", type=float, default=0.0, help="Output video FPS override (0 = source FPS)")
    p.add_argument("--frame-step", type=int, default=1, help="Process every Nth source frame (1=all)")

    p.add_argument("--save-video", required=True)
    p.add_argument("--save-csv",   required=True)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--display",    action="store_true")
    # Minimum consecutive frames before a track is considered valid (lowered to 3)
    p.add_argument("--min-track-frames", type=int, default=3, help="Ignore cows seen for fewer than this many processed frames (suppresses ghost detections)")
    return p.parse_args()


def color_for_id(stable_id: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(stable_id + 2026)
    c = rng.integers(70, 255, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def preprocess_behaviour_crop(crop_bgr: np.ndarray, img_size: int) -> np.ndarray:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return rgb.astype(np.float32)


def safe_crop(frame: np.ndarray, box: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box.astype(int).tolist()
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8), (x1, y1, x2, y2)
    return frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU between two boxes [x1,y1,x2,y2]."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def _containment(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of box *b* that is contained inside box *a*."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area_b


def merge_overlapping_boxes(
    xyxy: np.ndarray,
    confs: np.ndarray,
    tids: np.ndarray,
    iou_threshold: float = 0.30,
    containment_threshold: float = 0.60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Merge boxes that represent parts of the same animal.

    Two detections are merged when:
      - Their IoU exceeds *iou_threshold* (heavily overlapping), OR
      - One box is largely contained inside the other
        (e.g. a head box sitting inside a full-body box).

    On merge we keep the larger box and the higher-confidence track ID.
    This is the primary fix for the 'head + body = 2 cows' problem.
    """
    if len(xyxy) == 0:
        return xyxy, confs, tids

    # Sort descending by area so we always keep the biggest box first
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    order = np.argsort(-areas)
    xyxy  = xyxy[order]
    confs = confs[order]
    tids  = tids[order]

    keep = np.ones(len(xyxy), dtype=bool)

    for i in range(len(xyxy)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(xyxy)):
            if not keep[j]:
                continue
            iou = _box_iou(xyxy[i], xyxy[j])
            cont_j_in_i = _containment(xyxy[i], xyxy[j])  # how much of j is inside i
            if iou >= iou_threshold or cont_j_in_i >= containment_threshold:
                # Expand box i to cover both, drop box j
                xyxy[i, 0] = min(xyxy[i, 0], xyxy[j, 0])
                xyxy[i, 1] = min(xyxy[i, 1], xyxy[j, 1])
                xyxy[i, 2] = max(xyxy[i, 2], xyxy[j, 2])
                xyxy[i, 3] = max(xyxy[i, 3], xyxy[j, 3])
                # Keep the higher confidence / track ID of the pair
                if confs[j] > confs[i]:
                    confs[i] = confs[j]
                    tids[i]  = tids[j]
                keep[j] = False

    return xyxy[keep], confs[keep], tids[keep]


def draw_label_box(img: np.ndarray, x: int, y: int, lines: List[str], color: Tuple[int, int, int]) -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.55
    th = 2
    pad = 6
    line_h = 22

    text_w = 0
    for line in lines:
        (w, _), _ = cv2.getTextSize(line, font, fs, th)
        text_w = max(text_w, w)

    box_w = text_w + 2 * pad
    box_h = line_h * len(lines) + 2 * pad

    x0 = max(0, x)
    y0 = max(0, y - box_h)
    x1 = min(img.shape[1] - 1, x0 + box_w)
    y1 = min(img.shape[0] - 1, y0 + box_h)

    cv2.rectangle(img, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)

    yy = y0 + pad + 16
    for line in lines:
        cv2.putText(img, line, (x0 + pad, yy), font, fs, (255, 255, 255), th, cv2.LINE_AA)
        yy += line_h

    return y0


def anomaly_flag_for_id(counts: Dict[str, int], fps: float) -> str:
    total = max(1, sum(counts.values()))
    stand_ratio = counts.get("stand", 0) / total
    rum_ratio = counts.get("rumination", 0) / total
    if total >= int(300) and stand_ratio >= 0.70 and rum_ratio <= 0.10:
        return "ANOMALY"
    return "NORMAL"


def draw_overlay(
    frame: np.ndarray,
    rows: List[dict],
    frame_idx: int,
    recovery_events: int,
    class_names: List[str],
    show_behaviour_text: bool,
) -> np.ndarray:
    vis = frame.copy()

    for row in rows:
        x1, y1, x2, y2 = row["bbox"]
        stable_id   = row["stable_id"]
        conf        = row["det_conf"]
        behaviour   = row["behaviour"]
        recovered   = row["is_recovered"]
        distress_score = row.get("distress_score", 0.0)

        color = color_for_id(stable_id)
        if distress_score >= 0.85:
            box_color = (0, 0, 220)
        elif distress_score >= 0.65:
            box_color = (0, 175, 255)
        else:
            box_color = color

        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)

        risk_level = "CRITICAL" if distress_score >= 0.85 else "WARN" if distress_score >= 0.65 else "OK"
        recov_tag = " R" if recovered else ""
        tag = f"Cow#{stable_id}{recov_tag} {risk_level} {distress_score:.2f}"
        if show_behaviour_text:
            tag += f" {behaviour[:3].upper()}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        fs, th = 0.45, 1
        (tw, th_px), baseline = cv2.getTextSize(tag, font, fs, th)
        pad = 4
        
        lh = th_px + 2 * pad
        bx0 = max(0, min(x1, vis.shape[1] - tw - 2 * pad - 2))
        by0 = y1 - lh if y1 - lh >= 0 else y1 + 2
        bx1 = min(vis.shape[1] - 1, bx0 + tw + 2 * pad)
        by1 = min(vis.shape[0] - 1, by0 + lh)
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), (12, 12, 12), -1)
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), box_color, 1)
        txt_col = (80, 80, 255) if distress_score >= 0.85 else (0, 200, 255) if distress_score >= 0.65 else (200, 230, 200)
        cv2.putText(vis, tag, (bx0 + pad, by0 + pad + th_px),
                    font, fs, txt_col, th, cv2.LINE_AA)

    hud_w = 320
    cv2.rectangle(vis, (0, 0), (hud_w, 60), (0, 0, 0), -1)
    cv2.rectangle(vis, (0, 0), (hud_w, 60), (70, 70, 70), 1)
    cv2.putText(vis, "BovineGuard Inference Engine",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"frame={frame_idx}  cows={len(rows)}  recov={recovery_events}",
                (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1, cv2.LINE_AA)

    return vis


def smooth_bbox(
    prev_box: Tuple[int, int, int, int],
    curr_box: Tuple[int, int, int, int],
    alpha: float,
    velocity: Optional[np.ndarray] = None,
) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """
    Velocity-aware EMA box smoother.

    Instead of purely blending old and new positions, we first apply the
    stored velocity (dx, dy per frame) to predict where the box *should* be,
    then blend toward the actual new detection.  This prevents the visible
    'lag' when a fast-moving cow causes the smoothed box to trail behind,
    and also damps one-frame jumps caused by a false association.

    Returns the smoothed box AND the updated velocity vector.
    """
    p   = np.asarray(prev_box, dtype=np.float32)
    c   = np.asarray(curr_box, dtype=np.float32)
    vel = velocity if velocity is not None else np.zeros(4, dtype=np.float32)

    # Predict where the box should be via last-frame velocity
    predicted = p + vel

    # Blend prediction toward the actual detection
    blended = alpha * predicted + (1.0 - alpha) * c

    # Update velocity as EMA of (current - previous)
    new_vel = 0.5 * vel + 0.5 * (blended - p)

    return tuple(blended.astype(int).tolist()), new_vel


def centroid(box: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def is_teleport(prev_box: Tuple[int, int, int, int],
                curr_box: Tuple[int, int, int, int],
                threshold: int) -> bool:
    """
    Returns True if the centroid jumped further than *threshold* pixels
    in a single frame — which almost always means a tracker ID swap
    or a false association, not a real cow movement.
    Cows simply do not teleport; rejecting these keeps IDs stable.
    """
    cx_p, cy_p = centroid(prev_box)
    cx_c, cy_c = centroid(curr_box)
    dist = ((cx_c - cx_p) ** 2 + (cy_c - cy_p) ** 2) ** 0.5
    return dist > threshold


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.source):
        raise RuntimeError(f"Video not found: {args.source}")
    if not os.path.isfile(args.behaviour_model):
        raise RuntimeError(f"Behaviour model not found: {args.behaviour_model}")
    if not os.path.isfile(args.class_names):
        raise RuntimeError(f"Class names not found: {args.class_names}")
    if args.frame_step < 1:
        raise RuntimeError("--frame-step must be >= 1")

    class_names = json.load(open(args.class_names))
    behaviour_model = tf.keras.models.load_model(args.behaviour_model)
    yolo = YOLO(args.yolo_weights)
    reid = ReIDEmbedder(checkpoint_path=args.reid_checkpoint or None, input_size=args.img_size)

    distress_model = None
    if os.path.isfile(args.distress_model):
        print(f"[Pipeline] Loading distress model: {args.distress_model}")
        distress_model = tf.keras.models.load_model(args.distress_model)

    log_dir = args.log_dir if args.log_dir else os.path.dirname(os.path.abspath(args.save_video))
    log_run_dir = os.path.join(log_dir, "run_" + time.strftime("%Y%m%d_%H%M%S"))
    behaviour_logger = BehaviourLogger(output_dir=log_run_dir)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_fps = args.export_fps if args.export_fps and args.export_fps > 0 else src_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    gallery = ReIDGallery(
        similarity_threshold  = args.sim_thresh,
        recency_threshold     = args.recency_thresh,
        recency_frames        = args.recency_frames,
        ema_alpha             = args.ema_alpha,
        ttl_seconds           = args.ttl_seconds,
        fps                   = float(src_fps),
        frame_w               = width,
        frame_h               = height,
        min_update_det_conf   = args.min_update_det_conf,
        min_self_sim_for_ema  = args.min_self_sim_for_ema,
        verbose_match         = args.verbose_match,
        bcir_enabled          = bool(args.bcir_enabled),
        bcir_ambiguous_low    = args.bcir_amb_low,
        bcir_ambiguous_high   = args.bcir_amb_high,
        bcir_match_boost      = args.bcir_match_boost,
        bcir_mismatch_penalty = args.bcir_mismatch_penalty,
        bcir_min_conf         = args.bcir_min_conf,
    )

    os.makedirs(os.path.dirname(args.save_video) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)

    writer = cv2.VideoWriter(
        args.save_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps, (width, height)
    )

    csv_file = open(args.save_csv, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame", "raw_track_id", "stable_id", "x1", "y1", "x2", "y2",
        "det_conf", "reid_similarity", "is_recovered", "created_new",
        "behaviour", "behaviour_conf", "embedder_mode"
    ])

    per_id_behaviour_counts: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    behaviour_cache: Dict[int, dict] = {}
    behaviour_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=15))
    # smoothed_boxes stores (box, velocity_array) per stable_id
    smoothed_boxes: Dict[int, Tuple[Tuple, np.ndarray]] = {}
    distress_cache: Dict[int, float] = {}
    track_frame_counts: Dict[int, int] = defaultdict(int)

    frame_idx = 0
    processed_frames = 0
    t0 = time.time()
    recovery_events = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if (frame_idx % args.frame_step) != 0:
            continue
        processed_frames += 1

        result = yolo.track(
            source=frame,
            conf=args.det_conf,
            iou=args.det_iou,
            imgsz=args.yolo_imgsz,
            classes=[COCO_COW_CLASS_ID],
            tracker=args.tracker_config,
            persist=True,
            verbose=False,
        )[0]

        tracks_for_reid = []
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy  = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            tids  = boxes.id.cpu().numpy().astype(int)

            # ── Merge head/body split detections ───────────────────────────────
            # When a large close-up cow is detected as 2 boxes (head + body),
            # merge_overlapping_boxes collapses them into one larger box.
            xyxy, confs, tids = merge_overlapping_boxes(
                xyxy, confs, tids,
                iou_threshold=0.30,
                containment_threshold=0.55,
            )

            for box, det_conf, raw_tid in zip(xyxy, confs, tids):
                crop, bbox = safe_crop(frame, box)
                if crop.size <= 3:
                    continue
                emb = reid.embed(crop)
                tracks_for_reid.append({
                    "raw_track_id": int(raw_tid),
                    "embedding": emb,
                    "bbox": bbox,
                    "det_conf": float(det_conf),
                    "crop": crop,
                })

        if tracks_for_reid:
            beh_batch = np.stack([preprocess_behaviour_crop(t["crop"], args.img_size) for t in tracks_for_reid], axis=0)
            beh_probs = behaviour_model.predict(beh_batch, verbose=0)
            for trk, probs in zip(tracks_for_reid, beh_probs):
                cls_idx = int(np.argmax(probs))
                trk["curr_behavior"] = class_names[cls_idx]
                trk["curr_behavior_conf"] = float(probs[cls_idx])

            if distress_model is not None:
                dist_probs = distress_model.predict(beh_batch, verbose=0)
                for trk, dp in zip(tracks_for_reid, dist_probs):
                    if len(dp) >= 2:
                        trk["distress_score"] = float(dp[1])
                    else:
                        trk["distress_score"] = float(dp[0])
            else:
                for trk in tracks_for_reid:
                    trk["distress_score"] = 0.0

        assign_results = gallery.assign_batch(frame_idx=frame_idx, tracks=tracks_for_reid)

        rows = []
        for trk, assign in zip(tracks_for_reid, assign_results):
            sid = int(assign.stable_id)
            
            curr_b = trk.get("curr_behavior")
            if curr_b is not None:
                behaviour_history[sid].append(curr_b)
            
            cached = behaviour_cache.get(sid)
            curr_c = float(trk.get("curr_behavior_conf", 0.0))
            if len(behaviour_history[sid]) > 0 and (cached is None or (frame_idx - int(cached["last_frame"])) >= args.behaviour_stride or assign.created_new):
                hist_list = list(behaviour_history[sid])
                mode_b = max(set(hist_list), key=hist_list.count)
                behaviour_cache[sid] = {"behaviour": mode_b, "behaviour_conf": curr_c, "last_frame": frame_idx}
                cached = behaviour_cache[sid]
            
            if cached is None:
                cached = {"behaviour": "unknown", "behaviour_conf": curr_c, "last_frame": frame_idx}
                behaviour_cache[sid] = cached

            behaviour = str(cached["behaviour"])
            behaviour_conf = float(cached["behaviour_conf"])
            per_id_behaviour_counts[sid][behaviour] += 1

            raw_distress = float(trk.get("distress_score", 0.0))
            if sid in distress_cache:
                distress_cache[sid] = 0.8 * distress_cache[sid] + 0.2 * raw_distress
            else:
                distress_cache[sid] = raw_distress

            if assign.is_recovered:
                recovery_events += 1

            track_frame_counts[sid] += 1

            curr_bbox = trk["bbox"]
            if sid in smoothed_boxes:
                prev_box, prev_vel = smoothed_boxes[sid]

                # ── Teleport guard ────────────────────────────────────────────
                # If the new detection centroid jumped impossibly far, it is
                # almost certainly an ID swap or a false association.  We keep
                # the previous smoothed box (with velocity extrapolation) and
                # skip the raw update for this frame.
                if is_teleport(prev_box, curr_bbox, args.teleport_threshold):
                    # Extrapolate using stored velocity only — do NOT update
                    extrap = tuple(
                        (np.asarray(prev_box, np.float32) + prev_vel).astype(int).tolist()
                    )
                    smoothed_boxes[sid] = (extrap, prev_vel * 0.85)  # decay velocity
                    draw_bbox = extrap
                else:
                    draw_bbox, new_vel = smooth_bbox(
                        prev_box, curr_bbox,
                        alpha=args.viz_box_smooth_alpha,
                        velocity=prev_vel,
                    )
                    smoothed_boxes[sid] = (draw_bbox, new_vel)
            else:
                draw_bbox = curr_bbox
                smoothed_boxes[sid] = (curr_bbox, np.zeros(4, dtype=np.float32))

            anomaly_flag = anomaly_flag_for_id(per_id_behaviour_counts[sid], fps=src_fps)
            distress_score = distress_cache.get(sid, 0.0)

            row = {
                "frame": frame_idx,
                "raw_track_id": int(trk["raw_track_id"]),
                "stable_id": sid,
                "bbox": draw_bbox,
                "det_conf": float(trk["det_conf"]),
                "reid_similarity": float(assign.similarity),
                "is_recovered": bool(assign.is_recovered),
                "created_new": bool(assign.created_new),
                "behaviour": behaviour,
                "behaviour_conf": behaviour_conf,
                "distress_score": distress_score,
                "anomaly_flag": anomaly_flag,
                "crop": trk["crop"],
                "behaviour_cls_idx": class_names.index(behaviour) if behaviour in class_names else 0,
            }
            rows.append(row)

            # ── Phase 1: Log to behaviour logger — skip ghost cows ────────
            if track_frame_counts[sid] >= args.min_track_frames:
                alert_event = behaviour_logger.update(
                    frame_idx=frame_idx,
                    timestamp_sec=frame_idx / src_fps,
                    stable_id=sid,
                    behaviour=behaviour,
                    behaviour_conf=behaviour_conf,
                    distress_score=distress_score,
                    anomaly_flag=anomaly_flag,
                )
                if alert_event:
                    print(f"[{frame_idx:04d}] 🚨 ALERT Cow {sid}: {alert_event.alert_level} (distress: {distress_score:.2f})")

            x1, y1, x2, y2 = draw_bbox
            csv_writer.writerow([
                frame_idx, row["raw_track_id"], row["stable_id"],
                x1, y1, x2, y2,
                row["det_conf"], row["reid_similarity"],
                int(row["is_recovered"]), int(row["created_new"]),
                row["behaviour"], row["behaviour_conf"], reid.mode,
            ])

        show_behaviour = (args.viz_behaviour_label_every <= 1) or (frame_idx % args.viz_behaviour_label_every == 0)

        frame_for_draw = frame.copy()
        vis = draw_overlay(frame_for_draw, rows, frame_idx, recovery_events, class_names, show_behaviour)

        writer.write(vis)

        if args.display:
            cv2.imshow("BovineGuard Pipeline", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

        if args.max_frames and processed_frames >= args.max_frames:
            break

    elapsed = max(1e-6, time.time() - t0)
    cap.release()
    writer.release()
    csv_file.close()
    cv2.destroyAllWindows()

    # ── Phase 1: Finalise behaviour logger ────────────────────────────────
    behaviour_logger.finalise()
    if not args.no_timeline_graphs:
        print("[Pipeline] Generating timeline graphs...")
        saved_graphs = behaviour_logger.generate_timeline_graphs()
        print(f"[Pipeline] {len(saved_graphs)} timeline graph(s) saved to: {log_run_dir}/timeline_graphs/")
    print(f"[Pipeline] Behaviour logs: {log_run_dir}/")

    print(f"Processed {processed_frames} sampled frames (source frame idx up to {frame_idx}) in {elapsed:.2f}s ({processed_frames/elapsed:.2f} FPS sampled)")
    print(f"Saved video: {args.save_video}")
    print(f"Saved csv:   {args.save_csv}")
    print(f"Embedder mode: {reid.mode}")
    print(f"Behaviour stride: {args.behaviour_stride}")
    print(f"Viz behaviour label every: {args.viz_behaviour_label_every}")
    print(f"Viz box smooth alpha: {args.viz_box_smooth_alpha}")
    print(f"Export FPS: {out_fps:.2f}")
    print(f"Frame step: {args.frame_step}")
    print(f"BCIR enabled: {bool(args.bcir_enabled)}")


if __name__ == "__main__":
    main()
