"""
ByteTrack baseline for BovineGuard (Phase 3).

Uses Ultralytics built-in ByteTrack (tracker=bytetrack.yaml), avoiding direct
boxmot API coupling.
"""

import argparse
import csv
import os
import time
from typing import List, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception as exc:
    raise RuntimeError("ultralytics is required. Install: pip install ultralytics") from exc


COCO_COW_CLASS_ID = 19


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(track_id + 1337)
    c = rng.integers(60, 255, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def draw_tracks(frame: np.ndarray, tracks: List[dict], frame_idx: int) -> np.ndarray:
    vis = frame.copy()
    for trk in tracks:
        x1, y1, x2, y2 = trk["bbox"]
        tid = trk["track_id"]
        conf = trk["conf"]
        color = color_for_id(tid)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, f"ID {tid} cow {conf:.2f}", (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    cv2.putText(vis, f"frame={frame_idx} active_tracks={len(tracks)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 + ByteTrack baseline")
    p.add_argument("--source", required=True, help="Video path")
    p.add_argument("--weights", default="yolov8n.pt", help="YOLO model weights")
    p.add_argument("--conf", type=float, default=0.4, help="Detection confidence")
    p.add_argument("--iou", type=float, default=0.5, help="Detection NMS IoU")
    p.add_argument("--frame-step", type=int, default=1, help="Process every Nth frame (1=all)")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N processed frames (0=all)")
    p.add_argument("--save-video", default="", help="Annotated output video path")
    p.add_argument("--save-csv", default="", help="Tracking CSV output path")
    p.add_argument("--display", action="store_true", help="Show OpenCV window")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.source):
        raise RuntimeError(f"Video not found: {args.source}")
    if args.frame_step < 1:
        raise RuntimeError("--frame-step must be >= 1")

    yolo = YOLO(args.weights)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_fps = max(1.0, fps / args.frame_step)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save_video:
        os.makedirs(os.path.dirname(args.save_video) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, out_fps, (width, height))

    csv_file = None
    csv_writer = None
    if args.save_csv:
        os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
        csv_file = open(args.save_csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "conf"])

    frame_idx = 0
    processed = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        if (frame_idx % args.frame_step) != 0:
            continue

        processed += 1

        result = yolo.track(source=frame, conf=args.conf, iou=args.iou, classes=[COCO_COW_CLASS_ID], tracker="bytetrack.yaml", persist=True, verbose=False)[0]

        tracks = []
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int)
            for box, conf, tid in zip(xyxy, confs, ids):
                x1, y1, x2, y2 = box.tolist()
                tracks.append({"track_id": int(tid), "bbox": (x1, y1, x2, y2), "conf": float(conf)})

        if csv_writer is not None:
            for trk in tracks:
                x1, y1, x2, y2 = trk["bbox"]
                csv_writer.writerow([frame_idx, trk["track_id"], x1, y1, x2, y2, trk["conf"]])

        vis = draw_tracks(frame, tracks, frame_idx)
        if writer is not None:
            writer.write(vis)

        if args.display:
            cv2.imshow("BovineGuard Track Baseline", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.max_frames and processed >= args.max_frames:
            break

    elapsed = max(1e-6, time.time() - t0)
    print(f"Processed {processed} sampled frames (source frame idx up to {frame_idx}) in {elapsed:.2f}s ({processed/elapsed:.2f} FPS sampled).")
    if args.save_video:
        print(f"Saved video: {args.save_video}")
    if args.save_csv:
        print(f"Saved tracks: {args.save_csv}")

    cap.release()
    if writer is not None:
        writer.release()
    if csv_file is not None:
        csv_file.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
