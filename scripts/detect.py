"""
YOLOv8 cow detection wrapper for BovineGuard (Phase 1).

Usage examples:
  python scripts/detect.py --source 0
  python scripts/detect.py --source /path/to/video.mp4 --save-video /tmp/detect_out.mp4
  python scripts/detect.py --source /path/to/image.jpg --save-frame /tmp/detect_frame.jpg
"""

import argparse
import os
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "ultralytics is required. Install with: pip install ultralytics"
    ) from exc


COCO_COW_CLASS_ID = 19


@dataclass
class Detection:
    bbox_xyxy: Tuple[int, int, int, int]
    confidence: float
    class_id: int
    crop_bgr: np.ndarray


class CowDetector:
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.4, iou: float = 0.5):
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, clss):
            if cls_id != COCO_COW_CLASS_ID:
                continue
            x1, y1, x2, y2 = box.astype(int)
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame_bgr[y1:y2, x1:x2].copy()
            detections.append(
                Detection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    crop_bgr=crop,
                )
            )

        return detections


def draw_detections(frame_bgr: np.ndarray, detections: List[Detection]) -> np.ndarray:
    out = frame_bgr.copy()
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox_xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(
            out,
            f"cow {i} {det.confidence:.2f}",
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 220, 40),
            2,
            cv2.LINE_AA,
        )
    return out


def source_to_capture(source: str) -> cv2.VideoCapture:
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    return cap


def process_video(args: argparse.Namespace) -> None:
    detector = CowDetector(weights=args.weights, conf=args.conf, iou=args.iou)
    cap = source_to_capture(args.source)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save_video:
        os.makedirs(os.path.dirname(args.save_video) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, fps, (width, height))

    frame_idx = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        detections = detector.detect(frame)
        vis = draw_detections(frame, detections)

        cv2.putText(
            vis,
            f"frame={frame_idx} cows={len(detections)}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if writer is not None:
            writer.write(vis)

        if args.display:
            cv2.imshow("BovineGuard Detect", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.max_frames and frame_idx >= args.max_frames:
            break

    elapsed = max(1e-6, time.time() - t0)
    print(f"Processed {frame_idx} frames in {elapsed:.2f}s ({frame_idx/elapsed:.2f} FPS).")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def process_image(args: argparse.Namespace) -> None:
    detector = CowDetector(weights=args.weights, conf=args.conf, iou=args.iou)
    img = cv2.imread(args.source)
    if img is None:
        raise RuntimeError(f"Cannot read image: {args.source}")

    detections = detector.detect(img)
    vis = draw_detections(img, detections)
    print(f"Detections: {len(detections)} cows")

    if args.save_frame:
        os.makedirs(os.path.dirname(args.save_frame) or ".", exist_ok=True)
        cv2.imwrite(args.save_frame, vis)
        print(f"Saved: {args.save_frame}")

    if args.display:
        cv2.imshow("BovineGuard Detect", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8 cow detection")
    parser.add_argument("--source", required=True, help="0/webcam, video path, or image path")
    parser.add_argument("--weights", default="yolov8n.pt", help="YOLO weights path/name")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0=all)")
    parser.add_argument("--save-video", default="", help="Output video path")
    parser.add_argument("--save-frame", default="", help="Output image path")
    parser.add_argument("--display", action="store_true", help="Show OpenCV window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.max_frames = int(args.max_frames) if args.max_frames else 0

    is_image = os.path.isfile(args.source) and args.source.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )

    if is_image:
        process_image(args)
    else:
        process_video(args)


if __name__ == "__main__":
    main()
