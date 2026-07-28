"""
Create a compact evidence sheet for panel presentation.

Given baseline and ReID outputs + CSV logs, this script:
- samples three key frames in a time window (start/mid/end)
- puts baseline and ReID frames side-by-side for each sample
- computes transition stats within the window
- writes one PNG summary sheet
"""

import argparse
import os
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate occlusion evidence sheet")
    p.add_argument("--baseline-video", required=True)
    p.add_argument("--reid-video", required=True)
    p.add_argument("--baseline-csv", required=True)
    p.add_argument("--reid-csv", required=True)
    p.add_argument("--start-sec", type=float, required=True)
    p.add_argument("--duration-sec", type=float, default=12.0)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="Occlusion Recovery Evidence")
    p.add_argument("--fps", type=float, default=0.0, help="Override FPS if needed (0=read from video)")
    return p.parse_args()


def read_frame_at(cap: cv2.VideoCapture, frame_idx: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
    ok, frame = cap.read()
    if not ok:
        return None
    return frame


def fit_w(img: np.ndarray, target_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_w / max(1, w)
    nh = int(h * scale)
    return cv2.resize(img, (target_w, nh), interpolation=cv2.INTER_AREA)


def transition_count(df: pd.DataFrame, id_col: str) -> int:
    # Proxy: number of unique IDs in window (fragmentation indicator).
    return int(df[id_col].nunique())


def prep_stats(base_csv: str, reid_csv: str, start_f: int, end_f: int) -> Dict[str, float]:
    b = pd.read_csv(base_csv)
    r = pd.read_csv(reid_csv)

    bw = b[(b["frame"] >= start_f) & (b["frame"] <= end_f)]
    rw = r[(r["frame"] >= start_f) & (r["frame"] <= end_f)]

    out = {
        "baseline_unique_ids": int(bw["track_id"].nunique()) if len(bw) else 0,
        "reid_raw_unique_ids": int(rw["raw_track_id"].nunique()) if len(rw) else 0,
        "reid_stable_unique_ids": int(rw["stable_id"].nunique()) if len(rw) else 0,
        "recovered_events": int(rw["is_recovered"].sum()) if (len(rw) and "is_recovered" in rw.columns) else 0,
        "detections_baseline": int(len(bw)),
        "detections_reid": int(len(rw)),
    }
    return out


def add_caption(img: np.ndarray, text: str) -> np.ndarray:
    bar_h = 42
    out = np.zeros((img.shape[0] + bar_h, img.shape[1], 3), dtype=np.uint8)
    out[bar_h:, :, :] = img
    cv2.rectangle(out, (0, 0), (img.shape[1], bar_h), (20, 20, 20), -1)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)
    return out


def main() -> None:
    args = parse_args()

    for p in [args.baseline_video, args.reid_video, args.baseline_csv, args.reid_csv]:
        if not os.path.isfile(p):
            raise RuntimeError(f"Missing file: {p}")

    cap_b = cv2.VideoCapture(args.baseline_video)
    cap_r = cv2.VideoCapture(args.reid_video)
    if not cap_b.isOpened() or not cap_r.isOpened():
        raise RuntimeError("Cannot open one or both videos")

    fps_b = cap_b.get(cv2.CAP_PROP_FPS) or 25.0
    fps = args.fps if args.fps and args.fps > 0 else fps_b

    start_f = int(args.start_sec * fps)
    end_f = int((args.start_sec + args.duration_sec) * fps)
    mid_f = (start_f + end_f) // 2

    fb0 = read_frame_at(cap_b, start_f)
    fb1 = read_frame_at(cap_b, mid_f)
    fb2 = read_frame_at(cap_b, end_f)

    fr0 = read_frame_at(cap_r, start_f)
    fr1 = read_frame_at(cap_r, mid_f)
    fr2 = read_frame_at(cap_r, end_f)

    cap_b.release()
    cap_r.release()

    if any(x is None for x in [fb0, fb1, fb2, fr0, fr1, fr2]):
        raise RuntimeError("Failed to sample required frames. Check window range.")

    target_w = 900

    pairs = []
    labels = [
        f"t={args.start_sec:.1f}s (pre)",
        f"t={args.start_sec + args.duration_sec/2:.1f}s (occlusion)",
        f"t={args.start_sec + args.duration_sec:.1f}s (post)",
    ]

    for i, (bim, rim) in enumerate([(fb0, fr0), (fb1, fr1), (fb2, fr2)]):
        bfit = fit_w(bim, target_w)
        rfit = fit_w(rim, target_w)
        h = min(bfit.shape[0], rfit.shape[0])
        bfit = bfit[:h]
        rfit = rfit[:h]

        row = np.concatenate([add_caption(bfit, f"Baseline | {labels[i]}"), add_caption(rfit, f"ReID (Ours) | {labels[i]}" )], axis=1)
        pairs.append(row)

    stats = prep_stats(args.baseline_csv, args.reid_csv, start_f, end_f)

    # Header block
    w = pairs[0].shape[1]
    header = np.zeros((170, w, 3), dtype=np.uint8)
    cv2.rectangle(header, (0, 0), (w, 170), (10, 10, 10), -1)

    cv2.putText(header, args.title, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, f"Window: {args.start_sec:.1f}s to {args.start_sec + args.duration_sec:.1f}s", (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA)

    line1 = f"Baseline unique IDs: {stats['baseline_unique_ids']} | ReID stable IDs: {stats['reid_stable_unique_ids']} | Recovered events: {stats['recovered_events']}"
    line2 = f"ReID raw IDs: {stats['reid_raw_unique_ids']} | Detections(B/R): {stats['detections_baseline']}/{stats['detections_reid']}"
    cv2.putText(header, line1, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (180, 255, 180), 2, cv2.LINE_AA)
    cv2.putText(header, line2, (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (180, 220, 255), 2, cv2.LINE_AA)

    canvas = np.concatenate([header, pairs[0], pairs[1], pairs[2]], axis=0)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ok = cv2.imwrite(args.out, canvas)
    if not ok:
        raise RuntimeError(f"Failed to write output image: {args.out}")

    print(f"Saved evidence sheet: {args.out}")


if __name__ == "__main__":
    main()
