"""
Create side-by-side comparison video from two rendered videos.

Usage:
  python scripts/side_by_side.py \
    --left /path/baseline.mp4 \
    --right /path/reid.mp4 \
    --out /path/compare.mp4
"""

import argparse
import os

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Side-by-side comparison video")
    p.add_argument("--left", required=True, help="Left video path (e.g., baseline)")
    p.add_argument("--right", required=True, help="Right video path (e.g., reid)")
    p.add_argument("--out", required=True, help="Output mp4 path")
    p.add_argument("--label-left", default="Baseline (ByteTrack)")
    p.add_argument("--label-right", default="ReID Recovery")
    p.add_argument("--fps", type=float, default=0.0, help="Output FPS override (0=left video FPS)")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args()


def put_header(frame, text):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(frame, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    args = parse_args()

    if not os.path.isfile(args.left):
        raise RuntimeError(f"Missing left video: {args.left}")
    if not os.path.isfile(args.right):
        raise RuntimeError(f"Missing right video: {args.right}")

    cap_l = cv2.VideoCapture(args.left)
    cap_r = cv2.VideoCapture(args.right)
    if not cap_l.isOpened() or not cap_r.isOpened():
        raise RuntimeError("Cannot open one or both videos")

    wl = int(cap_l.get(cv2.CAP_PROP_FRAME_WIDTH))
    hl = int(cap_l.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = int(cap_r.get(cv2.CAP_PROP_FRAME_WIDTH))
    hr = int(cap_r.get(cv2.CAP_PROP_FRAME_HEIGHT))

    target_h = min(hl, hr)
    target_w_l = int(wl * (target_h / hl))
    target_w_r = int(wr * (target_h / hr))

    sep_w = 3
    out_w = target_w_l + sep_w + target_w_r
    out_h = target_h

    fps_l = cap_l.get(cv2.CAP_PROP_FPS) or 25.0
    out_fps = args.fps if args.fps and args.fps > 0 else fps_l

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))

    idx = 0
    while True:
        ok_l, fl = cap_l.read()
        ok_r, fr = cap_r.read()
        if not ok_l or not ok_r:
            break
        idx += 1

        fl = cv2.resize(fl, (target_w_l, target_h), interpolation=cv2.INTER_AREA)
        fr = cv2.resize(fr, (target_w_r, target_h), interpolation=cv2.INTER_AREA)

        put_header(fl, args.label_left)
        put_header(fr, args.label_right)

        sep = np.full((target_h, sep_w, 3), 20, dtype=np.uint8)
        out = np.concatenate([fl, sep, fr], axis=1)

        writer.write(out)

        if args.max_frames and idx >= args.max_frames:
            break

    cap_l.release()
    cap_r.release()
    writer.release()

    print(f"Wrote {idx} frames")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
