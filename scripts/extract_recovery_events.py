"""
Automatically extract presentation snapshots for true recovery events.

Reads ReID CSV, finds frames with is_recovered=1, clusters nearby frames into one event,
and saves side-by-side baseline vs ReID images at pre/event/post offsets.
"""

import argparse
import os
from typing import List

import cv2
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Extract recovery event snapshots")
    p.add_argument("--baseline-video", required=True)
    p.add_argument("--reid-video", required=True)
    p.add_argument("--reid-csv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cluster-gap", type=int, default=15, help="Frames gap to merge nearby recovered frames into one event")
    p.add_argument("--pre-offset", type=int, default=12, help="Frames before event frame")
    p.add_argument("--post-offset", type=int, default=12, help="Frames after event frame")
    p.add_argument("--max-events", type=int, default=20)
    return p.parse_args()


def cluster_frames(frames: List[int], gap: int) -> List[int]:
    if not frames:
        return []
    frames = sorted(set(frames))
    clusters = [[frames[0]]]
    for f in frames[1:]:
        if f - clusters[-1][-1] <= gap:
            clusters[-1].append(f)
        else:
            clusters.append([f])
    # representative = middle frame of each cluster
    reps = [c[len(c) // 2] for c in clusters]
    return reps


def get_frame(cap: cv2.VideoCapture, idx: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
    ok, frame = cap.read()
    return frame if ok else None


def stamp(frame, text):
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(out, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def hstack_resize(a, b):
    h = min(a.shape[0], b.shape[0])
    a = a[:h]
    b = b[:h]
    sep = np.full((h, 4, 3), 20, dtype=np.uint8)
    return np.concatenate([a, sep, b], axis=1)


def main():
    args = parse_args()

    for p in [args.baseline_video, args.reid_video, args.reid_csv]:
        if not os.path.isfile(p):
            raise RuntimeError(f"Missing file: {p}")

    df = pd.read_csv(args.reid_csv)
    if "is_recovered" not in df.columns or "frame" not in df.columns:
        raise RuntimeError("reid csv must include columns: frame, is_recovered")

    recovered_frames = df.loc[df["is_recovered"] == 1, "frame"].astype(int).tolist()
    event_frames = cluster_frames(recovered_frames, args.cluster_gap)[: args.max_events]

    os.makedirs(args.out_dir, exist_ok=True)

    if not event_frames:
        print("No recovery events found (is_recovered=1).")
        return

    cap_b = cv2.VideoCapture(args.baseline_video)
    cap_r = cv2.VideoCapture(args.reid_video)
    if not cap_b.isOpened() or not cap_r.isOpened():
        raise RuntimeError("Cannot open videos")

    summary_rows = []

    for i, f_event in enumerate(event_frames, start=1):
        frames_to_capture = [
            ("pre", f_event - args.pre_offset),
            ("event", f_event),
            ("post", f_event + args.post_offset),
        ]

        triptych_rows = []
        for tag, fidx in frames_to_capture:
            fb = get_frame(cap_b, fidx)
            fr = get_frame(cap_r, fidx)
            if fb is None or fr is None:
                continue

            fb = stamp(fb, f"Baseline | {tag} | frame={max(0,fidx)}")
            fr = stamp(fr, f"ReID (Ours) | {tag} | frame={max(0,fidx)}")
            pair = hstack_resize(fb, fr)
            triptych_rows.append(pair)

        if not triptych_rows:
            continue

        canvas = triptych_rows[0]
        for r in triptych_rows[1:]:
            w = min(canvas.shape[1], r.shape[1])
            canvas = canvas[:, :w]
            r = r[:, :w]
            sep_h = np.full((6, w, 3), 20, dtype=np.uint8)
            canvas = np.concatenate([canvas, sep_h, r], axis=0)

        out_img = os.path.join(args.out_dir, f"event_{i:02d}_frame_{f_event}.png")
        cv2.imwrite(out_img, canvas)
        summary_rows.append((i, f_event, out_img))

    cap_b.release()
    cap_r.release()

    summary_path = os.path.join(args.out_dir, "events_summary.csv")
    with open(summary_path, "w") as f:
        f.write("event_id,event_frame,image_path\n")
        for row in summary_rows:
            f.write(f"{row[0]},{row[1]},{row[2]}\n")

    print(f"Saved {len(summary_rows)} recovery event sheets to: {args.out_dir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
