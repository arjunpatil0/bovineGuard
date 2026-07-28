"""Build a frame-synchronized baseline vs Re-ID comparison video.

Enhancements:
- Large "ID Switches: X" counter in each panel (baseline climbs faster).
- Flash "NEW ID (lost track)" red banner on baseline side at every ID-switch event.
- Flash "RE-ID RECOVERED ✓" green banner + arrow on Re-ID side at every recovery.
- Flash duration is configurable (default 1.5 s at the output FPS).
- Layout: top/bottom (default) or left/right.
"""

import argparse
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd


# ── helpers ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Make synchronized comparison video")
    p.add_argument("--baseline-video", required=True)
    p.add_argument("--reid-video",     required=True)
    p.add_argument("--baseline-csv",   required=True)
    p.add_argument("--reid-csv",       required=True)
    p.add_argument("--out",            required=True)
    p.add_argument("--fps",            type=float, default=12.0)
    p.add_argument("--max-frames",     type=int,   default=0)
    p.add_argument("--title-left",     default="Baseline (ByteTrack)",
                   help="Top panel title (backward compat)")
    p.add_argument("--title-right",    default="Re-ID Recovery (Ours)",
                   help="Bottom panel title")
    p.add_argument("--title-top",      default="")
    p.add_argument("--title-bottom",   default="")
    p.add_argument("--layout",         choices=["topbottom", "leftright"],
                   default="topbottom")
    p.add_argument("--flash-frames",   type=int, default=18,
                   help="How many output frames to hold a flash alert (default 18 ≈ 1.5 s at 12 fps)")
    return p.parse_args()


def build_frame_to_video_idx(csv_path: str, frame_col: str = "frame") -> Dict[int, int]:
    df = pd.read_csv(csv_path)
    src_frames = sorted(df[frame_col].astype(int).unique().tolist())
    return {src_f: i for i, src_f in enumerate(src_frames)}


def read_frame_at_idx(cap: cv2.VideoCapture, idx: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return frame if ok else None


def pad_to_height(img: np.ndarray, h: int) -> np.ndarray:
    if img.shape[0] == h:
        return img
    if img.shape[0] > h:
        return img[:h]
    pad = np.zeros((h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
    return np.concatenate([img, pad], axis=0)


def pad_to_width(img: np.ndarray, w: int) -> np.ndarray:
    if img.shape[1] == w:
        return img
    if img.shape[1] > w:
        return img[:, :w]
    pad = np.zeros((img.shape[0], w - img.shape[1], 3), dtype=np.uint8)
    return np.concatenate([img, pad], axis=1)


# ── drawing helpers ────────────────────────────────────────────────────────────

def draw_header(frame: np.ndarray, title: str, line1: str, line2: str) -> None:
    """Dark header bar with title + two stat lines."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 92), (0, 0, 0), -1)
    cv2.putText(frame, title, (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, line1, (14, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 225, 240), 2, cv2.LINE_AA)
    cv2.putText(frame, line2, (14, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (170, 195, 220), 1, cv2.LINE_AA)


def draw_id_counter(frame: np.ndarray, count: int, label: str,
                    color: Tuple[int, int, int]) -> None:
    """Large ID-switch counter in bottom-left."""
    h, w = frame.shape[:2]
    box_x, box_y = 12, h - 90
    cv2.rectangle(frame, (box_x - 4, box_y - 4),
                  (box_x + 290, box_y + 80), (10, 10, 10), -1)
    cv2.rectangle(frame, (box_x - 4, box_y - 4),
                  (box_x + 290, box_y + 80), color, 2)
    cv2.putText(frame, label, (box_x, box_y + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(frame, str(count), (box_x, box_y + 72),
                cv2.FONT_HERSHEY_SIMPLEX, 1.9, color, 4, cv2.LINE_AA)


def draw_flash_banner(frame: np.ndarray, text: str,
                      color: Tuple[int, int, int], alpha: float = 0.78) -> None:
    """Full-width semi-transparent flash banner across the middle of the frame."""
    h, w = frame.shape[:2]
    y0, y1 = h // 2 - 50, h // 2 + 50
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y0), (w, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.10, 3)
    tx = max(10, (w - tw) // 2)
    cv2.putText(frame, text, (tx, h // 2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 1.10, color, 3, cv2.LINE_AA)


def draw_recovery_arrows(frame: np.ndarray,
                         bboxes: List[Tuple[int, int, int, int]]) -> None:
    """Draw a thick downward arrow above each recovered cow's bounding box."""
    for (x1, y1, x2, y2) in bboxes:
        cx = (x1 + x2) // 2
        arrow_tip_y = max(y1 - 6, 20)
        arrow_tail_y = max(arrow_tip_y - 55, 5)
        cv2.arrowedLine(frame, (cx, arrow_tail_y), (cx, arrow_tip_y),
                        (0, 255, 100), 4, cv2.LINE_AA, tipLength=0.4)
        cv2.putText(frame, "RECOVERED", (max(0, cx - 50), arrow_tail_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 2, cv2.LINE_AA)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    for p_path in [args.baseline_video, args.reid_video,
                   args.baseline_csv, args.reid_csv]:
        if not os.path.isfile(p_path):
            raise RuntimeError(f"Missing file: {p_path}")

    bdf = pd.read_csv(args.baseline_csv)
    rdf = pd.read_csv(args.reid_csv)

    b_map = build_frame_to_video_idx(args.baseline_csv, "frame")
    r_map = build_frame_to_video_idx(args.reid_csv,     "frame")

    common_src_frames = sorted(
        set(b_map.keys()).intersection(set(r_map.keys()))
    )
    if not common_src_frames:
        raise RuntimeError("No common source frames between baseline/reid CSV.")

    # ── Baseline: new track-IDs per frame (proxy for ID switches) ─────────────
    b_new_ids_by_frame: Dict[int, int] = defaultdict(int)
    seen_b_ids: set = set()
    b_id_col = "track_id" if "track_id" in bdf.columns else "stable_id"
    for f in sorted(bdf["frame"].astype(int).unique()):
        ids = set(bdf.loc[bdf["frame"] == f, b_id_col].astype(int).tolist())
        new_ids = [i for i in ids if i not in seen_b_ids]
        b_new_ids_by_frame[f] = len(new_ids)
        seen_b_ids.update(new_ids)

    # ── Re-ID: recovery events per frame + bboxes ─────────────────────────────
    r_recov_by_frame:   Dict[int, int]                    = defaultdict(int)
    r_recov_bboxes:     Dict[int, List[Tuple]]            = defaultdict(list)
    r_new_stable_by_frame: Dict[int, int]                 = defaultdict(int)

    if "is_recovered" in rdf.columns:
        rec = rdf[rdf["is_recovered"] == 1]
        for f, g in rec.groupby("frame"):
            r_recov_by_frame[int(f)] = len(g)
            for _, row in g.iterrows():
                try:
                    r_recov_bboxes[int(f)].append(
                        (int(row["x1"]), int(row["y1"]),
                         int(row["x2"]), int(row["y2"]))
                    )
                except Exception:
                    pass
    if "created_new" in rdf.columns:
        nw = rdf[rdf["created_new"] == 1]
        for f, g in nw.groupby("frame"):
            r_new_stable_by_frame[int(f)] = len(g)

    # ── Open video captures ────────────────────────────────────────────────────
    cap_b = cv2.VideoCapture(args.baseline_video)
    cap_r = cv2.VideoCapture(args.reid_video)
    if not cap_b.isOpened() or not cap_r.isOpened():
        raise RuntimeError("Cannot open one or both videos")

    f0  = common_src_frames[0]
    fb0 = read_frame_at_idx(cap_b, b_map[f0])
    fr0 = read_frame_at_idx(cap_r, r_map[f0])
    if fb0 is None or fr0 is None:
        raise RuntimeError("Failed to read initial synced frames")

    title_top    = args.title_top    or args.title_left
    title_bottom = args.title_bottom or args.title_right
    layout = args.layout

    if layout == "topbottom":
        out_w   = max(fb0.shape[1], fr0.shape[1])
        sep_h   = 8
        out_h   = fb0.shape[0] + sep_h + fr0.shape[0]
    else:
        out_h   = min(fb0.shape[0], fr0.shape[0])
        sep_w   = 6
        out_w   = fb0.shape[1] + sep_w + fr0.shape[1]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    writer = cv2.VideoWriter(
        args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (out_w, out_h)
    )

    # ── State ─────────────────────────────────────────────────────────────────
    cum_new_baseline = 0   # baseline ID switch counter (climbs fast)
    cum_recovered    = 0   # Re-ID recovery counter
    cum_new_stable   = 0

    b_flash = 0   # frames remaining for baseline flash
    r_flash = 0   # frames remaining for reid flash
    r_flash_bboxes: List[Tuple] = []

    written = 0

    for src_f in common_src_frames:
        fb = read_frame_at_idx(cap_b, b_map[src_f])
        fr = read_frame_at_idx(cap_r, r_map[src_f])
        if fb is None or fr is None:
            continue

        baseline_new = int(b_new_ids_by_frame.get(src_f, 0))
        reid_rec     = int(r_recov_by_frame.get(src_f, 0))
        reid_new     = int(r_new_stable_by_frame.get(src_f, 0))

        cum_new_baseline += baseline_new
        cum_recovered    += reid_rec
        cum_new_stable   += reid_new

        # Trigger flashes
        if baseline_new > 0:
            b_flash = args.flash_frames
        if reid_rec > 0:
            r_flash = args.flash_frames
            r_flash_bboxes = r_recov_bboxes.get(src_f, [])

        # ── Annotate baseline panel ───────────────────────────────────────────
        draw_header(
            fb,
            title_top,
            f"frame={src_f}   new IDs this frame: {baseline_new}",
            f"Cumulative new IDs (proxy ID-switches): {cum_new_baseline}",
        )
        draw_id_counter(fb, cum_new_baseline, "ID Switches", (60, 80, 255))

        if b_flash > 0:
            draw_flash_banner(fb, "NEW ID  (lost track)", (60, 80, 255))
            b_flash -= 1

        # ── Annotate Re-ID panel ──────────────────────────────────────────────
        draw_header(
            fr,
            title_bottom,
            f"frame={src_f}   recovered now: {reid_rec}",
            f"Cumulative recovered: {cum_recovered}   new stable: {cum_new_stable}",
        )
        draw_id_counter(fr, cum_recovered, "IDs Recovered", (0, 220, 100))

        if r_flash > 0:
            draw_flash_banner(fr, "RE-ID RECOVERED  \u2714", (0, 220, 100))
            if r_flash_bboxes:
                draw_recovery_arrows(fr, r_flash_bboxes)
            r_flash -= 1

        # ── Compose output frame ──────────────────────────────────────────────
        if layout == "topbottom":
            fb = pad_to_width(fb, out_w)
            fr = pad_to_width(fr, out_w)
            sep = np.full((sep_h, out_w, 3), 35, dtype=np.uint8)
            out_frame = np.concatenate([fb, sep, fr], axis=0)
        else:
            fb = pad_to_height(fb, out_h)
            fr = pad_to_height(fr, out_h)
            sep = np.full((out_h, sep_w, 3), 35, dtype=np.uint8)
            out_frame = np.concatenate([fb, sep, fr], axis=1)

        writer.write(out_frame)
        written += 1
        if args.max_frames and written >= args.max_frames:
            break

    cap_b.release()
    cap_r.release()
    writer.release()

    print(f"Wrote {written} synchronized frames")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
