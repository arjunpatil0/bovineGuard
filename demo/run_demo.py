"""One-command demo pipeline runner for BovineGuard."""

import argparse
import os
import subprocess
import sys


def run(cmd):
    print("\n$ " + " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True, help="Absolute path to input clip")
    p.add_argument("--name", default="demo", help="Artifact prefix name")
    p.add_argument("--reid-checkpoint", default="/Users/abhinavgurkar/bovineguard/models/reid_best.pth")
    p.add_argument("--out-dir", default="/Users/abhinavgurkar/bovineguard/outputs")
    p.add_argument("--frame-step", type=int, default=2)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--start-sec", type=float, default=15.0, help="Evidence window start")
    p.add_argument("--duration-sec", type=float, default=12.0, help="Evidence window duration")
    return p.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    base_video = os.path.join(a.out_dir, f"{a.name}_baseline.mp4")
    base_csv = os.path.join(a.out_dir, f"{a.name}_baseline.csv")
    reid_video = os.path.join(a.out_dir, f"{a.name}_reid.mp4")
    reid_csv = os.path.join(a.out_dir, f"{a.name}_reid.csv")
    compare_video = os.path.join(a.out_dir, f"{a.name}_compare.mp4")
    evidence_png = os.path.join(a.out_dir, f"{a.name}_evidence.png")

    max_frames_args = ["--max-frames", str(a.max_frames)] if a.max_frames > 0 else []

    run([
        sys.executable,
        "/Users/abhinavgurkar/bovineguard/scripts/track.py",
        "--source", a.clip,
        "--conf", "0.4",
        "--frame-step", str(a.frame_step),
        "--save-video", base_video,
        "--save-csv", base_csv,
        *max_frames_args,
    ])

    run([
        sys.executable,
        "/Users/abhinavgurkar/bovineguard/scripts/pipeline.py",
        "--source", a.clip,
        "--reid-checkpoint", a.reid_checkpoint,
        "--save-video", reid_video,
        "--save-csv", reid_csv,
        "--det-conf", "0.4",
        "--sim-thresh", "0.85",
        "--behaviour-stride", "10",
        "--viz-behaviour-label-every", "15",
        "--viz-box-smooth-alpha", "0.75",
        "--export-fps", "12",
        "--frame-step", str(a.frame_step),
        *max_frames_args,
    ])

    run([
        sys.executable,
        "/Users/abhinavgurkar/bovineguard/scripts/side_by_side.py",
        "--left", base_video,
        "--right", reid_video,
        "--out", compare_video,
        "--label-left", "Baseline ByteTrack",
        "--label-right", "ReID Recovery (Ours)",
        "--fps", "12",
    ])

    run([
        sys.executable,
        "/Users/abhinavgurkar/bovineguard/scripts/evidence_sheet.py",
        "--baseline-video", base_video,
        "--reid-video", reid_video,
        "--baseline-csv", base_csv,
        "--reid-csv", reid_csv,
        "--start-sec", str(a.start_sec),
        "--duration-sec", str(a.duration_sec),
        "--out", evidence_png,
        "--title", f"Occlusion Recovery Evidence ({a.name})",
    ])

    print("\nDone. Artifacts:")
    print(base_video)
    print(base_csv)
    print(reid_video)
    print(reid_csv)
    print(compare_video)
    print(evidence_png)


if __name__ == "__main__":
    main()
