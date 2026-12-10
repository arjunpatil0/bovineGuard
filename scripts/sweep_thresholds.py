"""
Run ReID threshold sweep for BovineGuard and summarize metrics.

For each threshold:
1) Run pipeline.py
2) Run evaluate.py against baseline CSV
3) Collect key metrics into one summary CSV/JSON
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from typing import Dict, List
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cmd(cmd: List[str]) -> None:
    print("\n$ " + " ".join(cmd))
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def load_json(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep ReID similarity thresholds")
    p.add_argument("--source", required=True, help="Video path")
    p.add_argument("--baseline-csv", required=True, help="Baseline track CSV")
    p.add_argument("--reid-checkpoint", required=True, help="Path to trained reid_best.pth")
    p.add_argument("--output-dir", default=os.path.expanduser("~/bovineguard/outputs/sweeps"))

    p.add_argument("--thresholds", default="0.80,0.85,0.90", help="Comma-separated thresholds")
    p.add_argument("--max-frames", type=int, default=727)

    p.add_argument("--det-conf", type=float, default=0.4)
    p.add_argument("--det-iou", type=float, default=0.5)
    p.add_argument("--ema-alpha", type=float, default=0.3)
    p.add_argument("--ttl-seconds", type=float, default=8.0)
    p.add_argument("--behaviour-stride", type=int, default=10)
    p.add_argument("--long-track-thresh", type=int, default=120)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.source):
        raise RuntimeError(f"Source not found: {args.source}")
    if not os.path.isfile(args.baseline_csv):
        raise RuntimeError(f"Baseline CSV not found: {args.baseline_csv}")
    if not os.path.isfile(args.reid_checkpoint):
        raise RuntimeError(f"ReID checkpoint not found: {args.reid_checkpoint}")

    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    os.makedirs(args.output_dir, exist_ok=True)

    summary_rows = []

    for thr in thresholds:
        tag = str(thr).replace(".", "p")
        run_video = os.path.join(args.output_dir, f"pipeline_thr_{tag}.mp4")
        run_csv = os.path.join(args.output_dir, f"pipeline_thr_{tag}.csv")
        eval_json = os.path.join(args.output_dir, f"eval_thr_{tag}.json")

        pipeline_cmd = [
            sys.executable,
            os.path.join(ROOT, "scripts/pipeline.py"),
            "--source", args.source,
            "--reid-checkpoint", args.reid_checkpoint,
            "--save-video", run_video,
            "--save-csv", run_csv,
            "--det-conf", str(args.det_conf),
            "--det-iou", str(args.det_iou),
            "--sim-thresh", str(thr),
            "--ema-alpha", str(args.ema_alpha),
            "--ttl-seconds", str(args.ttl_seconds),
            "--behaviour-stride", str(args.behaviour_stride),
            "--max-frames", str(args.max_frames),
        ]
        run_cmd(pipeline_cmd)

        eval_cmd = [
            sys.executable,
            os.path.join(ROOT, "scripts/evaluate.py"),
            "--baseline-csv", args.baseline_csv,
            "--reid-csv", run_csv,
            "--long-track-thresh", str(args.long_track_thresh),
            "--save-json", eval_json,
        ]
        run_cmd(eval_cmd)

        report = load_json(eval_json)
        b = report["baseline_raw"]
        s = report["reid_stable"]
        x = report["reid_extra"]

        summary_rows.append({
            "sim_thresh": thr,
            "baseline_unique_ids": b["unique_ids"],
            "stable_unique_ids": s["unique_ids"],
            "delta_unique_ids": s["unique_ids"] - b["unique_ids"],
            "baseline_mean_track_len": b["mean_track_len"],
            "stable_mean_track_len": s["mean_track_len"],
            "delta_mean_track_len": s["mean_track_len"] - b["mean_track_len"],
            "baseline_long_track_ratio": b["long_track_ratio"],
            "stable_long_track_ratio": s["long_track_ratio"],
            "delta_long_track_ratio": s["long_track_ratio"] - b["long_track_ratio"],
            "recovered_events": x["recovered_events"],
            "created_new_events": x["created_new_events"],
            "raw_to_stable_merge_ratio": x["raw_to_stable_merge_ratio"],
            "run_csv": run_csv,
            "run_video": run_video,
            "eval_json": eval_json,
        })

    summary_csv = os.path.join(args.output_dir, "threshold_sweep_summary.csv")
    summary_json = os.path.join(args.output_dir, "threshold_sweep_summary.json")

    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(summary_json, "w") as f:
        json.dump(summary_rows, f, indent=2)

    print("\n=== Sweep complete ===")
    print(f"Summary CSV:  {summary_csv}")
    print(f"Summary JSON: {summary_json}")


if __name__ == "__main__":
    main()
