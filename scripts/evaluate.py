"""
Evaluation for BovineGuard tracking/recovery logs.

Compares:
- Baseline ByteTrack CSV (raw track IDs only)
- ReID pipeline CSV (raw + stable IDs)

Outputs:
- Quantitative summary printed to terminal
- JSON report saved to disk

Notes:
- True MOT IDSW needs frame-level GT identities.
- This script computes robust proxy metrics from tracker logs:
  * Total track fragments
  * Median track length (frames)
  * Long-track ratio (>= N frames)
  * Raw->stable merge ratio (for ReID run)
"""

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class LogMetrics:
    name: str
    frames: int
    detections: int
    unique_ids: int
    track_fragments: int
    median_track_len: float
    mean_track_len: float
    p90_track_len: float
    long_track_ratio: float


@dataclass
class ReIDExtraMetrics:
    stable_ids: int
    raw_ids: int
    raw_to_stable_merge_ratio: float
    recovered_events: int
    created_new_events: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate baseline vs ReID logs")
    p.add_argument("--baseline-csv", required=True, help="track_baseline.csv path")
    p.add_argument("--reid-csv", required=True, help="pipeline_with_reid_trained.csv path")
    p.add_argument("--long-track-thresh", type=int, default=120, help="Frames threshold for long tracks")
    p.add_argument("--save-json", default="", help="Optional output JSON path")
    return p.parse_args()


def _compute_track_lengths(df: pd.DataFrame, id_col: str) -> pd.Series:
    grp = df.groupby(id_col, sort=False)["frame"].agg(["min", "max", "count"])  # count is robust even with gaps
    lengths = grp["count"].astype(float)
    return lengths


def compute_log_metrics(df: pd.DataFrame, id_col: str, name: str, long_thresh: int) -> LogMetrics:
    lengths = _compute_track_lengths(df, id_col=id_col)

    return LogMetrics(
        name=name,
        frames=int(df["frame"].max() if len(df) else 0),
        detections=int(len(df)),
        unique_ids=int(df[id_col].nunique()),
        track_fragments=int(df[id_col].nunique()),
        median_track_len=float(lengths.median() if len(lengths) else 0.0),
        mean_track_len=float(lengths.mean() if len(lengths) else 0.0),
        p90_track_len=float(np.percentile(lengths, 90) if len(lengths) else 0.0),
        long_track_ratio=float((lengths >= long_thresh).mean() if len(lengths) else 0.0),
    )


def compute_reid_extra(df: pd.DataFrame) -> ReIDExtraMetrics:
    raw_ids = int(df["raw_track_id"].nunique())
    stable_ids = int(df["stable_id"].nunique())
    merge_ratio = float(raw_ids / stable_ids) if stable_ids > 0 else 0.0

    recovered_events = int(df["is_recovered"].sum()) if "is_recovered" in df.columns else 0
    created_new_events = int(df["created_new"].sum()) if "created_new" in df.columns else 0

    return ReIDExtraMetrics(
        stable_ids=stable_ids,
        raw_ids=raw_ids,
        raw_to_stable_merge_ratio=merge_ratio,
        recovered_events=recovered_events,
        created_new_events=created_new_events,
    )


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.baseline_csv):
        raise RuntimeError(f"Missing baseline CSV: {args.baseline_csv}")
    if not os.path.isfile(args.reid_csv):
        raise RuntimeError(f"Missing ReID CSV: {args.reid_csv}")

    base = pd.read_csv(args.baseline_csv)
    reid = pd.read_csv(args.reid_csv)

    # normalize expected columns
    required_base = {"frame", "track_id"}
    if not required_base.issubset(base.columns):
        raise RuntimeError(f"Baseline CSV missing columns: {required_base - set(base.columns)}")

    required_reid = {"frame", "raw_track_id", "stable_id"}
    if not required_reid.issubset(reid.columns):
        raise RuntimeError(f"ReID CSV missing columns: {required_reid - set(reid.columns)}")

    m_base = compute_log_metrics(base.rename(columns={"track_id": "id"}), id_col="id", name="baseline_raw", long_thresh=args.long_track_thresh)
    m_reid_raw = compute_log_metrics(reid.rename(columns={"raw_track_id": "id"}), id_col="id", name="reid_raw", long_thresh=args.long_track_thresh)
    m_reid_stable = compute_log_metrics(reid.rename(columns={"stable_id": "id"}), id_col="id", name="reid_stable", long_thresh=args.long_track_thresh)

    extra = compute_reid_extra(reid)

    print("\n=== BovineGuard Evaluation (Proxy Metrics) ===")
    print(f"Long-track threshold: {args.long_track_thresh} frames")

    def show(m: LogMetrics):
        print(f"\n[{m.name}]")
        print(f"  frames             : {m.frames}")
        print(f"  detections         : {m.detections}")
        print(f"  unique_ids         : {m.unique_ids}")
        print(f"  track_fragments    : {m.track_fragments}")
        print(f"  median_track_len   : {m.median_track_len:.2f}")
        print(f"  mean_track_len     : {m.mean_track_len:.2f}")
        print(f"  p90_track_len      : {m.p90_track_len:.2f}")
        print(f"  long_track_ratio   : {m.long_track_ratio:.4f}")

    show(m_base)
    show(m_reid_raw)
    show(m_reid_stable)

    print("\n[reid_extra]")
    print(f"  raw_ids                    : {extra.raw_ids}")
    print(f"  stable_ids                 : {extra.stable_ids}")
    print(f"  raw_to_stable_merge_ratio  : {extra.raw_to_stable_merge_ratio:.4f}")
    print(f"  recovered_events           : {extra.recovered_events}")
    print(f"  created_new_events         : {extra.created_new_events}")

    report = {
        "baseline_raw": asdict(m_base),
        "reid_raw": asdict(m_reid_raw),
        "reid_stable": asdict(m_reid_stable),
        "reid_extra": asdict(extra),
        "notes": [
            "Proxy metrics only; true IDSW/IDF1 need ground-truth identity annotations.",
            "Compare baseline_raw unique_ids/fragments vs reid_stable unique_ids/fragments for fragmentation reduction.",
        ],
    }

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved report: {args.save_json}")


if __name__ == "__main__":
    main()
