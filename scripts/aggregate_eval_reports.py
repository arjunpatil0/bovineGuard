"""Aggregate multiple clip eval JSON reports into one CSV."""

import argparse
import csv
import glob
import json
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pattern", default=os.path.join(ROOT, "outputs/clip_*_eval.json"))
    p.add_argument("--out", default=os.path.join(ROOT, "outputs/overall_eval_summary.csv"))
    return p.parse_args()


def main():
    args = parse_args()
    files = sorted(glob.glob(args.pattern))
    if not files:
        raise RuntimeError(f"No files matched: {args.pattern}")

    rows = []
    for fp in files:
        with open(fp, "r") as f:
            r = json.load(f)

        b = r["baseline_raw"]
        s = r["reid_stable"]
        x = r["reid_extra"]

        clip = os.path.basename(fp).replace("_eval.json", "")
        rows.append({
            "clip": clip,
            "baseline_unique_ids": b["unique_ids"],
            "reid_stable_unique_ids": s["unique_ids"],
            "delta_unique_ids": s["unique_ids"] - b["unique_ids"],
            "baseline_mean_track_len": b["mean_track_len"],
            "reid_mean_track_len": s["mean_track_len"],
            "delta_mean_track_len": s["mean_track_len"] - b["mean_track_len"],
            "baseline_long_track_ratio": b["long_track_ratio"],
            "reid_long_track_ratio": s["long_track_ratio"],
            "delta_long_track_ratio": s["long_track_ratio"] - b["long_track_ratio"],
            "recovered_events": x["recovered_events"],
            "raw_to_stable_merge_ratio": x["raw_to_stable_merge_ratio"],
        })

    # Overall averages row
    n = len(rows)
    avg = {"clip": "AVERAGE"}
    for k in rows[0].keys():
        if k == "clip":
            continue
        avg[k] = sum(float(r[k]) for r in rows) / n
    rows.append(avg)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Aggregated {len(files)} reports")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
