"""Build a presentation-ready HTML dashboard for BovineGuard clip results."""

import argparse
import glob
import html
import json
import os
from pathlib import Path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rel(base: Path, target: Path) -> str:
    return os.path.relpath(str(target), str(base))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-dir", default=os.path.join(ROOT, "outputs"))
    p.add_argument("--out-html", default=os.path.join(ROOT, "outputs/dashboard.html"))
    return p.parse_args()


def load_eval(eval_path: Path):
    if not eval_path.exists():
        return None
    with open(eval_path, "r") as f:
        return json.load(f)


def score_clip(report):
    if not report:
        return -999.0
    b = report["baseline_raw"]
    s = report["reid_stable"]
    x = report["reid_extra"]
    # Heuristic ranking: fewer IDs + better continuity + recovered events
    id_gain = b["unique_ids"] - s["unique_ids"]
    mean_gain = s["mean_track_len"] - b["mean_track_len"]
    long_gain = s["long_track_ratio"] - b["long_track_ratio"]
    rec = x.get("recovered_events", 0)
    return id_gain * 3.0 + mean_gain * 0.05 + long_gain * 100.0 + rec * 0.5


def main():
    args = parse_args()
    out_dir = Path(args.outputs_dir)
    out_html = Path(args.out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    clip_evals = sorted(out_dir.glob("clip_*_eval.json"))

    clips = []
    for ev in clip_evals:
        name = ev.stem.replace("_eval", "")
        report = load_eval(ev)

        base_vid     = out_dir / f"{name}_track_baseline.mp4"
        reid_vid     = out_dir / f"{name}_pipeline_reid.mp4"
        # Prefer the enhanced synced compare; fall back to old compare
        synced_vid   = out_dir / f"{name}_synced_compare.mp4"
        compare_vid  = synced_vid if synced_vid.exists() else out_dir / f"{name}_compare.mp4"
        evidence_png = out_dir / f"{name}_evidence.png"

        event_dir  = out_dir / f"{name}_recovery_evidence"
        event_imgs = sorted(event_dir.glob("event_*.png")) if event_dir.exists() else []

        clips.append({
            "name": name,
            "report": report,
            "score": score_clip(report),
            "base_vid":    base_vid    if base_vid.exists()    else None,
            "reid_vid":    reid_vid    if reid_vid.exists()    else None,
            "compare_vid": compare_vid if compare_vid.exists() else None,
            "evidence_png": evidence_png if evidence_png.exists() else None,
            "event_imgs": event_imgs[:6],
        })

    clips.sort(key=lambda c: c["score"], reverse=True)

    css = """
    body { font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; margin: 24px; background: #0e1116; color: #e8edf2; }
    h1, h2, h3 { margin: 0.3em 0; }
    .top { background: #151a22; border: 1px solid #2a3342; padding: 16px; border-radius: 10px; margin-bottom: 20px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .card { background: #151a22; border: 1px solid #2a3342; padding: 14px; border-radius: 10px; margin-bottom: 16px; }
    .kpi { display: inline-block; margin-right: 14px; font-size: 14px; color: #c9d4df; }
    .good { color: #7CFC9A; }
    .warn { color: #ffd479; }
    .bad { color: #ff8a8a; }
    video { width: 100%; max-height: 360px; background: #000; border-radius: 8px; }
    img { width: 100%; border-radius: 8px; border: 1px solid #2a3342; }
    table { width: 100%; border-collapse: collapse; }
    th, td { border-bottom: 1px solid #2a3342; padding: 8px; text-align: left; font-size: 14px; }
    .small { font-size: 12px; color: #9fb0c2; }
    a { color: #9fd3ff; }
    """

    rows = []
    for i, c in enumerate(clips, start=1):
        r = c["report"]
        if r:
            b = r["baseline_raw"]
            s = r["reid_stable"]
            x = r["reid_extra"]
            rows.append(
                f"<tr><td>{i}</td><td>{html.escape(c['name'])}</td><td>{c['score']:.2f}</td><td>{b['unique_ids']}</td><td>{s['unique_ids']}</td><td>{b['mean_track_len']:.2f}</td><td>{s['mean_track_len']:.2f}</td><td>{x.get('recovered_events',0)}</td></tr>"
            )

    sections = []
    for c in clips:
        r = c["report"]
        kpis = "<div class='small'>No eval report found for this clip.</div>"
        if r:
            b = r["baseline_raw"]
            s = r["reid_stable"]
            x = r["reid_extra"]
            id_delta = b["unique_ids"] - s["unique_ids"]
            cls = "good" if id_delta > 0 else ("warn" if id_delta == 0 else "bad")
            kpis = (
                f"<span class='kpi {cls}'>ID reduction: {id_delta}</span>"
                f"<span class='kpi'>Baseline IDs: {b['unique_ids']}</span>"
                f"<span class='kpi'>ReID stable IDs: {s['unique_ids']}</span>"
                f"<span class='kpi'>Recovered events: {x.get('recovered_events',0)}</span>"
                f"<span class='kpi'>Mean len: {b['mean_track_len']:.1f} -> {s['mean_track_len']:.1f}</span>"
            )

        vids = []
        if c["compare_vid"]:
            vids.append(
                f"<div style='grid-column:1/-1'><h4>&#127909; Synced Comparison (Baseline top · Re-ID bottom)</h4>"
                f"<video controls src='{html.escape(rel(out_html.parent, c['compare_vid']))}' "
                f"style='max-height:480px'></video></div>"
            )
        if c["base_vid"]:
            vids.append(f"<div><h4>Baseline only</h4><video controls src='{html.escape(rel(out_html.parent, c['base_vid']))}' style='max-height:300px'></video></div>")
        if c["reid_vid"]:
            vids.append(f"<div><h4>Re-ID only</h4><video controls src='{html.escape(rel(out_html.parent, c['reid_vid']))}' style='max-height:300px'></video></div>")

        evid = ""
        if c["evidence_png"]:
            evid += f"<div><h4>Evidence Sheet</h4><img src='{html.escape(rel(out_html.parent, c['evidence_png']))}'/></div>"
        if c["event_imgs"]:
            evid += "<div><h4>Recovery Events</h4><div class='grid'>"
            for imgp in c["event_imgs"]:
                evid += f"<div><img src='{html.escape(rel(out_html.parent, imgp))}'/></div>"
            evid += "</div></div>"

        sections.append(
            f"""
            <div class='card'>
              <h2>{html.escape(c['name'])}</h2>
              <div>{kpis}</div>
              <div class='grid'>
                {''.join(vids)}
              </div>
              {evid}
            </div>
            """
        )

    html_doc = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset='utf-8'/>
      <title>BovineGuard Dashboard</title>
      <style>{css}</style>
    </head>
    <body>
      <div class='top'>
        <h1>BovineGuard Occlusion-Recovery Dashboard</h1>
        <p class='small'>Use this page for panel presentation: ranked clips, before/after videos, and recovery evidence snapshots.</p>
      </div>

      <div class='card'>
        <h2>Clip Ranking Summary</h2>
        <table>
          <thead>
            <tr>
              <th>Rank</th><th>Clip</th><th>Score</th><th>Baseline IDs</th><th>ReID IDs</th><th>Baseline Mean Len</th><th>ReID Mean Len</th><th>Recovered</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>

      {''.join(sections)}
    </body>
    </html>
    """

    out_html.write_text(html_doc)
    print(f"Saved dashboard: {out_html}")


if __name__ == "__main__":
    main()
