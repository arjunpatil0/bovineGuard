#!/usr/bin/env python3
"""
BovineGuard Phase 5 — Dashboard Builder v2
Generates outputs/dashboard_v2.html from the latest Phase 4 run.

Usage:
    python scripts/build_dashboard_v2.py [--run-dir outputs/run_YYYYMMDD_HHMMSS]
                                         [--video outputs/phase4_v4.mp4]
                                         [--csv outputs/phase4_v4.csv]
                                         [--out outputs/dashboard_v2.html]
"""
import argparse, json, csv, os, glob, sys
from datetime import datetime

# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="",
                   help="Path to run_* directory. Auto-detected if not given.")
    p.add_argument("--video",   default="outputs/phase4_v4.mp4",
                   help="Relative path to annotated video (for <video> tag)")
    p.add_argument("--csv",     default="outputs/phase4_v4.csv")
    p.add_argument("--out",     default="outputs/dashboard_v2.html")
    return p.parse_args()

# ── Data loading ───────────────────────────────────────────────────────────────
def find_latest_run(outputs_dir="outputs"):
    runs = sorted(glob.glob(os.path.join(outputs_dir, "run_*")), reverse=True)
    return runs[0] if runs else None

def load_cow_history(run_dir):
    path = os.path.join(run_dir, "cow_history.json")
    if not os.path.isfile(path):
        return {}
    return json.load(open(path))

def load_alerts(run_dir):
    path = os.path.join(run_dir, "alerts.csv")
    if not os.path.isfile(path):
        return []
    return list(csv.DictReader(open(path)))

def load_pipeline_csv(csv_path):
    if not os.path.isfile(csv_path):
        return []
    return list(csv.DictReader(open(csv_path)))

# ── Aggregate stats ────────────────────────────────────────────────────────────
def aggregate(history, alerts, pipeline_rows):
    cows = []
    for cow_id, d in history.items():
        tl = d["timeline"]
        risk_vals  = [e["risk_score"]    for e in tl if e.get("risk_score")    is not None]
        dist_vals  = [e["distress_score"] for e in tl if e.get("distress_score") is not None]
        tail_vals  = [e["tail_angle"]    for e in tl if e.get("tail_angle")    is not None]
        move_vals  = [e["movement_score"] for e in tl if e.get("movement_score") is not None]
        head_vals  = [e["head_drop"]     for e in tl if e.get("head_drop")     is not None]
        cows.append({
            "id":             cow_id,
            "total_frames":   d["total_frames"],
            "dominant_beh":   d["dominant_behaviour"],
            "max_distress":   d["max_distress_score"],
            "alert_count":    d["alert_count"],
            "risk_mean":      round(sum(risk_vals)/max(1,len(risk_vals)),  3),
            "risk_max":       round(max(risk_vals,  default=0), 3),
            "dist_mean":      round(sum(dist_vals)/max(1,len(dist_vals)),  3),
            "tail_mean":      round(sum(tail_vals)/max(1,len(tail_vals)),  3) if tail_vals  else None,
            "move_mean":      round(sum(move_vals)/max(1,len(move_vals)),  4) if move_vals  else None,
            "head_mean":      round(sum(head_vals)/max(1,len(head_vals)),  3) if head_vals  else None,
            "timeline":       tl,
        })
    # Behaviour distribution from pipeline CSV
    beh_counts = {}
    for r in pipeline_rows:
        b = r.get("behaviour","unknown")
        beh_counts[b] = beh_counts.get(b, 0) + 1
    return cows, beh_counts

# ── HTML builder ───────────────────────────────────────────────────────────────
def risk_color(score):
    if score is None: return "#6b7280"
    if score >= 0.65: return "#ef4444"
    if score >= 0.35: return "#f59e0b"
    return "#22c55e"

def risk_label(score):
    if score is None: return "—"
    if score >= 0.65: return "HIGH"
    if score >= 0.35: return "MEDIUM"
    return "LOW"

def build_html(cows, beh_counts, alerts, video_path, run_dir, csv_path):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_cows    = len(cows)
    n_alerts  = len(alerts)
    max_risk  = max((c["risk_max"] for c in cows), default=0)
    vid_rel   = os.path.relpath(video_path, os.path.dirname(args.out)) if os.path.isfile(video_path) else ""
    run_label = os.path.basename(run_dir) if run_dir else "unknown"

    # Build per-cow chart data
    chart_datasets = []
    COLORS = ["#6366f1","#22d3ee","#f59e0b","#a78bfa","#34d399"]
    for ci, cow in enumerate(cows):
        tl = cow["timeline"]
        col = COLORS[ci % len(COLORS)]
        frames    = [e["frame"]        for e in tl]
        risks     = [e["risk_score"]   for e in tl]
        distress  = [e["distress_score"] for e in tl]
        tails     = [e["tail_angle"]   for e in tl]
        heads     = [e["head_drop"]    for e in tl]
        moves     = [e["movement_score"] for e in tl]
        chart_datasets.append({
            "cow_id":  cow["id"],
            "col":     col,
            "frames":  frames,
            "risk":    risks,
            "distress": distress,
            "tail":    tails,
            "head":    heads,
            "move":    moves,
        })

    chart_json = json.dumps(chart_datasets)
    beh_json   = json.dumps(beh_counts)
    alert_json = json.dumps(alerts)

    # KPI cards
    kpi_html = ""
    for cow in cows:
        rc = risk_color(cow["risk_max"])
        rl = risk_label(cow["risk_max"])
        kpi_html += f"""
        <div class="kpi-card">
          <div class="kpi-id">{cow['id']}</div>
          <div class="kpi-row"><span class="kpi-label">Dominant</span><span class="kpi-val">{cow['dominant_beh'].replace('_',' ').title()}</span></div>
          <div class="kpi-row"><span class="kpi-label">Frames</span><span class="kpi-val">{cow['total_frames']}</span></div>
          <div class="kpi-row"><span class="kpi-label">Risk</span><span class="kpi-val" style="color:{rc};font-weight:700">{rl} ({cow['risk_max']:.2f})</span></div>
          <div class="kpi-row"><span class="kpi-label">Distress</span><span class="kpi-val">{cow['dist_mean']:.3f} avg / {cow['max_distress']:.3f} max</span></div>
          {'<div class="kpi-row"><span class="kpi-label">Tail angle</span><span class="kpi-val">' + f"{cow['tail_mean']:.3f}" + ' avg</span></div>' if cow['tail_mean'] is not None else ''}
          {'<div class="kpi-row"><span class="kpi-label">Head drop</span><span class="kpi-val">' + f"{cow['head_mean']:.3f}" + ' avg</span></div>' if cow['head_mean'] is not None else ''}
          {'<div class="kpi-row"><span class="kpi-label">Movement</span><span class="kpi-val">' + f"{cow['move_mean']:.4f}" + ' avg</span></div>' if cow['move_mean'] is not None else ''}
          <div class="kpi-row"><span class="kpi-label">Alerts</span><span class="kpi-val">{cow['alert_count']}</span></div>
        </div>"""

    # Alert rows
    alert_rows = ""
    if alerts:
        for a in alerts:
            alert_rows += f"<tr><td>{a.get('timestamp_sec','')}</td><td>{a.get('stable_id','')}</td><td>{a.get('alert_type','')}</td><td>{a.get('distress_score','')}</td><td>{a.get('description','')}</td></tr>"
    else:
        alert_rows = "<tr><td colspan='5' style='text-align:center;color:#6b7280'>No alerts in this run</td></tr>"

    video_block = ""
    if vid_rel:
        video_block = f"""
        <div class="section-label">📹 Annotated Output — {os.path.basename(video_path)}</div>
        <video controls class="main-video">
          <source src="{vid_rel}" type="video/mp4">
          Video not found — make sure dashboard is opened from the outputs/ directory.
        </video>"""
    else:
        video_block = f"<div class='no-video'>Video not found: {video_path}</div>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BovineGuard v2 — Distress Intelligence Dashboard</title>
<meta name="description" content="BovineGuard real-time cattle distress monitoring: tracking, pose analysis, risk fusion, and behaviour logging.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  :root {{
    --bg:       #080c14;
    --surface1: #0f1623;
    --surface2: #151e2e;
    --border:   #1e2d42;
    --text1:    #e2eaf5;
    --text2:    #8ba0bc;
    --accent:   #6366f1;
    --good:     #22c55e;
    --warn:     #f59e0b;
    --danger:   #ef4444;
    --cyan:     #22d3ee;
  }}
  body {{ font-family:'Inter',sans-serif; background:var(--bg); color:var(--text1); min-height:100vh; }}
  /* ── Header ── */
  .header {{
    background: linear-gradient(135deg, #0f1623 0%, #101828 100%);
    border-bottom: 1px solid var(--border);
    padding: 18px 32px;
    display: flex; align-items: center; justify-content: space-between;
  }}
  .header-left {{ display:flex; align-items:center; gap:14px; }}
  .logo-icon {{ font-size:32px; }}
  .header h1 {{ font-size:22px; font-weight:700; letter-spacing:-0.5px;
    background: linear-gradient(90deg,#e2eaf5,#6366f1); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }}
  .header .sub {{ font-size:12px; color:var(--text2); margin-top:2px; }}
  .badge {{ background:var(--surface2); border:1px solid var(--border); border-radius:20px;
    padding:4px 12px; font-size:11px; font-weight:600; color:var(--text2); }}
  .badge.green {{ border-color:#166534; color:var(--good); }}
  .run-info {{ font-family:'JetBrains Mono',monospace; font-size:11px; color:var(--text2); text-align:right; }}
  /* ── Layout ── */
  .main {{ display:grid; grid-template-columns:340px 1fr; gap:0; min-height:calc(100vh - 70px); }}
  .sidebar {{ background:var(--surface1); border-right:1px solid var(--border); padding:24px 20px;
    display:flex; flex-direction:column; gap:20px; overflow-y:auto; }}
  .content {{ padding:24px; display:flex; flex-direction:column; gap:20px; overflow-y:auto; }}
  /* ── Cards ── */
  .card {{ background:var(--surface2); border:1px solid var(--border); border-radius:12px; padding:18px; }}
  .card-title {{ font-size:13px; font-weight:600; color:var(--text2); text-transform:uppercase;
    letter-spacing:0.8px; margin-bottom:14px; display:flex; align-items:center; gap:8px; }}
  .card-title::before {{ content:''; width:3px; height:14px; background:var(--accent); border-radius:2px; display:inline-block; }}
  /* ── KPI Card ── */
  .kpi-card {{ background:var(--surface2); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi-id {{ font-size:16px; font-weight:700; color:var(--cyan); margin-bottom:10px;
    font-family:'JetBrains Mono',monospace; }}
  .kpi-row {{ display:flex; justify-content:space-between; align-items:center;
    padding:4px 0; border-bottom:1px solid rgba(255,255,255,0.04); }}
  .kpi-row:last-child {{ border-bottom:none; }}
  .kpi-label {{ font-size:12px; color:var(--text2); }}
  .kpi-val {{ font-size:12px; font-weight:600; font-family:'JetBrains Mono',monospace; }}
  /* ── System summary ── */
  .summary-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
  .summary-item {{ background:var(--surface1); border:1px solid var(--border); border-radius:8px;
    padding:12px; text-align:center; }}
  .summary-num {{ font-size:28px; font-weight:700; line-height:1;
    font-family:'JetBrains Mono',monospace; }}
  .summary-label {{ font-size:11px; color:var(--text2); margin-top:4px; }}
  /* ── Video ── */
  .main-video {{ width:100%; border-radius:10px; background:#000; border:1px solid var(--border); display:block; }}
  .no-video {{ background:var(--surface1); border:1px dashed var(--border); border-radius:10px;
    padding:40px; text-align:center; color:var(--text2); font-size:13px; }}
  .section-label {{ font-size:12px; font-weight:600; color:var(--text2); margin-bottom:8px;
    text-transform:uppercase; letter-spacing:0.6px; }}
  /* ── Charts ── */
  .chart-wrap {{ position:relative; height:220px; }}
  .chart-wrap-sm {{ position:relative; height:160px; }}
  /* ── Chart grid ── */
  .chart-row {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  /* ── Alert table ── */
  .alert-table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  .alert-table th {{ background:var(--surface1); color:var(--text2); font-weight:600;
    font-size:11px; text-transform:uppercase; letter-spacing:0.6px;
    padding:10px 12px; border-bottom:1px solid var(--border); text-align:left; }}
  .alert-table td {{ padding:9px 12px; border-bottom:1px solid rgba(255,255,255,0.04); }}
  .alert-table tr:last-child td {{ border-bottom:none; }}
  /* ── Pose pills ── */
  .pose-pills {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:4px; }}
  .pill {{ background:rgba(99,102,241,0.12); border:1px solid rgba(99,102,241,0.3);
    border-radius:20px; padding:3px 10px; font-size:11px; font-weight:600;
    font-family:'JetBrains Mono',monospace; color:#a5b4fc; }}
  .pill.good {{ background:rgba(34,197,94,0.1); border-color:rgba(34,197,94,0.3); color:#86efac; }}
  .pill.warn {{ background:rgba(245,158,11,0.1); border-color:rgba(245,158,11,0.3); color:#fcd34d; }}
  .pill.danger {{ background:rgba(239,68,68,0.1); border-color:rgba(239,68,68,0.3); color:#fca5a5; }}
  /* ── Feature chart tabs ── */
  .tab-bar {{ display:flex; gap:6px; margin-bottom:12px; flex-wrap:wrap; }}
  .tab {{ padding:5px 12px; border-radius:6px; font-size:12px; font-weight:600; cursor:pointer;
    border:1px solid var(--border); background:var(--surface1); color:var(--text2);
    transition:all 0.15s; user-select:none; }}
  .tab.active {{ background:var(--accent); border-color:var(--accent); color:#fff; }}
  /* ── Scrollbar ── */
  ::-webkit-scrollbar {{ width:5px; }}
  ::-webkit-scrollbar-track {{ background:var(--surface1); }}
  ::-webkit-scrollbar-thumb {{ background:var(--border); border-radius:3px; }}
  /* ── Risk gauge ── */
  .gauge-wrap {{ display:flex; align-items:center; gap:16px; }}
  .gauge-bar {{ flex:1; height:10px; background:var(--surface1); border-radius:5px; overflow:hidden; }}
  .gauge-fill {{ height:100%; border-radius:5px; transition:width 0.5s;
    background: linear-gradient(90deg, #22c55e, #f59e0b 50%, #ef4444); }}
  @media(max-width:900px){{ .main{{grid-template-columns:1fr;}} .chart-row{{grid-template-columns:1fr;}} }}
</style>
</head>
<body>

<!-- ── Header ── -->
<header class="header">
  <div class="header-left">
    <span class="logo-icon">🐄</span>
    <div>
      <h1>BovineGuard v2 — Distress Intelligence</h1>
      <div class="sub">Tracking · Behaviour · Pose · Risk Fusion · Alerts</div>
    </div>
  </div>
  <div style="display:flex;gap:10px;align-items:center;">
    <span class="badge green">Phases 0–4 ✓</span>
    <span class="badge">pose mAP50 90.6%</span>
    <div class="run-info">Run: {run_label}<br>{now}</div>
  </div>
</header>

<!-- ── Main ── -->
<div class="main">

  <!-- ── Sidebar ── -->
  <aside class="sidebar">

    <!-- System summary -->
    <div class="card">
      <div class="card-title">System Summary</div>
      <div class="summary-grid">
        <div class="summary-item">
          <div class="summary-num" style="color:var(--cyan)">{n_cows}</div>
          <div class="summary-label">Cows Tracked</div>
        </div>
        <div class="summary-item">
          <div class="summary-num" style="color:{risk_color(max_risk)}">{risk_label(max_risk)}</div>
          <div class="summary-label">Peak Risk</div>
        </div>
        <div class="summary-item">
          <div class="summary-num" style="color:{'var(--danger)' if n_alerts>0 else 'var(--good)'}">{n_alerts}</div>
          <div class="summary-label">Alerts</div>
        </div>
        <div class="summary-item">
          <div class="summary-num" style="color:var(--accent)">{round(max_risk,2)}</div>
          <div class="summary-label">Max Risk Score</div>
        </div>
      </div>
    </div>

    <!-- Cow KPIs -->
    {kpi_html}

    <!-- Pose model info -->
    <div class="card">
      <div class="card-title">Pose Model</div>
      <div class="kpi-row"><span class="kpi-label">Architecture</span><span class="kpi-val">YOLOv8n-pose</span></div>
      <div class="kpi-row"><span class="kpi-label">Keypoints</span><span class="kpi-val">12 / cow</span></div>
      <div class="kpi-row"><span class="kpi-label">box mAP@50</span><span class="kpi-val" style="color:var(--good)">97.5%</span></div>
      <div class="kpi-row"><span class="kpi-label">pose mAP@50</span><span class="kpi-val" style="color:var(--good)">90.6%</span></div>
      <div class="kpi-row"><span class="kpi-label">Train images</span><span class="kpi-val">139</span></div>
      <div class="kpi-row"><span class="kpi-label">Val images</span><span class="kpi-val">42</span></div>
      <div style="margin-top:10px">
        <div class="pose-pills">
          <span class="pill">Nose</span><span class="pill">R-Eye</span><span class="pill">L-Eye</span>
          <span class="pill">Neck</span><span class="pill">LF-Hoof</span><span class="pill">RF-Hoof</span>
          <span class="pill">LB-Hoof</span><span class="pill">RB-Hoof</span>
          <span class="pill">Backbone</span><span class="pill">Tail-Root</span>
          <span class="pill">BP-Ctr</span><span class="pill">Stomach</span>
        </div>
      </div>
    </div>

    <!-- Risk fusion weights -->
    <div class="card">
      <div class="card-title">Risk Fusion</div>
      <div class="kpi-row"><span class="kpi-label">Visual distress</span><span class="kpi-val" style="color:var(--accent)">60%</span></div>
      <div class="kpi-row"><span class="kpi-label">Pose score</span><span class="kpi-val" style="color:var(--cyan)">20%</span></div>
      <div class="kpi-row"><span class="kpi-label">Temporal trend</span><span class="kpi-val" style="color:var(--warn)">20%</span></div>
      <div style="margin-top:12px">
        <div style="font-size:11px;color:var(--text2);margin-bottom:6px">Thresholds</div>
        <div class="pose-pills">
          <span class="pill good">LOW &lt; 0.35</span>
          <span class="pill warn">MED 0.35–0.65</span>
          <span class="pill danger">HIGH ≥ 0.65</span>
        </div>
      </div>
    </div>

  </aside>

  <!-- ── Content ── -->
  <main class="content">

    <!-- Video -->
    <div class="card">
      {video_block}
    </div>

    <!-- Risk + Distress timeline -->
    <div class="card">
      <div class="card-title">Risk &amp; Distress Timeline</div>
      <div class="chart-wrap">
        <canvas id="riskChart"></canvas>
      </div>
    </div>

    <!-- Pose features -->
    <div class="card">
      <div class="card-title">Pose Feature Timeline</div>
      <div class="tab-bar">
        <div class="tab active" onclick="switchPoseChart('tail',this)">🐄 Tail Angle</div>
        <div class="tab" onclick="switchPoseChart('head',this)">⬇ Head Drop</div>
        <div class="tab" onclick="switchPoseChart('move',this)">🦶 Movement</div>
      </div>
      <div class="chart-wrap">
        <canvas id="poseChart"></canvas>
      </div>
    </div>

    <!-- Behaviour + alert row -->
    <div class="chart-row">

      <!-- Behaviour distribution -->
      <div class="card">
        <div class="card-title">Behaviour Distribution</div>
        <div class="chart-wrap-sm">
          <canvas id="behChart"></canvas>
        </div>
      </div>

      <!-- Risk histogram -->
      <div class="card">
        <div class="card-title">Risk Score Distribution</div>
        <div class="chart-wrap-sm">
          <canvas id="riskHistChart"></canvas>
        </div>
      </div>

    </div>

    <!-- Alert log -->
    <div class="card">
      <div class="card-title">Alert Log</div>
      <table class="alert-table">
        <thead>
          <tr>
            <th>Time (s)</th><th>Cow</th><th>Type</th><th>Distress</th><th>Description</th>
          </tr>
        </thead>
        <tbody>{alert_rows}</tbody>
      </table>
    </div>

  </main>
</div>

<script>
// ── Data ──────────────────────────────────────────────────────────────────────
const DATASETS  = {chart_json};
const BEH_DATA  = {beh_json};
const ALERTS    = {alert_json};

const CHART_DEFAULTS = {{
  responsive: true,
  maintainAspectRatio: false,
  plugins: {{
    legend: {{ labels: {{ color:'#8ba0bc', font:{{ size:11 }} }} }},
    tooltip: {{ backgroundColor:'#0f1623', borderColor:'#1e2d42', borderWidth:1,
                titleColor:'#e2eaf5', bodyColor:'#8ba0bc' }},
  }},
  scales: {{
    x: {{ ticks:{{ color:'#6b7280', font:{{size:10}} }}, grid:{{ color:'rgba(255,255,255,0.04)' }} }},
    y: {{ ticks:{{ color:'#6b7280', font:{{size:10}} }}, grid:{{ color:'rgba(255,255,255,0.04)' }} }},
  }},
}};

// ── Risk + Distress timeline ──────────────────────────────────────────────────
(function() {{
  const ctx = document.getElementById('riskChart').getContext('2d');
  const riskDs = [], distDs = [];
  DATASETS.forEach(d => {{
    riskDs.push({{
      label: d.cow_id + ' Risk',
      data: d.frames.map((f,i) => ({{ x:f, y:d.risk[i] }})),
      borderColor: d.col, backgroundColor: d.col+'22',
      borderWidth: 1.5, pointRadius: 0, fill: true, tension: 0.3,
    }});
    distDs.push({{
      label: d.cow_id + ' Distress',
      data: d.frames.map((f,i) => ({{ x:f, y:d.distress[i] }})),
      borderColor: d.col+'99', borderDash: [4,3],
      borderWidth: 1.2, pointRadius: 0, fill: false, tension: 0.3,
    }});
  }});
  // Threshold lines
  const allFrames = DATASETS.length ? DATASETS[0].frames : [0,1];
  const threshLow = {{ label:'LOW threshold', data: allFrames.map(f=>({{x:f,y:0.35}})),
    borderColor:'#22c55e44', borderDash:[6,4], borderWidth:1, pointRadius:0, fill:false }};
  const threshHigh = {{ label:'HIGH threshold', data: allFrames.map(f=>({{x:f,y:0.65}})),
    borderColor:'#ef444444', borderDash:[6,4], borderWidth:1, pointRadius:0, fill:false }};

  new Chart(ctx, {{
    type:'line',
    data: {{ datasets: [...riskDs, ...distDs, threshLow, threshHigh] }},
    options: {{ ...CHART_DEFAULTS,
      scales: {{
        x: {{ type:'linear', title:{{ display:true, text:'Frame', color:'#6b7280', font:{{size:11}} }},
              ticks:{{ color:'#6b7280', font:{{size:10}} }}, grid:{{ color:'rgba(255,255,255,0.04)' }} }},
        y: {{ min:0, max:1, title:{{ display:true, text:'Score', color:'#6b7280', font:{{size:11}} }},
              ticks:{{ color:'#6b7280', font:{{size:10}} }}, grid:{{ color:'rgba(255,255,255,0.04)' }} }},
      }},
    }},
  }});
}})();

// ── Pose timeline ─────────────────────────────────────────────────────────────
let poseChartInst = null;
function buildPoseData(field) {{
  return DATASETS.map(d => {{
    const vals = field === 'tail'  ? d.tail  :
                 field === 'head'  ? d.head  : d.move;
    return {{
      label: d.cow_id + ' ' + (field==='tail'?'Tail Angle':field==='head'?'Head Drop':'Movement'),
      data: d.frames.map((f,i) => ({{ x:f, y:vals[i] }})),
      borderColor: d.col, backgroundColor: d.col+'22',
      borderWidth: 1.5, pointRadius: 0, fill: field!=='move', tension: 0.4,
    }};
  }});
}}
function switchPoseChart(field, el) {{
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  el.classList.add('active');
  if (poseChartInst) poseChartInst.destroy();
  const ctx = document.getElementById('poseChart').getContext('2d');
  poseChartInst = new Chart(ctx, {{
    type: 'line',
    data: {{ datasets: buildPoseData(field) }},
    options: {{ ...CHART_DEFAULTS,
      scales: {{
        x: {{ type:'linear', title:{{ display:true, text:'Frame', color:'#6b7280', font:{{size:11}} }},
              ticks:{{ color:'#6b7280', font:{{size:10}} }}, grid:{{ color:'rgba(255,255,255,0.04)' }} }},
        y: {{ min:0, max:1, ticks:{{ color:'#6b7280', font:{{size:10}} }}, grid:{{ color:'rgba(255,255,255,0.04)' }} }},
      }},
    }},
  }});
}}
switchPoseChart('tail', document.querySelector('.tab'));

// ── Behaviour donut ───────────────────────────────────────────────────────────
(function() {{
  const labels = Object.keys(BEH_DATA);
  const values = Object.values(BEH_DATA);
  const COLS = ['#6366f1','#22d3ee','#f59e0b','#34d399','#a78bfa','#fb7185'];
  new Chart(document.getElementById('behChart').getContext('2d'), {{
    type: 'doughnut',
    data: {{ labels, datasets: [{{ data:values, backgroundColor: COLS.map(c=>c+'cc'),
      borderColor: COLS, borderWidth:1.5, hoverOffset:4 }}] }},
    options: {{ responsive:true, maintainAspectRatio:false, cutout:'65%',
      plugins: {{ legend:{{ position:'right', labels:{{ color:'#8ba0bc', font:{{size:11}}, boxWidth:12, padding:10 }} }},
                 tooltip:{{ backgroundColor:'#0f1623', borderColor:'#1e2d42', borderWidth:1,
                           titleColor:'#e2eaf5', bodyColor:'#8ba0bc' }} }} }},
  }});
}})();

// ── Risk histogram ────────────────────────────────────────────────────────────
(function() {{
  const bins = [0,0,0,0,0,0,0,0,0,0]; // 0-0.1, 0.1-0.2, ..., 0.9-1.0
  DATASETS.forEach(d => d.risk.forEach(v => {{
    if (v != null) {{ const b = Math.min(9, Math.floor(v*10)); bins[b]++; }}
  }}));
  const labels = bins.map((_,i) => (i/10).toFixed(1)+'-'+(i/10+0.1).toFixed(1));
  const cols = bins.map((_,i) => i<3?'#22c55ecc': i<6?'#f59e0bcc':'#ef4444cc');
  new Chart(document.getElementById('riskHistChart').getContext('2d'), {{
    type: 'bar',
    data: {{ labels, datasets: [{{ label:'Frames', data:bins, backgroundColor:cols,
      borderColor:cols, borderWidth:1, borderRadius:4 }}] }},
    options: {{ responsive:true, maintainAspectRatio:false,
      plugins: {{ legend:{{ display:false }},
                 tooltip:{{ backgroundColor:'#0f1623', borderColor:'#1e2d42', borderWidth:1,
                           titleColor:'#e2eaf5', bodyColor:'#8ba0bc' }} }},
      scales: {{
        x: {{ ticks:{{ color:'#6b7280', font:{{size:9}} }}, grid:{{ display:false }} }},
        y: {{ ticks:{{ color:'#6b7280', font:{{size:10}} }}, grid:{{ color:'rgba(255,255,255,0.04)' }} }},
      }},
    }},
  }});
}})();
</script>
</body>
</html>"""

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()

    run_dir = args.run_dir or find_latest_run()
    if not run_dir:
        print("[ERROR] No run_* directory found in outputs/. Run the pipeline first.")
        sys.exit(1)
    print(f"[Dashboard] Using run dir: {run_dir}")

    history      = load_cow_history(run_dir)
    alerts       = load_alerts(run_dir)
    pipeline_csv = load_pipeline_csv(args.csv)

    cows, beh_counts = aggregate(history, alerts, pipeline_csv)

    html = build_html(cows, beh_counts, alerts, args.video, run_dir, args.csv)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[Dashboard] Saved: {args.out}")
    print(f"[Dashboard] Cows: {len(cows)}  Alerts: {len(alerts)}  Behaviour classes: {len(beh_counts)}")
    print(f"[Dashboard] Open in browser: open {args.out}")
