"""
BovineGuard — Live Streaming Streamlit App
==========================================
State machine (idle → processing → done) prevents any widget interaction
from re-running the ML pipeline.

Audio alerts use macOS afplay (system sound) via a background thread —
zero browser dependency, always works.
"""

import os, sys, tempfile, subprocess, threading
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

SCRIPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
sys.path.insert(0, SCRIPT_DIR)

from pipeline_engine import PipelineEngine, PipelineConfig  # noqa: E402

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BovineGuard Demo",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styles ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background-color:#f0f8ff;}
.metric-card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;
  padding:18px 12px;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,.06);}
.metric-value{font-size:2rem;font-weight:700;color:#6366f1;}
.metric-label{font-size:.78rem;color:#64748b;text-transform:uppercase;
  letter-spacing:.06em;margin-top:4px;}
.cow-card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;
  padding:12px;margin:6px 0;}
.cow-card.selected{border-color:#6366f1;box-shadow:0 0 0 2px #6366f140;}
.alert-badge{background:#fef2f2;border:1px solid #fca5a5;border-left:4px solid #ef4444;
  border-radius:6px;padding:8px 12px;margin:4px 0;font-size:.82rem;color:#b91c1c;}
.sec{font-size:.85rem;font-weight:600;color:#374151;margin-bottom:6px;
  text-transform:uppercase;letter-spacing:.05em;}
</style>
""", unsafe_allow_html=True)

# ── System audio alert (macOS afplay) ─────────────────────────────────────────
# Runs in a daemon background thread — survives Streamlit reruns.
# stop_event is module-level so it persists across reruns.
_alarm_stop   = threading.Event()
_alarm_thread = None
SYSTEM_SOUND  = "/System/Library/Sounds/Sosumi.aiff"

def _alarm_loop(stop_event):
    while not stop_event.is_set():
        try:
            subprocess.run(["afplay", SYSTEM_SOUND], check=False)
        except Exception:
            pass
        stop_event.wait(timeout=1.0)

def start_alarm():
    global _alarm_stop, _alarm_thread
    _alarm_stop.clear()
    if _alarm_thread is None or not _alarm_thread.is_alive():
        _alarm_thread = threading.Thread(
            target=_alarm_loop, args=(_alarm_stop,), daemon=True
        )
        _alarm_thread.start()

def stop_alarm_audio():
    _alarm_stop.set()

# ── Session state defaults ─────────────────────────────────────────────────────
for k, v in dict(
    app_state      = "idle",
    video_path     = None,
    frame_step     = 1,
    cow_history    = {},
    all_alerts     = [],
    last_frame_rgb = None,
    last_crops     = {},
    last_cows      = [],
    peak_distress  = 0.0,
    alarm_active   = False,
    detail_sel_cow = "Select a cow…",
).items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Cached engine ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading BovineGuard models…")
def get_engine():
    base = os.path.dirname(os.path.abspath(__file__))
    cfg = PipelineConfig(
        yolo_weights     = os.path.join(base, "yolov8m.pt"),
        reid_checkpoint  = os.path.join(base, "models/reid_best.pth"),
        behaviour_model  = os.path.join(base, "outputs_efficientnet/phase2_best.keras"),
        class_names_path = os.path.join(base, "outputs_efficientnet/class_names.json"),
        distress_model   = os.path.join(base, "models/distress_binary_best.keras"),
        tracker_config   = os.path.join(base, "scripts/bytetrack_bovineguard.yaml"),
        log_dir          = os.path.join(base, "outputs/live_run"),
        yolo_imgsz=1280, det_conf=0.35, box_smooth_alpha=0.82, min_track_frames=3,
    )
    e = PipelineEngine(cfg)
    e.load_models()
    return e

engine = get_engine()

# ── UI helpers ─────────────────────────────────────────────────────────────────
def metric_html(val, label, color="#6366f1"):
    return (f'<div class="metric-card">'
            f'<div class="metric-value" style="color:{color}">{val}</div>'
            f'<div class="metric-label">{label}</div></div>')

def render_kpis(cols, n_cows, n_alerts, peak_ds, fps):
    risk = "#ef4444" if peak_ds>=0.85 else "#f59e0b" if peak_ds>=0.65 else "#22c55e"
    cols[0].markdown(metric_html(n_cows,  "Cows Tracked"), unsafe_allow_html=True)
    cols[1].markdown(metric_html(n_alerts,"Total Alerts","#ef4444"), unsafe_allow_html=True)
    cols[2].markdown(metric_html(f"{peak_ds:.2f}","Peak Distress",risk), unsafe_allow_html=True)
    cols[3].markdown(metric_html(f"{fps:.1f}" if fps else "—","Proc FPS"), unsafe_allow_html=True)

def cow_card_html(cow, sel_sid=None):
    ds = cow.distress_score
    c  = "#ef4444" if ds>=0.85 else "#f59e0b" if ds>=0.65 else "#22c55e"
    ic = "🔴" if ds>=0.85 else "🟡" if ds>=0.65 else "🟢"
    s  = "selected" if (sel_sid and cow.stable_id==sel_sid) else ""
    return (f'<div class="cow-card {s}">'
            f'{ic} <b>Cow #{cow.stable_id}</b>'
            f'<span style="float:right;color:{c};font-weight:700">{ds:.2f}</span><br>'
            f'<small style="color:#64748b">{cow.behaviour.replace("_"," ").title()}'
            f' · {cow.behaviour_conf:.0%}'
            f'{"&nbsp;·&nbsp;🔁 Recovered" if cow.is_recovered else ""}</small>'
            f'<div style="background:#f1f5f9;border-radius:4px;height:5px;margin-top:6px;">'
            f'<div style="background:{c};width:{int(ds*100)}%;height:5px;border-radius:4px;"></div>'
            f'</div></div>')

def alert_log_html(alerts):
    if not alerts:
        return "<small style='color:#94a3b8'>No alerts yet.</small>"
    html = ""
    for a in alerts[-12:][::-1]:
        html += (f'<div class="alert-badge">⚠ <b>Cow #{a.get("stable_id","?")}</b> — '
                 f'{a.get("alert_level","ALERT")} · dist={float(a.get("distress_score",0)):.2f}'
                 f'<br><small style="color:#9ca3af">{a.get("time_in_video","")}</small></div>')
    return html

def distress_chart(cow_history, selected="All Cows"):
    rows = []
    for sid, hist in cow_history.items():
        if selected != "All Cows":
            try:
                if sid != int(selected.replace("Cow #", "")):
                    continue
            except Exception:
                pass
        for h in hist[-300:]:
            rows.append({"Frame": h["frame"], "Distress": h["distress_score"], "Cow": f"#{sid}"})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    base = alt.Chart(df).mark_line(interpolate="monotone", strokeWidth=2).encode(
        x=alt.X("Frame:Q", title="Frame"),
        y=alt.Y("Distress:Q", scale=alt.Scale(domain=[0,1]), title="Score"),
        color=alt.Color("Cow:N", legend=alt.Legend(title="Cow")),
        tooltip=["Frame:Q","Distress:Q","Cow:N"],
    ).properties(height=220)
    wl = alt.Chart(pd.DataFrame({"y":[0.65]})).mark_rule(strokeDash=[4,4],color="#f59e0b").encode(y="y")
    cl = alt.Chart(pd.DataFrame({"y":[0.85]})).mark_rule(strokeDash=[4,4],color="#ef4444").encode(y="y")
    return base + wl + cl

def behaviour_bar(cows):
    if not cows:
        return None
    cnt = defaultdict(int)
    for c in cows:
        cnt[c.behaviour.replace("_"," ").title()] += 1
    df = pd.DataFrame({"Behaviour": list(cnt.keys()), "Count": list(cnt.values())})
    return alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Behaviour:N", sort="-y", axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("Count:Q"),
        color=alt.Color("Behaviour:N", legend=None, scale=alt.Scale(scheme="tableau10")),
        tooltip=["Behaviour","Count"],
    ).properties(height=160)


# ══════════════════════════════════════════════════════════════════════════════
# STATE: idle
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.app_state == "idle":
    st.title("🐄 BovineGuard  ·  Live Demo")
    st.caption("Upload a video clip then click **▶ Run Pipeline**.")
    st.divider()

    with st.sidebar:
        st.header("📂 Upload Video")
        up = st.file_uploader("Choose a clip", type=["mp4","mov","avi","mkv"])
        st.divider()
        fs = st.slider("Frame step", 1, 4, 1,
                       help="1 = every frame (slowest/best), 4 = fastest")
        run = st.button("▶ Run Pipeline", type="primary", disabled=(up is None))

    if up and run:
        suffix = os.path.splitext(up.name)[1]
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(up.read()); tmp.flush()
        st.session_state.video_path    = tmp.name
        st.session_state.frame_step    = fs
        st.session_state.app_state     = "processing"
        st.session_state.cow_history   = {}
        st.session_state.all_alerts    = []
        st.session_state.last_frame_rgb= None
        st.session_state.last_crops    = {}
        st.session_state.last_cows     = []
        st.session_state.peak_distress = 0.0
        st.session_state.alarm_active  = False
        st.session_state.detail_sel_cow= "Select a cow…"
        stop_alarm_audio()
        st.rerun()
    elif up is None:
        st.info("👈 Upload a video in the sidebar to begin.")


# ══════════════════════════════════════════════════════════════════════════════
# STATE: processing  — NO interactive widgets (any widget causes a rerun)
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.app_state == "processing":
    st.markdown("# 🐄 BovineGuard  ·  <span style='color:#64748b;font-size:.9rem'>Processing…</span>",
                unsafe_allow_html=True)
    st.divider()

    kpi_ph = [c.empty() for c in st.columns(4)]
    main_col, right_col = st.columns([13, 9], gap="medium")
    with main_col:
        st.markdown('<div class="sec">📹 Live Feed</div>', unsafe_allow_html=True)
        frame_ph = st.empty()
        prog_ph  = st.progress(0)
    with right_col:
        st.markdown('<div class="sec">📈 Distress</div>', unsafe_allow_html=True)
        chart_ph = st.empty()
        st.markdown('<div class="sec" style="margin-top:14px">🚨 Alerts</div>', unsafe_allow_html=True)
        alert_ph = st.empty()
        st.markdown('<div class="sec" style="margin-top:14px">🐄 Cows</div>', unsafe_allow_html=True)
        cows_ph  = st.empty()

    engine.reset()
    cap   = cv2.VideoCapture(st.session_state.video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step  = st.session_state.frame_step
    raw_idx = 0
    rgb = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            raw_idx += 1
            if (raw_idx % step) != 0:
                continue

            result = engine.process_frame(frame)

            if result.cows:
                fp = max(c.distress_score for c in result.cows)
                st.session_state.peak_distress = max(st.session_state.peak_distress, fp)
                st.session_state.last_cows = result.cows

            # Fire alarm on first alert
            if result.alerts and not st.session_state.alarm_active:
                st.session_state.alarm_active = True
                start_alarm()

            rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
            frame_ph.image(rgb, use_container_width=True)  # noqa

            if result.frame_idx % 6 == 0 or result.alerts:
                render_kpis(kpi_ph, len(engine.cow_history),
                            len(engine.all_alerts),
                            st.session_state.peak_distress, result.fps)
                alert_ph.markdown(alert_log_html(engine.all_alerts), unsafe_allow_html=True)
                cards = "".join(cow_card_html(c) for c in sorted(
                    result.cows, key=lambda x: x.distress_score, reverse=True)[:8])
                cows_ph.markdown(cards or "<small>No cows yet.</small>", unsafe_allow_html=True)
                ch = distress_chart(engine.cow_history, "All Cows")
                if ch:
                    chart_ph.altair_chart(ch, use_container_width=True)  # noqa

            if total > 0:
                prog_ph.progress(min(raw_idx / total, 1.0))

    finally:
        cap.release()
        engine.finalise()
        st.session_state.cow_history    = dict(engine.cow_history)
        st.session_state.all_alerts     = list(engine.all_alerts)
        st.session_state.last_frame_rgb = rgb
        st.session_state.last_crops     = engine.get_last_crops()
        st.session_state.app_state      = "done"
        prog_ph.progress(1.0)
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# STATE: done — full interactive dashboard, reads only from session_state
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.app_state == "done":
    cow_history = st.session_state.cow_history
    all_alerts  = st.session_state.all_alerts
    last_cows   = st.session_state.last_cows
    last_crops  = st.session_state.last_crops
    peak_ds     = st.session_state.peak_distress

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.success("✅ Processing complete")
        if st.button("🔄 Process Another Video"):
            stop_alarm_audio()
            st.session_state.app_state = "idle"
            st.rerun()
        st.divider()
        st.markdown('<div class="sec">🚨 Alert Log</div>', unsafe_allow_html=True)
        st.markdown(alert_log_html(all_alerts), unsafe_allow_html=True)

    # ── Alarm banner ──────────────────────────────────────────────────────────
    if st.session_state.alarm_active:
        ac1, ac2 = st.columns([5, 1])
        ac1.error("🚨 **DISTRESS ALERT fired during this session.**")
        if ac2.button("🔕 Stop Alarm", type="primary"):
            st.session_state.alarm_active = False
            stop_alarm_audio()
            st.rerun()

    st.markdown("# 🐄 BovineGuard  ·  "
                "<span style='color:#22c55e;font-size:.9rem'>Session Complete</span>",
                unsafe_allow_html=True)
    st.divider()

    # ── KPIs ──────────────────────────────────────────────────────────────────
    render_kpis(st.columns(4), len(cow_history), len(all_alerts), peak_ds, 0)
    st.write("")

    # ── Main layout ───────────────────────────────────────────────────────────
    vid_col, right_col = st.columns([13, 9], gap="medium")

    with vid_col:
        st.markdown('<div class="sec">📹 Last Annotated Frame</div>', unsafe_allow_html=True)
        if st.session_state.last_frame_rgb is not None:
            st.image(st.session_state.last_frame_rgb, use_container_width=True)  # noqa

    with right_col:
        st.markdown('<div class="sec">📈 Temporal Distress</div>', unsafe_allow_html=True)
        cow_opts = ["All Cows"] + [f"Cow #{sid}" for sid in cow_history]
        sel_cow  = st.selectbox("Show for", cow_opts, label_visibility="collapsed")
        ch = distress_chart(cow_history, sel_cow)
        if ch:
            st.altair_chart(ch, use_container_width=True)  # noqa
        else:
            st.info("No data available.")

        st.markdown('<div class="sec" style="margin-top:12px">📊 Behaviour Distribution</div>',
                    unsafe_allow_html=True)
        bb = behaviour_bar(last_cows)
        if bb:
            st.altair_chart(bb, use_container_width=True)  # noqa

        st.markdown('<div class="sec" style="margin-top:12px">🐄 Tracked Cows</div>',
                    unsafe_allow_html=True)
        cards = "".join(cow_card_html(c) for c in sorted(
            last_cows, key=lambda x: x.distress_score, reverse=True)[:10])
        st.markdown(cards or "<small>No cows.</small>", unsafe_allow_html=True)

    st.divider()

    # ── Per-cow detail view ───────────────────────────────────────────────────
    detail_open = st.session_state.detail_sel_cow != "Select a cow…"
    with st.expander("🐄 Per-Cow Detail View", expanded=detail_open):
        detail_opts = ["Select a cow…"] + [f"Cow #{sid}" for sid in cow_history]
        try:
            cur_idx = detail_opts.index(st.session_state.detail_sel_cow)
        except ValueError:
            cur_idx = 0

        detail_sel = st.selectbox("Cow", detail_opts, index=cur_idx,
                                  label_visibility="collapsed", key="detail_selectbox")
        st.session_state.detail_sel_cow = detail_sel

        if detail_sel != "Select a cow…":
            try:
                sid = int(detail_sel.replace("Cow #", ""))
            except Exception:
                sid = None

            if sid is not None and sid in cow_history:
                hist = cow_history[sid]
                df = pd.DataFrame([{
                    "Frame": h["frame"],
                    "Distress": h["distress_score"],
                    "Behaviour": h["behaviour"],
                } for h in hist])

                line = alt.Chart(df).mark_line(color="#6366f1", strokeWidth=2,
                                               interpolate="monotone").encode(
                    x="Frame:Q",
                    y=alt.Y("Distress:Q", scale=alt.Scale(domain=[0, 1])),
                    tooltip=["Frame", "Distress", "Behaviour"],
                ).properties(height=220, title=f"Full Distress History — Cow #{sid}")
                wl = alt.Chart(pd.DataFrame({"y":[0.65]})).mark_rule(strokeDash=[4,4],color="#f59e0b").encode(y="y")
                cl = alt.Chart(pd.DataFrame({"y":[0.85]})).mark_rule(strokeDash=[4,4],color="#ef4444").encode(y="y")
                st.altair_chart(line + wl + cl, use_container_width=True)  # noqa

                ds_vals    = [h["distress_score"] for h in hist]
                behaviours = [h["behaviour"] for h in hist]
                mode_b     = max(set(behaviours), key=behaviours.count)
                c1, c2, c3 = st.columns(3)
                c1.metric("Avg Distress",       f"{np.mean(ds_vals):.3f}")
                c2.metric("Peak Distress",       f"{np.max(ds_vals):.3f}")
                c3.metric("Dominant Behaviour",  mode_b.replace("_"," ").title())

                # ── Last crop image ───────────────────────────────────────────
                if sid in last_crops and last_crops[sid].size > 3:
                    st.markdown("**📷 Last captured crop**")
                    st.image(
                        cv2.cvtColor(last_crops[sid], cv2.COLOR_BGR2RGB),
                        caption=f"Cow #{sid} — last detection",
                        width=320,
                    )


    # ── Full alert table ──────────────────────────────────────────────────────
    if all_alerts:
        st.divider()
        st.subheader("🚨 Full Session Alert Log")
        st.dataframe(pd.DataFrame(all_alerts), use_container_width=True)  # noqa
