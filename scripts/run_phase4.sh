#!/usr/bin/env bash
# =============================================================================
# BovineGuard — Phase 4 v2 Pipeline Runner
# Uses the project-local venv (bovineguard/venv/) which has cv2+ultralytics+tf
#
# Usage:
#   cd ~/bovineguard
#   bash scripts/run_phase4.sh [optional_video_path]
# =============================================================================

set -e

PYTHON="$(cd "$(dirname "$0")/.." && pwd)/venv/bin/python"
if [ ! -f "$PYTHON" ]; then
    echo "[ERROR] venv not found at $PYTHON"
    echo "Run the pipeline from ~/bovineguard/ after activating your environment."
    exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# ── Resolve video path to absolute BEFORE any cd ─────────────────────────────
if [ -n "$1" ]; then
    # If user passed a relative path, make it absolute from CWD
    if [[ "$1" != /* ]]; then
        VIDEO="$(pwd)/$1"
    else
        VIDEO="$1"
    fi
else
    VIDEO="$ROOT/data/raw_videos/distress/tail/clip18.mp4"
fi
if [ ! -f "$VIDEO" ]; then
    echo "[ERROR] Video not found: $VIDEO"
    echo "Usage: bash scripts/run_phase4.sh [path_to_video.mp4]"
    exit 1
fi

echo "============================================================"
echo "  BovineGuard Phase 4 — Full Pipeline"
echo "  Video  : $VIDEO"
echo "  Output : $ROOT/outputs/phase4_v4.mp4"
echo "============================================================"

"$PYTHON" "$ROOT/scripts/pipeline.py" \
    --source          "$VIDEO" \
    --yolo-weights    "$ROOT/yolov8m.pt" \
    --yolo-imgsz      1280 \
    --reid-checkpoint "$ROOT/models/reid_best.pth" \
    --behaviour-model "$ROOT/outputs_efficientnet/phase2_best.keras" \
    --class-names     "$ROOT/outputs_efficientnet/class_names.json" \
    --save-video      "$ROOT/outputs/phase4_v4.mp4" \
    --save-csv        "$ROOT/outputs/phase4_v4.csv" \
    --log-dir         "$ROOT/outputs" \
    --viz-box-smooth-alpha 0.70 \
    --min-track-frames 3 \
    --det-conf        0.35 \
    --det-iou         0.45 \
    --frame-step      1 \
    --viz-behaviour-label-every 1

echo ""
echo "============================================================"
echo "  Done. Outputs:"
echo "  Video  : $ROOT/outputs/phase4_v4.mp4"
echo "  CSV    : $ROOT/outputs/phase4_v4.csv"
echo "  Logs   : $ROOT/outputs/run_*/ (cow_history.json, alerts.csv, timeline_graphs/)"
echo "============================================================"

# ── Auto-rebuild dashboard ──────────────────────────────────────────
if "$PYTHON" -c "import json" 2>/dev/null; then
  echo ""
  echo "Rebuilding dashboard..."
  "$PYTHON" "$ROOT/scripts/build_dashboard_v2.py" \
      --video "$ROOT/outputs/phase4_v4.mp4" \
      --csv   "$ROOT/outputs/phase4_v4.csv" \
      --out   "$ROOT/outputs/dashboard_v2.html"
  echo "  Dashboard: $ROOT/outputs/dashboard_v2.html"
  command -v open &>/dev/null && open "$ROOT/outputs/dashboard_v2.html"
fi
