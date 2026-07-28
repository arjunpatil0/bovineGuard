#!/usr/bin/env bash
# rebuild_all.sh  — regenerate every comparison video, evidence sheet, and dashboard
# Run from /Users/abhinavgurkar/bovineguard
# Usage: bash scripts/rebuild_all.sh

set -e
cd /Users/abhinavgurkar/bovineguard

CLIPS=("02" "03" "04")

echo "======================================================"
echo " BovineGuard — Full Rebuild"
echo " Clips: ${CLIPS[*]}"
echo "======================================================"

for CLIP in "${CLIPS[@]}"; do
  NAME="clip_${CLIP}"
  B_VID="outputs/${NAME}_track_baseline.mp4"
  R_VID="outputs/${NAME}_pipeline_reid.mp4"
  B_CSV="outputs/${NAME}_track_baseline.csv"
  R_CSV="outputs/${NAME}_pipeline_reid.csv"
  CMP="outputs/${NAME}_synced_compare.mp4"
  EVDIR="outputs/${NAME}_recovery_evidence"

  # Skip if source videos are missing
  if [[ ! -f "$B_VID" || ! -f "$R_VID" ]]; then
    echo "  [SKIP] $NAME — missing baseline or reid video"
    continue
  fi

  echo ""
  echo "── $NAME ──────────────────────────────────────────"

  echo "  [1/2] Synced comparison video..."
  python scripts/make_synced_comparison.py \
    --baseline-video "$B_VID" \
    --reid-video     "$R_VID" \
    --baseline-csv   "$B_CSV" \
    --reid-csv       "$R_CSV" \
    --out            "$CMP" \
    --fps 12 \
    --flash-frames 18
  echo "        Saved: $CMP"

  echo "  [2/2] Recovery event snapshots..."
  python scripts/extract_recovery_events.py \
    --baseline-video "$B_VID" \
    --reid-video     "$R_VID" \
    --reid-csv       "$R_CSV" \
    --out-dir        "$EVDIR" \
    --max-events 8 \
    --pre-offset 15 \
    --post-offset 15
  echo "        Saved: $EVDIR"
done

echo ""
echo "── Dashboard ──────────────────────────────────────"
python scripts/build_dashboard.py
echo ""
echo "======================================================"
echo " Done. Open dashboard:"
echo "   python scripts/serve_dashboard.py --dir outputs --port 8000"
echo "======================================================"
