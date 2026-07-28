# BovineGuard Project Report (Current State)

## 1. Project Summary
BovineGuard is an occlusion-aware multi-cow monitoring pipeline built to maintain **stable individual cattle identities** in crowded monocular barn footage, and attach **per-individual behaviour labels** over time.

This project extends beyond standard object detection/tracking by adding a Re-ID recovery layer that attempts to restore identity after occlusions where baseline trackers usually fragment IDs.

Current system stack:
- Detection + tracking: YOLOv8 + ByteTrack
- Identity recovery: OpenCows2020-trained Re-ID embeddings + gallery matching
- Behaviour classification: existing EfficientNetB0 Keras model (`phase2_best.keras`)
- Fusion extension: BCIR (Behavior-Conditioned Identity Recovery)
- Visualization and reporting: timeline overlays, side-by-side comparison, recovery evidence extraction, dashboard HTML

---

## 2. Problem Statement
In multi-cow barn scenes, frame-level behaviour classifiers can label what behaviour appears in a frame, but cannot reliably answer **which specific cow** has maintained or changed behaviour over time.

Core failure mode in practical systems:
- Standard MOT (e.g., ByteTrack) loses identity after full/long occlusion.
- Reappearing cows get new IDs.
- Behaviour timelines become fragmented and unreliable.

Why this matters:
- Welfare insights are per-animal and temporal (e.g., prolonged standing, reduced rumination).
- Without stable identity persistence, downstream temporal reasoning is weak.

---

## 3. Novelty and Contribution
## 3.1 Main contribution already implemented
A production-style identity persistence layer on top of ByteTrack:
- Re-ID embedding extraction for each detected cow crop
- Inactive-gallery matching on reappearance
- EMA gallery updates
- TTL-based gallery eviction
- Stable ID assignment (`stable_id`) distinct from raw tracker ID (`raw_track_id`)

This addresses the known livestock MOT gap: occlusion-resilient identity persistence in monocular crowded scenes.

## 3.2 Extension implemented: BCIR
Behavior-Conditioned Identity Recovery (BCIR):
- In ambiguous appearance-similarity range, matching score is adjusted using behaviour consistency.
- If current behaviour aligns with candidate ID’s recent behaviour history, score gets a boost.
- Mismatch gets penalty.

This is intended to improve recovery reliability in identical-appearance dense scenes.

---

## 4. High-Level Architecture
1. Input frame (video stream)
2. YOLOv8 detection (cow class)
3. ByteTrack temporal association (raw track IDs)
4. Re-ID embedding extraction per crop
5. Identity recovery gallery:
   - Match against inactive stable IDs
   - BCIR score fusion in ambiguous similarity zone
   - Recover existing stable ID or create new one
6. Behaviour classifier per tracked crop (batched, cached, throttled)
7. Visualization + logging:
   - BBoxes, IDs, behaviour labels
   - Recovery/event counters
   - Per-cow timeline panel
   - CSV logs for evaluation

---

## 5. Datasets and Models Used
## 5.1 Behaviour model
- Source: local behaviour dataset pipeline already present in project (`dataset_v4_1`)
- Architecture: EfficientNetB0 classifier
- Classes (index mapping):
  - 0: `drinking_water`
  - 1: `foraging`
  - 2: `lying_down`
  - 3: `rumination`
  - 4: `stand`
- Input size: `224 x 224`
- Model artifact: `outputs_efficientnet/phase2_best.keras`

## 5.2 Re-ID model
- Training data: OpenCows2020 identification split
- Training environment: Kaggle
- Exported checkpoint: `models/reid_best.pth`
- Reported Re-ID eval on OpenCows:
  - Rank-1: `0.9889`
  - Rank-5: `0.9978`

Important note:
- Demo clips are inference/evaluation footage, not Re-ID training data.

---

## 6. Key Engineering Decisions and Rationale
## 6.1 Conservative identity recovery by default
- Similarity threshold tuned conservatively (e.g., 0.85) to reduce false merges.
- Reason: false merge can contaminate per-cow timeline worse than temporary fragmentation.

## 6.2 Inactive-only matching
- Recovery candidates restricted to currently inactive stable IDs.
- Prevents self-collision and identity collapse among currently visible cows.

## 6.3 EMA gallery update
- Smooths embedding updates across frames.
- Reduces corruption from single bad/occluded frame.

## 6.4 TTL eviction
- Removes stale identities after inactivity timeout.
- Reduces wrong future rematches from outdated gallery entries.

## 6.5 Performance optimization choices
- Behaviour inference batched per frame.
- Behaviour caching and stride (`--behaviour-stride`) to avoid redundant per-frame inference.
- Frame sampling (`--frame-step`) for speed during multi-clip experiments.

## 6.6 Visualization choices
- Thicker boxes and readable badges.
- Label throttling and box smoothing.
- Slower export FPS for panel readability.
- Side-by-side baseline vs Re-ID output for direct comparison.

---

## 7. Implemented Scripts and What They Do
## 7.1 Core pipeline scripts
- `scripts/detect.py`:
  YOLOv8 cow detection only.
- `scripts/track.py`:
  Baseline tracking (YOLO + ByteTrack), outputs baseline video/CSV.
- `scripts/reid_model.py`:
  Re-ID embedder wrapper (checkpoint mode and fallback mode).
- `scripts/reid_gallery.py`:
  Stable ID gallery logic + BCIR scoring.
- `scripts/pipeline.py`:
  Full system integration (tracking + recovery + behaviour + visualization + CSV).

## 7.2 Evaluation/analysis scripts
- `scripts/evaluate.py`:
  Proxy metrics from baseline and Re-ID CSVs.
- `scripts/sweep_thresholds.py`:
  Similarity threshold sweep automation.
- `scripts/aggregate_eval_reports.py`:
  Aggregate per-clip eval JSONs into one CSV summary.

## 7.3 Demo and evidence scripts
- `demo/run_demo.py`:
  One-command orchestration for baseline/reid/compare/evidence artifacts.
- `scripts/side_by_side.py`:
  Builds side-by-side baseline vs Re-ID comparison video.
- `scripts/evidence_sheet.py`:
  Produces pre/occlusion/post baseline-vs-reid evidence sheet.
- `scripts/extract_recovery_events.py`:
  Auto-extracts snapshots around recovered identity events.
- `scripts/build_dashboard.py`:
  Generates presentation HTML dashboard.
- `scripts/serve_dashboard.py`:
  Serves outputs folder locally via HTTP.

---

## 8. Output Files and Exact Meanings
## 8.1 Baseline outputs
- `*_track_baseline.mp4`:
  ByteTrack-only visual output.
- `*_track_baseline.csv`:
  Baseline tracking table with raw tracker IDs.

CSV columns:
- `frame`: source frame index
- `track_id`: ByteTrack ID
- `x1,y1,x2,y2`: bbox corners
- `conf`: detection confidence

## 8.2 Re-ID pipeline outputs
- `*_pipeline_reid.mp4`:
  Full pipeline visualization.
- `*_pipeline_reid.csv`:
  Full per-detection log with raw and stable IDs.

CSV columns:
- `frame`: source frame index
- `raw_track_id`: ByteTrack ID before recovery
- `stable_id`: post-recovery identity ID
- `x1,y1,x2,y2`: drawn bbox corners
- `det_conf`: detection confidence
- `reid_similarity`: matching score used for assignment
- `is_recovered`: 1 if raw ID mapped back to existing stable ID
- `created_new`: 1 if new stable ID created
- `behaviour`: predicted class name
- `behaviour_conf`: predicted class confidence
- `embedder_mode`: `trained_checkpoint` or fallback mode

## 8.3 Evaluation outputs
- `*_eval.json`:
  per-clip proxy metrics.
- `overall_eval_summary.csv`:
  aggregated multi-clip summary (if generated).

## 8.4 Evidence and demo outputs
- `*_compare.mp4`: side-by-side baseline vs Re-ID video
- `*_evidence.png`: three-timepoint comparison sheet
- `*_recovery_evidence/event_*.png`: event-specific recovery snapshots
- `dashboard.html`: unified presentation dashboard

---

## 9. Metrics Used So Far (Proxy Metrics)
Because full GT identity annotations were not produced for all clips yet, current quantitative reporting uses proxy continuity/fragmentation metrics:
- `unique_ids` / `track_fragments`
- `mean_track_len`, `median_track_len`, `p90_track_len`
- `long_track_ratio` (tracks above threshold length)
- `raw_to_stable_merge_ratio`
- `recovered_events`

Interpretation principles:
- Lower stable `unique_ids` than baseline usually indicates reduced fragmentation.
- Higher mean/long-track metrics indicate stronger continuity.
- More `recovered_events` indicates active restoration; must be balanced against false merge risk.

---

## 10. Key Quantitative Observations From Current Runs
## 10.1 Initial clip findings
- Conservative threshold gave modest but real gain (e.g., 22 -> 21 stable IDs).
- Aggressive threshold (e.g., 0.75) gave bigger merges but higher merge-risk.

## 10.2 Multi-clip behavior
- Recovery effect varies by clip density/occlusion complexity.
- Some clips show strong merge reduction (e.g., clip_02 raw->stable compression).
- Some clips show mild gains only; full occlusion remains partially unsolved in hardest scenes.

## 10.3 BCIR A/B (example provided)
- BCIR preserved major gains and improved at least one continuity metric (long-track ratio) in tested clip.
- Effect currently incremental, not dramatic.

---

## 11. What Is Solved vs Not Fully Solved
## Solved / demonstrated
- End-to-end occlusion-aware identity recovery pipeline beyond plain MOT.
- Stable-ID layer integrated with per-cow behaviour profiling.
- Practical tooling for comparison, evidence extraction, and presentation.

## Not fully solved yet
- Full/long occlusion in highly dense overlap still causes missed restorations in some events.
- Current headline evaluation still proxy-heavy (not full GT IDSW/IDF1 on all clips).
- Visual clutter in dense scenes can hide improvements if not evidence-driven.

---

## 12. Current Limitations (to state honestly)
1. Monocular single-camera setting only.
2. Moderate clip set; more diverse farms/breeds needed.
3. Proxy continuity metrics used widely; full GT identity metrics limited.
4. Behaviour-conditioned fusion currently simple and heuristic.
5. Real-time FPS on local hardware constrained with full stack enabled.

---

## 13. Recommended Next Steps (Execution Plan)
## 13.1 Immediate presentation readiness
1. Finalize 2–3 strongest clips using evidence sheets.
2. Use dashboard + side-by-side videos for panel walkthrough.
3. Use event-level snapshots to show concrete restoration (not only full-video impression).

## 13.2 Research-grade strengthening
1. Manual occlusion-event annotations per clip (5–10 events each).
2. Compute recovery success rate per event set.
3. Add spot-check behaviour timeline validation.
4. Optionally add GT-based IDF1/IDSW for selected clips.

## 13.3 Reporting
1. Present conservative vs aggressive threshold tradeoff.
2. Highlight BCIR as principled fusion extension.
3. Keep claims precise: reduced fragmentation and improved continuity, not full occlusion elimination.

---

## 14. Presentation Narrative (Ready to Reuse)
Initial objective was temporal welfare reasoning, but identity persistence under occlusion emerged as the foundational blocker. Literature confirms this gap remains unsolved in monocular livestock scenes. BovineGuard therefore introduces a dedicated identity layer: ByteTrack augmented with OpenCows2020 Re-ID recovery and behavior-conditioned fusion. This enables stable per-cow behaviour timelines and measurable reduction of identity fragmentation under realistic barn occlusion conditions.

---

## 15. One-Sentence Abstract (Current)
We present an occlusion-aware cattle monitoring pipeline that fuses Re-ID embeddings with behavior-conditioned matching to recover identities after occlusion and enable stable per-animal behaviour profiling in monocular barn footage.

---

## 16. Important Clarification About Current Code State
- Core functionality is operational and validated across multiple clips.
- Grad-CAM live toggle implementation was attempted and triggered a model-layer compatibility issue in one run path; this should be stabilized before final live-demo dependence.
- All non-Grad-CAM demo/reporting assets are available and usable now.

