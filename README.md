# 🐄 BovineGuard

**Identity-aware cattle welfare monitoring from a single barn camera.**
BovineGuard follows *individual* cows through a herd, classifies what each one is doing, and raises a distress alert only when the signal is sustained, so the alert is tied to the same animal even after it is hidden behind others.

<p align="center">
  <img src="docs/assets/distress_alert_demo.gif" alt="BovineGuard raising a distress alert on a real cow clip" width="420"><br>
  <sub>Real pipeline output: a red box appears at the end of the clip when the cow's smoothed distress score crosses the alert threshold. Full-resolution clips are in <a href="outputs_distress/"><code>outputs_distress/</code></a>.</sub>
</p>

| | |
|---|---|
| **Behaviour classifier** | **95.84 %** accuracy, **95.59 %** macro-F1 on a held-out 5-class test set (1,058 crops) |
| **Cow Re-ID** | **98.89 %** Rank-1 / **99.78 %** Rank-5 on OpenCows2020 |
| **Pose model (12 keypoints)** | **97.5 %** box mAP@50, **90.6 %** pose mAP@50 on a custom-annotated dataset |
| **Distress classifier** | **AUC 0.915**; on a 592-image test set it finds **86.9 %** of distress cases (385 / 443) with **93.2 %** precision |

> Every number above is reproduced from files committed in this repo (see [Evidence](#evidence)). BovineGuard is a **research prototype**, not a clinically validated diagnostic tool; see [Limitations](#limitations).

---

## Working demo

Click a preview to play the full 10-second clip (GitHub opens a video player). Both show output of the distress scoring step (`scripts/distress/10_temporal_scoring.py`) on real barn footage: the HUD shows the frame counter and cow count, and each detection carries its stable ID and smoothed distress score.

<table>
  <tr>
    <td align="center">
      <a href="docs/assets/posture_demo.mp4"><img src="docs/assets/posture_demo_poster.jpg" width="360" alt="Posture demo: cow flagged ID 1 DISTRESS 0.82"></a><br>
      <sub><b>Posture demo</b>: cow tracked as <code>ID 1</code> and flagged <code>DISTRESS (0.82)</code></sub>
    </td>
    <td align="center">
      <a href="docs/assets/alert_demo.mp4"><img src="docs/assets/alert_demo_poster.jpg" width="360" alt="Alert demo: red alert box on a cow"></a><br>
      <sub><b>Alert demo</b>: score builds up, then the red alert box fires</sub>
    </td>
  </tr>
</table>

Full-resolution originals: [`outputs_distress/`](outputs_distress/). To run the interactive dashboard on your own video, see [Quick start](#quick-start).

---

## The problem

Standard multi-object trackers lose a cow's identity the moment two animals overlap, and the cow comes back with a new ID. Any "this cow has looked unwell for the last 30 seconds" logic built on top of that breaks. BovineGuard adds an identity layer so welfare reasoning stays attached to the right animal.

## How it works

```
Frame ─▶ YOLOv8m detect + ByteTrack ─▶ crop each cow
                                         │
              ┌──────────────────────────┼──────────────────────────┐
              ▼                          ▼                          ▼
     Re-ID embedder (128-d)     Behaviour EfficientNetB0    Distress EfficientNetB0
     ResNet, OpenCows2020       5 classes                   binary, P(distress)
              │                          │                          │
              ▼                          └────────────┬─────────────┘
   Gallery match → stable_id  ◀── BCIR: behaviour-conditioned boost
              │
              ▼
   Per-cow state: 15-frame behaviour vote · EMA distress score (α = 0.2)
              │
              ▼
   Alerts (WARN ≥ 0.65, CRITICAL ≥ 0.85) · CSV log · Streamlit dashboard
```

Three ideas carry the project:

1. **Stable identity on top of ByteTrack.** Lost tracks are kept in a gallery of Re-ID embeddings; when a cow reappears it is matched back to its old `stable_id` instead of getting a new one. The tracker buffer is tuned to 180 frames (~6 s) for dense herds.
2. **BCIR, behaviour-conditioned identity recovery.** In the ambiguous similarity zone, a candidate whose recent behaviour matches the new track's behaviour gets a score boost, and a mismatch gets a penalty.
3. **Temporal distress scoring.** Alerts fire on an EMA-smoothed score, not single frames, which suppresses one-off false positives.

Full technical write-up: [`BOVINEGUARD_COMPLETE_REPORT.md`](BOVINEGUARD_COMPLETE_REPORT.md).

## Evidence

The `outputs_*` and `checkpoints_archive/` folders hold the actual training logs, confusion matrices and reports. Nothing below is mocked up.

### Behaviour model (5-class, held-out test set)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| drinking_water | 96.34 % | 99.16 % | 97.73 % | 239 |
| foraging | 97.03 % | 96.18 % | 96.60 % | 340 |
| lying_down | 91.14 % | 94.74 % | 92.90 % | 152 |
| rumination | 97.79 % | 91.70 % | 94.65 % | 241 |
| stand | 93.41 % | 98.84 % | 96.05 % | 86 |
| **Overall** | 95.14 % | 96.12 % | **95.59 %** macro-F1 (95.84 % acc.) | 1,058 |

Two-phase training (frozen head → full fine-tune) lifted macro-F1 from 91.21 % to 95.59 %.
Source: [`outputs_efficientnet/`](outputs_efficientnet/) (`report_phase2.txt`, `metrics_phase2.json`, `cm_phase2.png`, `training_curves.png`, Grad-CAM in `gradcam/`).

### Distress model, and why it exists

The original behaviour model was tested on distress footage and **flagged none of the 443 distress images** (it has no concept of distress). A dedicated binary model was trained on a video-level split:

| Behaviour model, no distress class | Dedicated distress model |
|---|---|
| ![baseline](outputs_distress/baseline_confusion_matrix.png) | ![new](outputs_distress/new_model_confusion_matrix.png) |
| 0 / 443 distress found | 385 / 443 found (86.9 % recall, 93.2 % precision) |

<p align="center"><img src="outputs_distress/roc_curve.png" width="380" alt="ROC curve, AUC 0.915"></p>

Grad-CAM shows where the model looks (mostly legs and posture). The grid deliberately includes a mistake (a normal cow predicted as distress):

<p align="center"><img src="outputs_distress/gradcam_evidence_grid.png" width="620" alt="Grad-CAM evidence grid"></p>

### Identity tracking

On the demo clip the system kept one cow on a single stable ID for 570 frames, and assigned a second cow a new ID when it appeared at frame 356. Gallery recoveries had cosine similarity 0.875–0.975. See section 9.5 of the [complete report](BOVINEGUARD_COMPLETE_REPORT.md). Re-ID quality on real footage is measured with proxy metrics (track fragments, recovery events); it has **not** been scored with IDF1/HOTA (see Limitations).

## Quick start

Requires Python 3.10+. A GPU is optional (the full pipeline runs at roughly 3–8 FPS on a laptop CPU).

```bash
git clone https://github.com/uh-bhinav/bovineGuard.git
cd bovineGuard
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run streamlit_app.py
```

Upload a barn video in the app and press **Run**. All required weights are already in the repo (`models/`, `outputs_efficientnet/phase2_best.keras`, `yolov8m.pt`), so there is nothing else to download.

Command-line demo (baseline ByteTrack vs. Re-ID recovery, side by side):

```bash
python demo/run_demo.py --clip path/to/clip.mp4 --name demo
```

> Audio alerts in the Streamlit app use macOS `afplay`; on other systems the visual alerts and logs still work.

## Repository layout

```
streamlit_app.py        Live dashboard (idle → processing → done state machine)
scripts/pipeline_engine.py   Core per-frame engine: detect, Re-ID, behaviour, distress, alerts
scripts/reid_*.py       Re-ID embedder and gallery
scripts/distress/       Numbered 01–14 pipeline: dataset prep → training → alerts → metrics
notebooks/              Kaggle training notebooks (distress classifier, cow pose)
models/                 Re-ID, distress and pose weights
outputs_efficientnet/   Behaviour-model results, curves, Grad-CAM
outputs_distress/       Distress results, ROC, confusion matrices, demo videos
checkpoints_archive/    Archived CBVD-5 behaviour model + verification report
demo/                   One-command comparison demo
```

## Limitations

Stated up front because they matter:

- Distress data is small and partly synthetic (disclosed in the report); thresholds are heuristic and **not calibrated against veterinary ground truth**.
- Re-ID is validated on OpenCows2020 and with proxy metrics on barn footage, not with formal IDF1/HOTA.
- Training data skews towards Holstein/Friesian breeds in indoor barns.
- Single fixed monocular camera; no depth.
- The pose model is trained and validated but not yet wired into the live pipeline.

Roadmap (pose-based lameness features, multi-camera fusion, edge deployment) is in section 11 of the report.

## Team

- [@uh-bhinav](https://github.com/uh-bhinav)
- [@arjunpatil0](https://github.com/arjunpatil0)

## Datasets and credits

[OpenCows2020](https://data.bris.ac.uk/data/dataset/10m32xl88x2b61zlkkgz3fml17) (University of Bristol) for Re-ID; CBVD-5-style behaviour clips and a custom distress set curated by the team; [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and ByteTrack for detection and tracking.
