# CBVD-5 Behaviour Classifier — Archive

## Archive Date
2026-05-21 22:33

## Model File
`phase2_best.keras`  ← **primary model used in BovineGuard pipeline**
`phase1_best.keras`  ← intermediate checkpoint (head-only phase)

## Architecture
- **Backbone**: EfficientNetB0 (ImageNet pretrained)
- **Input Size**: 224 × 224
- **Training**: Two-phase (frozen head → fine-tune top layers)

## Task
5-class cattle **behaviour** classification  
(this is NOT a distress classifier)

## Classes
| Index | Class |
|-------|-------|
| 0 | drinking_water |
| 1 | foraging |
| 2 | lying_down |
| 3 | rumination |
| 4 | stand |

## Performance (Test Set)
| Metric | Value |
|--------|-------|
| Accuracy | ~0.9584 |
| Macro F1 | 0.9558594440808188 |

## Training Data
- Dataset: `data/dataset_v4_1/`
- Source: CBVD-5 behaviour dataset
- Frame-level split (note: pre-dates video-level split policy)

## Role in BovineGuard Distress Pipeline
This model is **preserved** as:
1. The behaviour profiling component in the existing tracking pipeline
2. A baseline for BCIR (Behaviour-Conditioned Identity Recovery)
3. A training reference for the new binary distress classifier

## IMPORTANT
This model will **NOT** be fine-tuned for distress detection.
A **new** binary distress classifier will be trained from scratch
using ImageNet weights on the new video-level split distress dataset.

See: `scripts/distress/07_train_distress_classifier.py`

## Files in This Archive
| File | Description |
|------|-------------|
| phase2_best.keras | Best validation checkpoint (Phase 2) |
| phase1_best.keras | Best validation checkpoint (Phase 1) |
| class_names.json | Class index mapping |
| class_weights.json | Class weights used during training |
| metrics_phase1.json | Phase 1 test metrics |
| metrics_phase2.json | Phase 2 test metrics |
| report_phase1.txt | Phase 1 classification report |
| report_phase2.txt | Phase 2 classification report |
| cm_phase1.png | Phase 1 confusion matrix |
| cm_phase2.png | Phase 2 confusion matrix |
| training_curves.png | Training/validation curves |
| log_phase1.csv | Epoch-by-epoch Phase 1 log |
| log_phase2.csv | Epoch-by-epoch Phase 2 log |
| overfitting_analysis.png | Verification plot (4-panel) |
| verification_report.txt | Overfitting analysis report |
