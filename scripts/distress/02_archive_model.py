"""
Phase 1.4 — Archive Existing CBVD-5 Behaviour Model
=====================================================
Copies all artefacts from outputs_efficientnet/ into
checkpoints_archive/cbvd5_behaviour_model/ and writes a
README documenting the model's purpose, performance, and
how it fits into the BovineGuard distress pipeline.

Run ONCE before touching any model files.

Usage:
    python scripts/distress/02_archive_model.py

Outputs:
    checkpoints_archive/cbvd5_behaviour_model/
        phase1_best.keras
        phase2_best.keras          ← this is the model used in pipeline
        class_names.json
        class_weights.json
        metrics_phase1.json
        metrics_phase2.json
        report_phase1.txt
        report_phase2.txt
        cm_phase1.png
        cm_phase2.png
        training_curves.png
        log_phase1.csv
        log_phase2.csv
        overfitting_analysis.png   ← from 01_verify_existing_model.py
        verification_report.txt    ← from 01_verify_existing_model.py
        README.md
"""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parents[2]
SRC_DIR       = PROJECT_ROOT / "outputs_efficientnet"
ARCHIVE_DIR   = PROJECT_ROOT / "checkpoints_archive" / "cbvd5_behaviour_model"
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

# Files to copy (if they exist)
ARTIFACTS = [
    "phase1_best.keras",
    "phase2_best.keras",
    "class_names.json",
    "class_weights.json",
    "metrics_phase1.json",
    "metrics_phase2.json",
    "report_phase1.txt",
    "report_phase2.txt",
    "cm_phase1.png",
    "cm_phase2.png",
    "training_curves.png",
    "log_phase1.csv",
    "log_phase2.csv",
]

# Verification outputs written by 01_verify_existing_model.py
VERIFICATION_ARTIFACTS = [
    "overfitting_analysis.png",
    "verification_report.txt",
]


# ── helpers ────────────────────────────────────────────────────────────────────

def safe_copy(src: Path, dst: Path) -> bool:
    if src.exists():
        shutil.copy2(src, dst)
        size_kb = src.stat().st_size / 1024
        print(f"  [COPY] {src.name:<45}  {size_kb:>8.1f} KB")
        return True
    else:
        print(f"  [SKIP] {src.name:<45}  (not found)")
        return False


def load_json_safe(path: Path) -> dict:
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except Exception:
        return {}


def write_readme(archive_dir: Path):
    m2  = load_json_safe(SRC_DIR / "metrics_phase2.json")
    cn  = load_json_safe(SRC_DIR / "class_names.json")

    # class_names.json may be a plain list OR a dict with a "class_names" key
    if isinstance(cn, list):
        classes = cn
    elif isinstance(cn, dict):
        classes = cn.get("class_names", cn.get("classes",
                  ["drinking_water", "foraging", "lying_down", "rumination", "stand"]))
    else:
        classes = ["drinking_water", "foraging", "lying_down", "rumination", "stand"]

    acc    = m2.get("test_accuracy", "~0.9584")
    mf1    = m2.get("macro_f1",      "~0.9559")
    ts     = datetime.now().strftime("%Y-%m-%d %H:%M")

    readme = f"""# CBVD-5 Behaviour Classifier — Archive

## Archive Date
{ts}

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
| Accuracy | {acc} |
| Macro F1 | {mf1} |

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
"""
    out = archive_dir / "README.md"
    out.write_text(readme)
    print(f"  [WRITE] README.md")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  Phase 1.4 — Archive Existing CBVD-5 Behaviour Model")
    print("=" * 60)
    print(f"\nSource : {SRC_DIR}")
    print(f"Target : {ARCHIVE_DIR}\n")

    # 1. Copy main model artifacts
    print("Copying model artifacts:")
    copied = 0
    for name in ARTIFACTS:
        ok = safe_copy(SRC_DIR / name, ARCHIVE_DIR / name)
        if ok:
            copied += 1

    # 2. Verify that verification artifacts exist (written by 01_verify_existing_model.py
    #    directly into ARCHIVE_DIR — no copy needed).
    print("\nChecking verification artifacts:")
    for name in VERIFICATION_ARTIFACTS:
        p = ARCHIVE_DIR / name
        if p.exists():
            size_kb = p.stat().st_size / 1024
            print(f"  [OK]   {name:<45}  {size_kb:>8.1f} KB")
        else:
            print(f"  [MISS] {name:<45}  (run 01_verify_existing_model.py first)")

    # 3. Write README
    print("\nWriting README:")
    write_readme(ARCHIVE_DIR)

    # 4. Write manifest
    manifest_lines = ["file,size_bytes,archived_at"]
    ts = datetime.now().isoformat()
    for f in sorted(ARCHIVE_DIR.iterdir()):
        if f.is_file():
            manifest_lines.append(f"{f.name},{f.stat().st_size},{ts}")
    manifest_path = ARCHIVE_DIR / "manifest.csv"
    manifest_path.write_text("\n".join(manifest_lines))
    print(f"  [WRITE] manifest.csv  ({len(manifest_lines)-1} files listed)")

    print(f"\n[DONE] Archive complete.  {copied}/{len(ARTIFACTS)} artifacts copied.")
    print(f"       Archive → {ARCHIVE_DIR}")
    print("\nNext step: run  python scripts/distress/03_rename_videos.py --dry-run\n")


if __name__ == "__main__":
    main()
