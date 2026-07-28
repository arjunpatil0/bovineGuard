"""
Phase 1.1 — Verify Existing CBVD-5 Behaviour Model
====================================================
Loads training history logs for both training phases, plots accuracy and
loss curves, detects overfitting patterns, and writes a verification report.

Usage:
    python scripts/distress/01_verify_existing_model.py

Outputs:
    checkpoints_archive/cbvd5_behaviour_model/overfitting_analysis.png
    checkpoints_archive/cbvd5_behaviour_model/verification_report.txt
"""

import os
import json
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EFFICIENTNET_DIR = PROJECT_ROOT / "outputs_efficientnet"
ARCHIVE_DIR = PROJECT_ROOT / "checkpoints_archive" / "cbvd5_behaviour_model"
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

LOG_PHASE1 = EFFICIENTNET_DIR / "log_phase1.csv"
LOG_PHASE2 = EFFICIENTNET_DIR / "log_phase2.csv"
METRICS_PHASE1 = EFFICIENTNET_DIR / "metrics_phase1.json"
METRICS_PHASE2 = EFFICIENTNET_DIR / "metrics_phase2.json"

OUTPUT_PLOT = ARCHIVE_DIR / "overfitting_analysis.png"
OUTPUT_REPORT = ARCHIVE_DIR / "verification_report.txt"


# ── helpers ────────────────────────────────────────────────────────────────────

def load_csv_log(path: Path) -> dict:
    """Load a training log CSV into column-keyed lists of floats."""
    data = {}
    if not path.exists():
        print(f"[WARN] Log not found: {path}")
        return data
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                key = k.strip()
                data.setdefault(key, [])
                try:
                    data[key].append(float(v))
                except (ValueError, TypeError):
                    data[key].append(v)
    return data


def load_metrics(path: Path) -> dict:
    """Load a metrics JSON file."""
    if not path.exists():
        print(f"[WARN] Metrics not found: {path}")
        return {}
    with open(path) as f:
        return json.load(f)


def overfitting_flags(train_acc: list, val_acc: list,
                      train_loss: list, val_loss: list) -> list[str]:
    """Return list of detected overfitting warning strings."""
    flags = []
    if not train_acc or not val_acc:
        return ["Insufficient data to evaluate."]

    final_train_acc = train_acc[-1]
    final_val_acc   = val_acc[-1]
    final_train_loss = train_loss[-1] if train_loss else None
    final_val_loss   = val_loss[-1] if val_loss else None

    gap = final_train_acc - final_val_acc
    if gap > 0.10:
        flags.append(
            f"OVERFITTING DETECTED: train_acc ({final_train_acc:.4f}) "
            f"exceeds val_acc ({final_val_acc:.4f}) by {gap:.4f} (>10%)"
        )

    if final_val_loss and final_train_loss:
        loss_gap = final_val_loss - final_train_loss
        if loss_gap > 0.3:
            flags.append(
                f"LOSS DIVERGENCE: val_loss ({final_val_loss:.4f}) "
                f"exceeds train_loss ({final_train_loss:.4f}) by {loss_gap:.4f}"
            )

    # Check if val_loss was rising in the last 30% of training
    if val_loss and len(val_loss) >= 5:
        window = max(1, len(val_loss) // 3)
        late_losses = val_loss[-window:]
        if late_losses[-1] > late_losses[0]:
            flags.append(
                f"VAL LOSS INCREASING in last {window} epochs: "
                f"{late_losses[0]:.4f} → {late_losses[-1]:.4f}"
            )

    if not flags:
        flags.append("No major overfitting patterns detected.")
    return flags


def plot_curves(log1: dict, log2: dict, out_path: Path):
    """Plot 4 subplots: Phase1 acc, Phase1 loss, Phase2 acc, Phase2 loss."""
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("CBVD-5 EfficientNetB0 — Training Verification\n"
                 "(Phase 1: Head Only  |  Phase 2: Fine-Tune)",
                 fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    def _safe(d: dict, key: str):
        return d.get(key, [])

    def _plot(ax, train, val, ylabel, title, phase_label):
        epochs = range(1, max(len(train), len(val)) + 1)
        if train:
            ax.plot(range(1, len(train) + 1), train,
                    label="Train", color="#2196F3", linewidth=2)
        if val:
            ax.plot(range(1, len(val) + 1), val,
                    label="Validation", color="#FF5722",
                    linewidth=2, linestyle="--")
        ax.set_title(f"Phase {phase_label} — {title}", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Phase 1
    _plot(fig.add_subplot(gs[0, 0]),
          _safe(log1, "accuracy"), _safe(log1, "val_accuracy"),
          "Accuracy", "Accuracy", "1")
    _plot(fig.add_subplot(gs[1, 0]),
          _safe(log1, "loss"), _safe(log1, "val_loss"),
          "Loss", "Loss", "1")

    # Phase 2
    _plot(fig.add_subplot(gs[0, 1]),
          _safe(log2, "accuracy"), _safe(log2, "val_accuracy"),
          "Accuracy", "Accuracy", "2")
    _plot(fig.add_subplot(gs[1, 1]),
          _safe(log2, "loss"), _safe(log2, "val_loss"),
          "Loss", "Loss", "2")

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Plot saved → {out_path}")


def write_report(log1: dict, log2: dict, m1: dict, m2: dict, out_path: Path):
    """Write a detailed text verification report."""

    def _safe(d, k, default="N/A"):
        v = d.get(k)
        if v is None:
            return default
        if isinstance(v, list):
            return f"{v[-1]:.4f}" if v else default
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    lines = [
        "=" * 70,
        "BOVINE GUARD — CBVD-5 Behaviour Model Verification Report",
        "=" * 70,
        "",
        "Model Artifact : outputs_efficientnet/phase2_best.keras",
        "Architecture   : EfficientNetB0 (ImageNet pretrained)",
        "Task           : 5-class behaviour classification",
        "Classes        : drinking_water, foraging, lying_down, rumination, stand",
        "Input Size     : 224 × 224",
        "",
        "─" * 70,
        "PHASE 1 TRAINING SUMMARY (Head Only, Frozen Backbone)",
        "─" * 70,
        f"  Final train accuracy : {_safe(log1, 'accuracy')}",
        f"  Final val accuracy   : {_safe(log1, 'val_accuracy')}",
        f"  Final train loss     : {_safe(log1, 'loss')}",
        f"  Final val loss       : {_safe(log1, 'val_loss')}",
        f"  Epochs run           : {len(log1.get('loss', []))}",
        "",
        "  Reported metrics (metrics_phase1.json):",
        f"    Test accuracy      : {m1.get('test_accuracy', 'N/A')}",
        f"    Macro F1           : {m1.get('macro_f1', 'N/A')}",
        "",
        "─" * 70,
        "PHASE 2 TRAINING SUMMARY (Fine-Tune, Top Layers Unfrozen)",
        "─" * 70,
        f"  Final train accuracy : {_safe(log2, 'accuracy')}",
        f"  Final val accuracy   : {_safe(log2, 'val_accuracy')}",
        f"  Final train loss     : {_safe(log2, 'loss')}",
        f"  Final val loss       : {_safe(log2, 'val_loss')}",
        f"  Epochs run           : {len(log2.get('loss', []))}",
        "",
        "  Reported metrics (metrics_phase2.json):",
        f"    Test accuracy      : {m2.get('test_accuracy', 'N/A')}",
        f"    Macro F1           : {m2.get('macro_f1', 'N/A')}",
        "",
        "─" * 70,
        "OVERFITTING ANALYSIS — PHASE 1",
        "─" * 70,
    ]

    flags1 = overfitting_flags(
        log1.get("accuracy", []), log1.get("val_accuracy", []),
        log1.get("loss", []), log1.get("val_loss", [])
    )
    for f in flags1:
        lines.append(f"  • {f}")

    lines += [
        "",
        "─" * 70,
        "OVERFITTING ANALYSIS — PHASE 2",
        "─" * 70,
    ]
    flags2 = overfitting_flags(
        log2.get("accuracy", []), log2.get("val_accuracy", []),
        log2.get("loss", []), log2.get("val_loss", [])
    )
    for f in flags2:
        lines.append(f"  • {f}")

    lines += [
        "",
        "─" * 70,
        "DATASET LEAKAGE RISK NOTE",
        "─" * 70,
        "  The old CBVD-5 model used dataset_v4_1/ for training.",
        "  That dataset is 5-class behaviour (NOT distress).",
        "  The NEW distress classifier will be trained on a fresh",
        "  video-level split from raw_videos/ — no leakage risk.",
        "  Run 02_archive_model.py to preserve this model before",
        "  any further changes.",
        "",
        "─" * 70,
        "CONCLUSION",
        "─" * 70,
        "  This model is PRESERVED as a baseline behaviour classifier.",
        "  It will NOT be fine-tuned for distress — a new model will",
        "  be trained from scratch with ImageNet weights on the new",
        "  binary distress dataset.",
        "",
        "=" * 70,
    ]

    out_path.write_text("\n".join(lines))
    print(f"[OK] Report saved → {out_path}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  Phase 1.1 — Verify Existing CBVD-5 Behaviour Model")
    print("=" * 60)

    log1 = load_csv_log(LOG_PHASE1)
    log2 = load_csv_log(LOG_PHASE2)
    m1   = load_metrics(METRICS_PHASE1)
    m2   = load_metrics(METRICS_PHASE2)

    if not log1 and not log2:
        print("[ERROR] No training logs found. Cannot run verification.")
        sys.exit(1)

    print(f"[INFO] Phase 1 log: {len(log1.get('loss', []))} epochs")
    print(f"[INFO] Phase 2 log: {len(log2.get('loss', []))} epochs")

    plot_curves(log1, log2, OUTPUT_PLOT)
    write_report(log1, log2, m1, m2, OUTPUT_REPORT)

    print("\n[DONE] Verification complete.")
    print(f"       Plot   → {OUTPUT_PLOT}")
    print(f"       Report → {OUTPUT_REPORT}")
    print("\nNext step: run  python scripts/distress/02_archive_model.py\n")


if __name__ == "__main__":
    main()
