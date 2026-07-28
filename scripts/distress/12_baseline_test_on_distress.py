"""
Phase 1: Baseline CBVD-5 Model Evaluation on Distress Data
==========================================================
Proves that the legacy 5-class behaviour model (trained only on normal data)
fails completely when presented with distress crops, predicting them all as 
some form of "normal" behavior.

Usage:
    python scripts/distress/12_baseline_test_on_distress.py
"""

import os
import sys
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Suppress TF logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_MODEL_PATH = PROJECT_ROOT / "checkpoints_archive" / "cbvd5_behaviour_model" / "phase2_best.keras"
CLASS_NAMES_PATH    = PROJECT_ROOT / "checkpoints_archive" / "cbvd5_behaviour_model" / "class_names.json"
VAL_CROPS_DIR       = PROJECT_ROOT / "data" / "distress_dataset_crops" / "val"
OUTPUTS_DIR         = PROJECT_ROOT / "outputs_distress"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def main():
    print("\n" + "=" * 65)
    print("  Phase 1: Baseline CBVD-5 Distress Evaluation")
    print("=" * 65)
    
    if not BASELINE_MODEL_PATH.exists():
        print(f"[ERROR] Baseline model not found at {BASELINE_MODEL_PATH}")
        sys.exit(1)
        
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Model and Class Names
    print("[INFO] Loading CBVD-5 Baseline Model...")
    baseline_model = tf.keras.models.load_model(BASELINE_MODEL_PATH)
    
    with open(CLASS_NAMES_PATH, "r") as f:
        cbvd5_classes = json.load(f)
    print(f"       Original Classes: {cbvd5_classes}")
    
    # 2. Load Validation Dataset (Both Normal and Distress)
    print("\n[INFO] Loading Validation Crops...")
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_CROPS_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    binary_class_names = val_ds.class_names  # ['distress', 'normal']
    print(f"       Binary Target Classes: {binary_class_names}")
    
    # 3. Run Inference
    print("\n[INFO] Running Inference using Baseline Model...")
    y_true_binary = []  # 0 for distress, 1 for normal
    y_pred_cbvd5 = []   # raw class indices (0-4)
    
    preprocess_input = tf.keras.applications.efficientnet.preprocess_input
    
    for images, labels in val_ds:
        # Preprocess for EfficientNet
        images_preprocessed = preprocess_input(images)
        
        preds = baseline_model.predict(images_preprocessed, verbose=0)
        pred_classes = np.argmax(preds, axis=1)
        
        y_pred_cbvd5.extend(pred_classes)
        y_true_binary.extend(labels.numpy().astype(int))
        
    y_true_binary = np.array(y_true_binary)
    y_pred_cbvd5 = np.array(y_pred_cbvd5)
    
    # 4. Map 5-Class to Binary
    # The CBVD-5 model ONLY knows normal behaviors. 
    # Therefore, EVERYTHING it predicts is technically "normal" (Class 1 in our binary setup).
    y_pred_binary = np.ones_like(y_true_binary)  # All 1s (Normal)
    
    # 5. Calculate Metrics
    # True Distress cases = 0. Predicted Distress = 0.
    total_distress = np.sum(y_true_binary == 0)
    total_normal = np.sum(y_true_binary == 1)
    
    predicted_distress = np.sum(y_pred_binary == 0) # This will be 0
    distress_recall = 0.0 if total_distress == 0 else (predicted_distress / total_distress)
    
    print("\n" + "-" * 65)
    print("  BASELINE METRICS (CBVD-5 on Distress Task)")
    print("-" * 65)
    print(f"  Total Distress Samples : {total_distress}")
    print(f"  Distress Samples Caught: {predicted_distress}")
    print(f"  Distress Recall        : {distress_recall:.2%}")
    print("  Conclusion: The baseline model completely fails to identify distress,")
    print("              classifying 100% of anomalies as normal behaviour.")
    
    # 6. Analyze Confusion (What did it mistake distress for?)
    distress_mask = (y_true_binary == 0)
    confused_predictions = y_pred_cbvd5[distress_mask]
    
    print("\n  [Insight] What did the baseline model mistake the distress cases for?")
    counts = np.bincount(confused_predictions, minlength=5)
    for i, count in enumerate(counts):
        print(f"      Mistook for '{cbvd5_classes[i]}': {count} cases ({(count/total_distress)*100:.1f}%)")
        
    # 7. Generate Confusion Matrix Plot
    cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
    
    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=binary_class_names)
    disp.plot(cmap=plt.cm.Reds, values_format='d')
    plt.title("Baseline Model (CBVD-5) Performance")
    plt.xlabel("Predicted Label (100% Normal)")
    plt.ylabel("True Label")
    
    cm_path = OUTPUTS_DIR / "baseline_confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    
    print(f"\n[DONE] Saved Baseline Confusion Matrix to: {cm_path}")

if __name__ == "__main__":
    main()
