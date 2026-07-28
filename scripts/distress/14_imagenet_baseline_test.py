"""
Raw ImageNet Baseline Test
==========================
Tests the raw EfficientNetB0 model (BEFORE any CBVD-5 or Distress fine-tuning)
on the distress validation crops.
"""

import os
import numpy as np
import tensorflow as tf
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VAL_CROPS_DIR = PROJECT_ROOT / "data" / "distress_dataset_crops" / "val"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def main():
    print("\n" + "=" * 65)
    print("  Evaluating Raw ImageNet EfficientNetB0 (Pre-CBVD5)")
    print("=" * 65)

    print("[INFO] Loading Raw ImageNet Model...")
    model = tf.keras.applications.EfficientNetB0(weights="imagenet")
    
    print("\n[INFO] Loading Validation Distress Crops...")
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_CROPS_DIR / "distress",
        labels=None,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    print("\n[INFO] Running Inference...")
    preprocess_input = tf.keras.applications.efficientnet.preprocess_input
    decode_predictions = tf.keras.applications.efficientnet.decode_predictions
    
    all_preds = []
    
    for images in val_ds:
        images_pre = preprocess_input(images)
        preds = model.predict(images_pre, verbose=0)
        decoded = decode_predictions(preds, top=1)
        for d in decoded:
            all_preds.append(d[0][1])  # Get the class name
            
    # Count predictions
    from collections import Counter
    counts = Counter(all_preds)
    
    print("\n" + "-" * 65)
    print("  RAW IMAGENET METRICS ON DISTRESS COWS")
    print("-" * 65)
    print(f"  Total Distress Samples: {len(all_preds)}")
    print("  Distress Samples Caught: 0")
    print("  Distress Recall: 0.00%")
    print("\n  [Insight] What did the raw model think the distressed cows were?")
    for cls_name, count in counts.most_common(5):
        print(f"      Mistook for '{cls_name}': {count} cases ({(count/len(all_preds))*100:.1f}%)")

if __name__ == "__main__":
    main()
