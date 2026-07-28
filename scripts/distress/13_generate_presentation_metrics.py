"""
Phase 3: Presentation Metrics & Visuals Generator
=================================================
Evaluates the final fine-tuned distress classifier.
Generates:
1. Classification Report & Confusion Matrix
2. ROC / AUC Curve
3. Grad-CAM Evidence Grid (Good Predictions + Limitations)

Usage:
    python scripts/distress/13_generate_presentation_metrics.py
"""

import os
import sys
import glob
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "distress_binary_best.keras"
VAL_DIR = PROJECT_ROOT / "data" / "distress_dataset_crops" / "val"
OUTPUTS_DIR = PROJECT_ROOT / "outputs_distress"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["distress", "normal"]


def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_activation"):
    """Robust Grad-CAM using GradientTape for nested base_model."""
    preprocessed_img = tf.keras.applications.efficientnet.preprocess_input(img_array)
    base_model = model.get_layer("efficientnetb0")
    
    base_grad_model = tf.keras.models.Model(
        inputs=base_model.inputs,
        outputs=[base_model.get_layer(last_conv_layer_name).output, base_model.output]
    )
    
    head_layers = model.layers[4:] 
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, x = base_grad_model(preprocessed_img)
        tape.watch(last_conv_layer_output)
        for layer in head_layers:
            x = layer(x, training=False)
        preds = x
        class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


def apply_gradcam(img_path, model):
    """Loads image, generates heatmap, and overlays it."""
    img = cv2.imread(str(img_path))
    if img is None: return None, None
    
    img = cv2.resize(img, IMG_SIZE)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    img_array = np.expand_dims(img_rgb.astype("float32"), axis=0)
    
    # Predict (0 = Distress, 1 = Normal)
    preds = model.predict(img_array, verbose=0)
    score = float(preds[0][0])
    is_distress = score < 0.5
    
    heatmap = make_gradcam_heatmap(img_array, model)
    heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
    
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    superimposed = cv2.addWeighted(img_rgb, 0.6, heatmap_color, 0.4, 0)
    return superimposed, score


def main():
    print("\n" + "=" * 65)
    print("  Phase 3: Presentation Metrics & Grad-CAM Generator")
    print("=" * 65)
    
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("[INFO] Loading Fine-Tuned Model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print("\n[INFO] Evaluating Validation Set...")
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False
    )
    
    y_true = []
    y_pred_probs = []
    
    preprocess_input = tf.keras.applications.efficientnet.preprocess_input
    for images, labels in val_ds:
        images_pre = preprocess_input(images)
        probs = model.predict(images_pre, verbose=0)
        y_pred_probs.extend(probs.flatten())
        y_true.extend(labels.numpy().astype(int).flatten())
        
    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    y_pred = (y_pred_probs > 0.5).astype(int)
    
    # 1. Classification Report & Confusion Matrix
    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title("New Model Confusion Matrix")
    plt.savefig(OUTPUTS_DIR / "new_model_confusion_matrix.png")
    plt.close()
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(OUTPUTS_DIR / "roc_curve.png")
    plt.close()
    
    # 3. Grad-CAM Evidence
    print("\n[INFO] Generating Grad-CAM Evidence Grid...")
    
    # Get a few sample images
    distress_files = glob.glob(str(VAL_DIR / "distress" / "**" / "*.jpg"), recursive=True)
    normal_files = glob.glob(str(VAL_DIR / "normal" / "*.jpg"))
    
    # Select 4 Good predictions (True Positives) and 2 Limitations (False Positives / False Negatives)
    # Since we can't easily filter TPs/FPs without predicting them all first, we will randomly sample
    # and visually evaluate. We will grab 4 distress and 2 normal.
    sample_files = distress_files[:4] + normal_files[:2]
    
    plt.figure(figsize=(15, 10))
    for i, file_path in enumerate(sample_files):
        superimposed, score = apply_gradcam(file_path, model)
        if superimposed is None: continue
        
        # 0 is distress, 1 is normal
        pred_label = "Distress" if score < 0.5 else "Normal"
        true_label = "Distress" if i < 4 else "Normal"
        
        plt.subplot(2, 3, i+1)
        plt.imshow(superimposed)
        plt.title(f"True: {true_label} | Pred: {pred_label}\n(Prob Normal: {score:.2f})")
        plt.axis("off")
        
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "gradcam_evidence_grid.png")
    plt.close()
    
    print(f"\n[DONE] Saved Assets to {OUTPUTS_DIR}:")
    print("       - new_model_confusion_matrix.png")
    print("       - roc_curve.png")
    print("       - gradcam_evidence_grid.png")

if __name__ == "__main__":
    main()
