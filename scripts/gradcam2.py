"""
Grad-CAM Visualisation — BovineGuard Step 4
Loads phase2_best.keras and generates heatmaps for:
  - 2 correct predictions per class (10 images total)
  - up to 3 misclassified examples if they exist

Output:
  outputs_efficientnet/gradcam/
    correct_{class}_{n}.png     — correct prediction heatmaps
    wrong_{true}_{pred}_{n}.png — misclassified heatmaps
    gradcam_grid.png            — presentation-ready grid
"""

import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2
from sklearn.model_selection import train_test_split

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR  = os.path.expanduser("~/bovineguard/outputs_efficientnet")
MODEL_PATH  = os.path.join(OUTPUT_DIR, "phase2_best.keras")
DATA_DIR    = os.path.expanduser("~/bovineguard/data/dataset_v4_1")
GRADCAM_DIR = os.path.join(OUTPUT_DIR, "gradcam")
os.makedirs(GRADCAM_DIR, exist_ok=True)

IMG_SIZE    = (224, 224)
CLASS_NAMES = json.load(open(os.path.join(OUTPUT_DIR, "class_names.json")))

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

# ── Rebuild same val split used during training ───────────────────────────────
print("Rebuilding validation split...")
filepaths, labels = [], []
for idx, cls in enumerate(CLASS_NAMES):
    cls_dir = os.path.join(DATA_DIR, cls)
    for fname in os.listdir(cls_dir):
        if fname.endswith(".jpg"):
            filepaths.append(os.path.join(cls_dir, fname))
            labels.append(idx)

filepaths = np.array(filepaths)
labels    = np.array(labels)

_, val_paths, _, val_labels = train_test_split(
    filepaths, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)
print(f"Validation samples: {len(val_paths)}")

# ── Find the last Conv layer in EfficientNetB0 backbone ───────────────────────
backbone = model.get_layer("efficientnetb0")
last_conv_layer = None
for layer in reversed(backbone.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer
        break
print(f"Last conv layer: {last_conv_layer.name}")

# ── Grad-CAM function ─────────────────────────────────────────────────────────
def compute_gradcam(img_array, model, backbone, last_conv_layer):
    """
    Correct approach for nested Functional models.
    Builds a feature extractor from backbone input → last conv output,
    then computes gradients of the predicted class score w.r.t. conv output.
    """
    # Model 1: full input → last conv feature map (through backbone)
    conv_model = tf.keras.models.Model(
        inputs  = backbone.input,
        outputs = backbone.get_layer(last_conv_layer.name).output,
    )

    # Model 2: last conv feature map → final prediction
    # We need to trace from backbone output → GAP → Dense → softmax
    # Easier: just use the full model for predictions separately
    with tf.GradientTape() as tape:
        inputs      = tf.cast(img_array, tf.float32)
        conv_output = conv_model(inputs, training=False)  # (1, H, W, C)
        tape.watch(conv_output)

        # Pass conv output through the rest of the model manually
        x = model.get_layer("global_average_pooling2d")(conv_output)
        x = model.get_layer("batch_normalization")(x, training=False)
        x = model.get_layer("dense")(x)
        x = model.get_layer("dropout")(x, training=False)
        predictions = model.get_layer("dense_1")(x)

        pred_idx    = tf.argmax(predictions[0])
        class_score = predictions[:, pred_idx]

    grads        = tape.gradient(class_score, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_output[0].numpy()
    heatmap  = np.einsum("ijc,c->ij", conv_out, pooled_grads.numpy())
    heatmap  = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    return heatmap, int(pred_idx.numpy()), float(predictions[0][pred_idx].numpy())
def load_image(path):
    """Returns (img_array for model, img_rgb for display)"""
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img_array = tf.cast(img, tf.float32)            # [0,255] for EfficientNet
    img_rgb   = (img_array.numpy() / 255.0)         # [0,1] for display
    return tf.expand_dims(img_array, 0), img_rgb

def overlay_heatmap(img_rgb, heatmap, alpha=0.55):
    """Overlays Grad-CAM heatmap on original image."""
    heatmap[heatmap < 0.35] = 0
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
    overlaid = alpha * heatmap_colored + (1 - alpha) * img_rgb
    return np.clip(overlaid, 0, 1)

# ── Run predictions on all val images ─────────────────────────────────────────
print("Running predictions on validation set...")

correct_per_class = {i: [] for i in range(len(CLASS_NAMES))}
wrong_examples    = []

for path, true_label in zip(val_paths, val_labels):
    img_array, img_rgb = load_image(path)
    heatmap, pred_label, confidence = compute_gradcam(
        img_array, model, backbone, last_conv_layer)

    if pred_label == true_label:
        if len(correct_per_class[true_label]) < 2:
            correct_per_class[true_label].append(
                (img_rgb, heatmap, confidence, path))
    else:
        if len(wrong_examples) < 3:
            wrong_examples.append(
                (img_rgb, heatmap, true_label, pred_label, confidence, path))

    # Stop early if we have everything we need
    all_correct = all(len(v) >= 2 for v in correct_per_class.values())
    if all_correct and len(wrong_examples) >= 3:
        break

print(f"Correct examples collected: "
      f"{sum(len(v) for v in correct_per_class.values())}")
print(f"Wrong examples collected  : {len(wrong_examples)}")

# ── Save individual correct heatmaps ──────────────────────────────────────────
for cls_idx, examples in correct_per_class.items():
    cls_name = CLASS_NAMES[cls_idx]
    for n, (img_rgb, heatmap, conf, path) in enumerate(examples):
        overlaid = overlay_heatmap(img_rgb, heatmap)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original")
        axes[0].axis("off")
        axes[1].imshow(overlaid)
        axes[1].set_title(f"Grad-CAM\n{cls_name} ({conf:.2%})")
        axes[1].axis("off")
        plt.tight_layout()
        out_path = os.path.join(GRADCAM_DIR, f"correct_{cls_name}_{n}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()

# ── Save individual wrong heatmaps ────────────────────────────────────────────
for n, (img_rgb, heatmap, true_l, pred_l, conf, path) in enumerate(wrong_examples):
    overlaid = overlay_heatmap(img_rgb, heatmap)
    true_name = CLASS_NAMES[true_l]
    pred_name = CLASS_NAMES[pred_l]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"True: {true_name}")
    axes[0].axis("off")
    axes[1].imshow(overlaid)
    axes[1].set_title(f"Predicted: {pred_name} ({conf:.2%})")
    axes[1].axis("off")
    plt.tight_layout()
    out_path = os.path.join(
        GRADCAM_DIR, f"wrong_{true_name}_{pred_name}_{n}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()

# ── Build presentation grid ───────────────────────────────────────────────────
print("Building presentation grid...")

n_correct_cols = 2   # 2 examples per class
n_classes      = len(CLASS_NAMES)
n_wrong        = len(wrong_examples)

# Grid: rows = classes + 1 wrong row, cols = original | heatmap | original | heatmap
fig = plt.figure(figsize=(20, (n_classes + (1 if n_wrong else 0)) * 4))
gs  = gridspec.GridSpec(
    n_classes + (1 if n_wrong else 0),
    n_correct_cols * 2,
    figure=fig,
    hspace=0.4,
    wspace=0.1,
)

for cls_idx in range(n_classes):
    cls_name = CLASS_NAMES[cls_idx]
    examples = correct_per_class[cls_idx]
    for col, (img_rgb, heatmap, conf, _) in enumerate(examples):
        overlaid = overlay_heatmap(img_rgb, heatmap)
        ax_orig = fig.add_subplot(gs[cls_idx, col * 2])
        ax_heat = fig.add_subplot(gs[cls_idx, col * 2 + 1])
        ax_orig.imshow(img_rgb)
        ax_orig.axis("off")
        if col == 0:
            ax_orig.set_ylabel(cls_name, fontsize=11, fontweight="bold",
                               rotation=0, labelpad=60, va="center")
        ax_heat.imshow(overlaid)
        ax_heat.set_title(f"{conf:.2%}", fontsize=9)
        ax_heat.axis("off")

if n_wrong > 0:
    row = n_classes
    for col, (img_rgb, heatmap, true_l, pred_l, conf, _) in \
            enumerate(wrong_examples[:n_correct_cols]):
        overlaid  = overlay_heatmap(img_rgb, heatmap)
        true_name = CLASS_NAMES[true_l]
        pred_name = CLASS_NAMES[pred_l]
        ax_orig = fig.add_subplot(gs[row, col * 2])
        ax_heat = fig.add_subplot(gs[row, col * 2 + 1])
        ax_orig.imshow(img_rgb)
        ax_orig.axis("off")
        if col == 0:
            ax_orig.set_ylabel("Misclassified", fontsize=11,
                               fontweight="bold", color="red",
                               rotation=0, labelpad=60, va="center")
        ax_heat.imshow(overlaid)
        ax_heat.set_title(
            f"True:{true_name}\nPred:{pred_name} ({conf:.2%})",
            fontsize=8, color="red")
        ax_heat.axis("off")

fig.suptitle("Grad-CAM — BovineGuard EfficientNetB0\n"
             "Left: Original | Right: Model Attention Heatmap",
             fontsize=13, fontweight="bold")

grid_path = os.path.join(GRADCAM_DIR, "gradcam_grid.png")
plt.savefig(grid_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"\n── Grad-CAM Complete ─────────────────────────────────────")
print(f"  Individual heatmaps : {GRADCAM_DIR}/correct_*.png")
print(f"  Misclassified       : {GRADCAM_DIR}/wrong_*.png")
print(f"  Presentation grid   : {grid_path}")
print(f"\n  ✅ Verify heatmaps focus on cow body/joints")
print(f"     not background, stall walls, or floor.")
print(f"  → If attention is on background: flag for review.")
print(f"  → If attention is on body: proceed to Step 5 (Anomaly Score).")
print("──────────────────────────────────────────────────────────\n")
