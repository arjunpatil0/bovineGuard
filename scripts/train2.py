"""
Training Pipeline v3 — BovineGuard Phase 1A
Changes from v2:
  - Stronger augmentation: rotation + zoom crop (no TFA dependency)
  - class_names.json saved
  - per_cls_rec renamed to per_cls_f1
  - Per-class recall + F1 both printed
  - metrics_summary.json saved
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, recall_score)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

# ── Reproducibility ───────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.expanduser("~/bovineguard/data/dataset_v4")
OUTPUT_DIR = os.path.expanduser("~/bovineguard/outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE    = (128, 128)
BATCH_SIZE  = 32
EPOCHS      = 60
LR          = 3e-4
CLASS_NAMES = ["drinking_water", "foraging", "lying_down", "rumination", "stand"]

# Save class names immediately — needed for inference and Grad-CAM
with open(os.path.join(OUTPUT_DIR, "class_names.json"), "w") as f:
    json.dump(CLASS_NAMES, f, indent=2)
print("class_names.json saved.")

# ── Step 1: Collect filepaths + labels ───────────────────────────────────────
print("\n── Collecting file paths ─────────────────────────────────")
filepaths, labels = [], []

for idx, cls in enumerate(CLASS_NAMES):
    cls_dir = os.path.join(DATA_DIR, cls)
    if not os.path.isdir(cls_dir):
        print(f"  ⚠️  Missing folder: {cls}")
        continue
    files = [f for f in os.listdir(cls_dir) if f.endswith(".jpg")]
    for fname in files:
        filepaths.append(os.path.join(cls_dir, fname))
        labels.append(idx)

filepaths = np.array(filepaths)
labels    = np.array(labels)
print(f"Total samples: {len(filepaths)}")
print("Full dataset distribution:")
for idx, cls in enumerate(CLASS_NAMES):
    print(f"  {cls:<16} {np.sum(labels == idx)}")

# ── Step 2: Stratified split ──────────────────────────────────────────────────
train_paths, val_paths, train_labels, val_labels = train_test_split(
    filepaths, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

print("\nTrain distribution:")
for idx, cls in enumerate(CLASS_NAMES):
    print(f"  {cls:<16} {np.sum(train_labels == idx)}")

print("\nValidation distribution:")
for idx, cls in enumerate(CLASS_NAMES):
    print(f"  {cls:<16} {np.sum(val_labels == idx)}")

# ── Step 3: Class weights ─────────────────────────────────────────────────────
class_weights_arr = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=train_labels,
)
class_weight_dict = {i: float(w) for i, w in enumerate(class_weights_arr)}
print("\nClass weights:")
for i, cls in enumerate(CLASS_NAMES):
    print(f"  {cls:<16} → {class_weight_dict[i]:.4f}")

with open(os.path.join(OUTPUT_DIR, "class_weights.json"), "w") as f:
    json.dump({CLASS_NAMES[i]: class_weight_dict[i]
               for i in range(len(CLASS_NAMES))}, f, indent=2)

# ── Step 4: Augmentation + preprocessing ─────────────────────────────────────
# Rotation and zoom implemented natively — no TFA needed (incompatible TF 2.16)
# RandomRotation wraps around so ±0.08 ≈ ±8% of 360° ≈ ±28 degrees — too much.
# factor=0.05 gives ±18 degrees which is appropriate for posture variation.
augment_layer = tf.keras.Sequential([
    layers.RandomRotation(factor=0.05, fill_mode="nearest"),
    layers.RandomZoom(height_factor=(-0.1, 0.0), fill_mode="nearest"),
], name="augmentation")

def load_and_preprocess(path, label, augment=False):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0

    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.2)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.image.random_saturation(img, 0.8, 1.2)
        # Expand dims for layer call, then squeeze back
        img = tf.expand_dims(img, 0)
        img = augment_layer(img, training=True)
        img = tf.squeeze(img, 0)
        img = tf.clip_by_value(img, 0.0, 1.0)

    return img, label

AUTOTUNE = tf.data.AUTOTUNE

train_ds = (tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
            .shuffle(len(train_paths), seed=42)
            .map(lambda p, l: load_and_preprocess(p, l, augment=True),
                 num_parallel_calls=AUTOTUNE)
            .batch(BATCH_SIZE)
            .prefetch(AUTOTUNE))

val_ds = (tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
          .map(lambda p, l: load_and_preprocess(p, l, augment=False),
               num_parallel_calls=AUTOTUNE)
          .batch(BATCH_SIZE)
          .prefetch(AUTOTUNE))

# ── Step 5: Model ─────────────────────────────────────────────────────────────
print("\n── Building model ────────────────────────────────────────")

def build_model(num_classes):
    return models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

        # Block 1 — edges and boundaries
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        # Block 2 — shapes and contours
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        # Block 3 — posture patterns
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        # Head — GlobalAveragePooling: ~150k params vs 8.4M with Flatten
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name="bovineguard_cnn_v2")

model = build_model(len(CLASS_NAMES))
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# ── Step 6: Callbacks ─────────────────────────────────────────────────────────
cb_list = [
    callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1,
    ),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    ),
    callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    callbacks.CSVLogger(os.path.join(OUTPUT_DIR, "training_log.csv")),
]

# ── Step 7: Train ─────────────────────────────────────────────────────────────
print("\n── Training ──────────────────────────────────────────────")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=cb_list,
    verbose=1,
)

# ── Step 8: Evaluation ────────────────────────────────────────────────────────
print("\n── Evaluation ────────────────────────────────────────────")
y_true, y_pred = [], []
for images, label_batch in val_ds:
    preds = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(label_batch.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

report = classification_report(
    y_true, y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
)
print(report)
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

# ── Plots ─────────────────────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix — BovineGuard CNN v2")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history["accuracy"],     label="Train")
ax1.plot(history.history["val_accuracy"], label="Val")
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.legend()
ax2.plot(history.history["loss"],     label="Train")
ax2.plot(history.history["val_loss"], label="Val")
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.close()
print("Plots saved.")

# ── Checkpoint metrics ────────────────────────────────────────────────────────
macro_f1       = f1_score(y_true, y_pred, average="macro", zero_division=0)
per_cls_f1     = f1_score(y_true, y_pred, average=None,    zero_division=0)
per_cls_recall = recall_score(y_true, y_pred, average=None, zero_division=0,
                              labels=list(range(len(CLASS_NAMES))))

print("\n── Checkpoint ────────────────────────────────────────────")
print(f"  Macro F1 : {macro_f1:.4f}  (target > 0.60)")
print()
for i, cls in enumerate(CLASS_NAMES):
    recall = per_cls_recall[i]
    f1     = per_cls_f1[i]
    r_flag = "✅" if recall >= 0.40 else "⚠️ "
    print(f"  {r_flag} {cls:<16} recall={recall:.4f}  f1={f1:.4f}")

print()
if macro_f1 >= 0.60:
    print("  ✅ Macro F1 target met. Proceed to Grad-CAM (Step 4).")
else:
    print("  ⚠️  Macro F1 below 0.60.")
    stand_idx = CLASS_NAMES.index("stand")
    if per_cls_recall[stand_idx] < 0.65:
        print("  → Stand recall low: run prepare_dataset_v4.1 (±4 window, stand only).")
    print("  → If persists after data fix: move to EfficientNetB0 transfer learning.")

# ── Save metrics summary ──────────────────────────────────────────────────────
metrics_summary = {
    "macro_f1": float(macro_f1),
    "class_names": CLASS_NAMES,
    "per_class_recall": {CLASS_NAMES[i]: float(per_cls_recall[i])
                         for i in range(len(CLASS_NAMES))},
    "per_class_f1":    {CLASS_NAMES[i]: float(per_cls_f1[i])
                        for i in range(len(CLASS_NAMES))},
}
with open(os.path.join(OUTPUT_DIR, "metrics_summary.json"), "w") as f:
    json.dump(metrics_summary, f, indent=2)

print(f"\n  All outputs → {OUTPUT_DIR}")
print("──────────────────────────────────────────────────────────\n")
