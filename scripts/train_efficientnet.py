"""
Transfer Learning — BovineGuard Phase 1A
Backbone : EfficientNetB0 (ImageNet pretrained, frozen initially)
Dataset  : dataset_v4_1
Strategy : Two-phase training
  Phase 1 — train head only (backbone frozen), 20 epochs
  Phase 2 — fine-tune top 30 layers of backbone, lower LR, 40 epochs
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import EfficientNetB0
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, recall_score)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

tf.random.set_seed(42)
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.expanduser("~/bovineguard/data/dataset_v4_1")
OUTPUT_DIR = os.path.expanduser("~/bovineguard/outputs_efficientnet")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
# EfficientNetB0 expects 224x224
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
CLASS_NAMES = ["drinking_water", "foraging", "lying_down", "rumination", "stand"]

PHASE1_EPOCHS = 20   # head only
PHASE2_EPOCHS = 40   # fine-tune
PHASE1_LR     = 1e-3
PHASE2_LR     = 1e-4

with open(os.path.join(OUTPUT_DIR, "class_names.json"), "w") as f:
    json.dump(CLASS_NAMES, f, indent=2)

# ── Collect filepaths ─────────────────────────────────────────────────────────
print("\n── Collecting file paths ─────────────────────────────────")
filepaths, labels = [], []
for idx, cls in enumerate(CLASS_NAMES):
    cls_dir = os.path.join(DATA_DIR, cls)
    if not os.path.isdir(cls_dir):
        print(f"  ⚠️  Missing: {cls}")
        continue
    files = [f for f in os.listdir(cls_dir) if f.endswith(".jpg")]
    for fname in files:
        filepaths.append(os.path.join(cls_dir, fname))
        labels.append(idx)

filepaths = np.array(filepaths)
labels    = np.array(labels)
print(f"Total samples: {len(filepaths)}")
for idx, cls in enumerate(CLASS_NAMES):
    print(f"  {cls:<16} {np.sum(labels == idx)}")

# ── Stratified split ──────────────────────────────────────────────────────────
train_paths, val_paths, train_labels, val_labels = train_test_split(
    filepaths, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

print("\nTrain / Val split:")
for idx, cls in enumerate(CLASS_NAMES):
    tr = np.sum(train_labels == idx)
    va = np.sum(val_labels == idx)
    print(f"  {cls:<16} train={tr}  val={va}")

# ── Class weights ─────────────────────────────────────────────────────────────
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

# ── Data pipeline ─────────────────────────────────────────────────────────────
def load_and_preprocess(path, label, augment=False):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    # EfficientNetB0 expects [0, 255] — it has its own internal rescaling
    img = tf.cast(img, tf.float32)

    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.2)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.image.random_saturation(img, 0.8, 1.2)
        img = tf.clip_by_value(img, 0.0, 255.0)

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

# ── Build model ───────────────────────────────────────────────────────────────
print("\n── Building EfficientNetB0 model ─────────────────────────")

backbone = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
)
backbone.trainable = False   # Phase 1: frozen

inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = backbone(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

model = tf.keras.Model(inputs, outputs, name="bovineguard_efficientnet")
model.summary()

# ── Helper: evaluate and report ───────────────────────────────────────────────
def evaluate_and_report(model, val_ds, phase_name):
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
    print(f"\n── {phase_name} Evaluation ──────────────────────────────")
    print(report)

    with open(os.path.join(OUTPUT_DIR, f"report_{phase_name}.txt"), "w") as f:
        f.write(report)

    macro_f1       = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    per_cls_recall = recall_score(y_true, y_pred, average=None,   zero_division=0,
                                  labels=list(range(len(CLASS_NAMES))))
    per_cls_f1     = f1_score(y_true, y_pred, average=None,       zero_division=0)

    print(f"  Macro F1 : {macro_f1:.4f}  (target > 0.60)")
    for i, cls in enumerate(CLASS_NAMES):
        flag = "✅" if per_cls_recall[i] >= 0.40 else "⚠️ "
        print(f"  {flag} {cls:<16} recall={per_cls_recall[i]:.4f}  f1={per_cls_f1[i]:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Confusion Matrix — {phase_name}")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"cm_{phase_name}.png"), dpi=150)
    plt.close()

    metrics = {
        "macro_f1": float(macro_f1),
        "per_class_recall": {CLASS_NAMES[i]: float(per_cls_recall[i])
                              for i in range(len(CLASS_NAMES))},
        "per_class_f1":     {CLASS_NAMES[i]: float(per_cls_f1[i])
                              for i in range(len(CLASS_NAMES))},
    }
    with open(os.path.join(OUTPUT_DIR, f"metrics_{phase_name}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return macro_f1, y_true, y_pred

# ── Phase 1: Train head only ──────────────────────────────────────────────────
print("\n── Phase 1: Head training (backbone frozen) ──────────────")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

cb_phase1 = [
    callbacks.EarlyStopping(monitor="val_loss", patience=6,
                            restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                patience=3, min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "phase1_best.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1),
    callbacks.CSVLogger(os.path.join(OUTPUT_DIR, "log_phase1.csv")),
]

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    class_weight=class_weight_dict,
    callbacks=cb_phase1,
    verbose=1,
)

macro_f1_p1, _, _ = evaluate_and_report(model, val_ds, "phase1")

# ── Phase 2: Fine-tune top 30 layers ─────────────────────────────────────────
print("\n── Phase 2: Fine-tuning top 30 backbone layers ──────────")

backbone.trainable = True
# Freeze all except last 30 layers
for layer in backbone.layers[:-30]:
    layer.trainable = False

trainable_count = sum(1 for l in backbone.layers if l.trainable)
print(f"  Backbone layers unfrozen: {trainable_count} / {len(backbone.layers)}")

# Recompile at lower LR — critical after unfreezing
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

cb_phase2 = [
    callbacks.EarlyStopping(monitor="val_loss", patience=10,
                            restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                patience=5, min_lr=1e-7, verbose=1),
    callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "phase2_best.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1),
    callbacks.CSVLogger(os.path.join(OUTPUT_DIR, "log_phase2.csv")),
]

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE2_EPOCHS,
    class_weight=class_weight_dict,
    callbacks=cb_phase2,
    verbose=1,
)

macro_f1_p2, y_true, y_pred = evaluate_and_report(model, val_ds, "phase2")

# ── Training curves (both phases) ─────────────────────────────────────────────
acc1  = history1.history["accuracy"]
acc2  = history2.history["accuracy"]
vacc1 = history1.history["val_accuracy"]
vacc2 = history2.history["val_accuracy"]
loss1  = history1.history["loss"]
loss2  = history2.history["loss"]
vloss1 = history1.history["val_loss"]
vloss2 = history2.history["val_loss"]

all_acc  = acc1  + acc2
all_vacc = vacc1 + vacc2
all_loss  = loss1  + loss2
all_vloss = vloss1 + vloss2
phase2_start = len(acc1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(all_acc,  label="Train")
ax1.plot(all_vacc, label="Val")
ax1.axvline(phase2_start, color="gray", linestyle="--", label="Phase 2 start")
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.legend()

ax2.plot(all_loss,  label="Train")
ax2.plot(all_vloss, label="Val")
ax2.axvline(phase2_start, color="gray", linestyle="--", label="Phase 2 start")
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.close()
print("Training curves saved.")

# ── Final summary ─────────────────────────────────────────────────────────────
print("\n── Final Summary ─────────────────────────────────────────")
print(f"  Phase 1 macro F1 : {macro_f1_p1:.4f}")
print(f"  Phase 2 macro F1 : {macro_f1_p2:.4f}")
if macro_f1_p2 >= 0.60:
    print("  ✅ Target met. Proceed to Grad-CAM (Step 4).")
else:
    print("  ⚠️  Still below 0.60.")
    print("  → Check per-class recalls above.")
    print("  → Next option: MobileNetV2 or more data for failing classes.")
print(f"\n  Outputs → {OUTPUT_DIR}")
print("──────────────────────────────────────────────────────────\n")
