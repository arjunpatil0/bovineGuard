"""
Training Pipeline — BovineGuard Phase 1A
5-class cattle behaviour CNN on dataset_v4.

Architecture : Custom 3-block CNN
Framework    : TensorFlow 2.16.2 + tensorflow-metal (Apple M2 MPS)
Dataset      : ~/bovineguard/data/dataset_v4
Classes      : stand, lying_down, foraging, drinking_water, rumination

Design decisions:
- Weighted loss to handle class imbalance (stand underrepresented)
- Heavy augmentation on stand via sample_weight or class_weight
- EarlyStopping on val_loss, patience=8
- ReduceLROnPlateau to escape flat regions
- Saves best model only (not last epoch)
- Full metrics report after training
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import json

# ── Reproducibility ───────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.expanduser("~/bovineguard/data/dataset_v4")
OUTPUT_DIR  = os.path.expanduser("~/bovineguard/outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
IMG_SIZE   = (128, 128)
BATCH_SIZE = 32
EPOCHS     = 60
LR         = 1e-3

CLASS_NAMES = ["stand", "lying_down", "foraging", "drinking_water", "rumination"]

# ── Data loading ──────────────────────────────────────────────────────────────
print("\n── Loading dataset ───────────────────────────────────────")

raw_train = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=None,        # unbatched so we can compute class weights
    label_mode="int",
    shuffle=True,
)

raw_val = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=None,
    label_mode="int",
    shuffle=False,
)

print("Raw train class names:", raw_train.class_names)
print("Raw val class names:", raw_val.class_names)

CLASS_NAMES = raw_train.class_names
print("Detected class names:", CLASS_NAMES)

# ── Compute class weights from training labels ────────────────────────────────
print("Computing class weights...")
train_labels = np.array([label.numpy() for _, label in raw_train])
class_weights_arr = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=train_labels,
)
class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
print("Class weights:")
for i, cls in enumerate(CLASS_NAMES):
    print(f"  {cls:<16} → {class_weight_dict[i]:.4f}")

# Save class weights for inference reference
with open(os.path.join(OUTPUT_DIR, "class_weights.json"), "w") as f:
    json.dump({CLASS_NAMES[i]: float(class_weight_dict[i])
               for i in range(len(CLASS_NAMES))}, f, indent=2)

# ── Augmentation (GPU-accelerated via tf.keras layers) ───────────────────────
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),           # ±10 degrees
    layers.RandomZoom(0.1),               # ±10% zoom
    layers.RandomBrightness(0.2),         # handles barn lighting variation
    layers.RandomContrast(0.2),
], name="augmentation")

def preprocess_train(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = augmentation(image, training=True)
    return image, label

def preprocess_val(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

# ── Build tf.data pipelines ───────────────────────────────────────────────────
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (raw_train
            .map(preprocess_train, num_parallel_calls=AUTOTUNE)
            .batch(BATCH_SIZE)
            .prefetch(AUTOTUNE))

val_ds = (raw_val
          .map(preprocess_val, num_parallel_calls=AUTOTUNE)
          .batch(BATCH_SIZE)
          .prefetch(AUTOTUNE))

print(f"Training samples   : {len(train_labels)}")
print(f"Validation samples : {int(len(train_labels) * 0.25)}")

# ── Model architecture ────────────────────────────────────────────────────────
print("\n── Building model ────────────────────────────────────────")

def build_model(num_classes):
    model = models.Sequential([
        # Input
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

        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="bovineguard_cnn")
    return model

model = build_model(len(CLASS_NAMES))
model.summary()

# ── Compile ───────────────────────────────────────────────────────────────────
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# ── Callbacks ─────────────────────────────────────────────────────────────────
cb_list = [
    callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1,
    ),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1,
    ),
    callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    callbacks.CSVLogger(
        os.path.join(OUTPUT_DIR, "training_log.csv")
    ),
]

# ── Train ─────────────────────────────────────────────────────────────────────
print("\n── Training ──────────────────────────────────────────────")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=cb_list,
    verbose=1,
)

# ── Evaluation ────────────────────────────────────────────────────────────────
print("\n── Evaluation ────────────────────────────────────────────")

# Collect val predictions
y_true, y_pred = [], []
for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(labels.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Classification report
report = classification_report(
y_true,
y_pred,
labels=list(range(len(CLASS_NAMES))),
target_names=CLASS_NAMES,
digits=4,
zero_division=0
)
print(report)
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

# ── Confusion matrix plot ─────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix — BovineGuard CNN")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("Confusion matrix saved.")

# ── Training curves plot ──────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history["accuracy"],     label="Train Accuracy")
ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.legend()

ax2.plot(history.history["loss"],     label="Train Loss")
ax2.plot(history.history["val_loss"], label="Val Loss")
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.close()
print("Training curves saved.")

# ── Stand recall checkpoint ───────────────────────────────────────────────────
from sklearn.metrics import recall_score
per_class_recall = recall_score(y_true, y_pred, average=None,
                                labels=list(range(len(CLASS_NAMES))))
stand_recall = per_class_recall[CLASS_NAMES.index("stand")]

print(f"\n── Stand recall checkpoint ───────────────────────────────")
print(f"  Stand recall : {stand_recall:.4f}")
if stand_recall < 0.65:
    print("  ⚠️  Below 0.65 threshold.")
    print("  → Run prepare_dataset_v4.1 with ±4 window for stand only.")
    print("  → Retrain and check again.")
else:
    print("  ✅ Stand recall acceptable. Proceed to Grad-CAM.")

print(f"\n  All outputs saved to: {OUTPUT_DIR}")
print("──────────────────────────────────────────────────────────\n")
