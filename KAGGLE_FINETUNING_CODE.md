# Phase 2: Final Distress Fine-Tuning (Kaggle Code)

Ah, I completely understand now! If we dump the *entire* CBVD-5 dataset in, the "Normal" class will become far too massive, and the model will become lazy and start predicting "Normal" for everything again. 

We only want to sample *just enough* from CBVD-5 to make the Normal class slightly larger than the Distress class (e.g., 20-50% larger).

The updated code below dynamically counts how many distress crops you have, calculates the exact deficit needed to make the Normal class **30% larger** than the Distress class, and evenly, randomly samples that exact number from the 5 CBVD-5 classes.

### Copy this code into your Kaggle cell tomorrow:

```python
import os
import shutil
import random
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# ==========================================
# 1. Paths & Configuration
# ==========================================
# Change these paths to match your mounted Kaggle datasets
DISTRESS_DATA_DIR = "/kaggle/input/distress-dataset-crops" 
CBVD5_DATA_DIR = "/kaggle/input/cbvd5-dataset" 

# We will create a new working directory to combine the datasets safely
COMBINED_DIR = "/kaggle/working/combined_dataset"
COMBINED_TRAIN = os.path.join(COMBINED_DIR, "train")
COMBINED_VAL = os.path.join(COMBINED_DIR, "val")

PHASE8_MODEL_PATH = "/kaggle/input/distress-model/distress_binary_best.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
LEARNING_RATE = 1e-5
EPOCHS = 15

# ==========================================
# 2. Dynamic Dataset Sampling & Clubbing
# ==========================================
print("[INFO] Building Combined Dataset...")

# Copy original distress dataset structure
shutil.copytree(os.path.join(DISTRESS_DATA_DIR, "train"), COMBINED_TRAIN)
shutil.copytree(os.path.join(DISTRESS_DATA_DIR, "val"), COMBINED_VAL)

cbvd5_classes = ["drinking_water", "foraging", "lying_down", "rumination", "stand"]

# --- DYNAMIC SAMPLING FOR TRAINING ---
distress_train_count = len(os.listdir(os.path.join(COMBINED_TRAIN, "distress")))
normal_train_count = len(os.listdir(os.path.join(COMBINED_TRAIN, "normal")))

# We want the Normal class to be 30% larger than the Distress class
target_normal_train = int(distress_train_count * 1.3)
train_needed = max(0, target_normal_train - normal_train_count)
train_per_class = train_needed // 5

print(f"[INFO] Train Distress: {distress_train_count} | Train Normal: {normal_train_count}")
print(f"[INFO] Need {train_needed} more normal images to reach target ({target_normal_train}).")
print(f"[INFO] Randomly sampling {train_per_class} images from each of the 5 CBVD-5 classes...")

for cls in cbvd5_classes:
    cls_path = os.path.join(CBVD5_DATA_DIR, "train", cls)
    if os.path.exists(cls_path):
        images = os.listdir(cls_path)
        sampled = random.sample(images, min(len(images), train_per_class))
        for img in sampled:
            shutil.copy(os.path.join(cls_path, img), os.path.join(COMBINED_TRAIN, "normal", f"cbvd5_{cls}_{img}"))

# --- DYNAMIC SAMPLING FOR VALIDATION ---
distress_val_count = len(os.listdir(os.path.join(COMBINED_VAL, "distress")))
normal_val_count = len(os.listdir(os.path.join(COMBINED_VAL, "normal")))

target_normal_val = int(distress_val_count * 1.3)
val_needed = max(0, target_normal_val - normal_val_count)
val_per_class = val_needed // 5

for cls in cbvd5_classes:
    cls_path = os.path.join(CBVD5_DATA_DIR, "val", cls)
    if os.path.exists(cls_path):
        images = os.listdir(cls_path)
        sampled = random.sample(images, min(len(images), val_per_class))
        for img in sampled:
            shutil.copy(os.path.join(cls_path, img), os.path.join(COMBINED_VAL, "normal", f"cbvd5_{cls}_{img}"))

print("[INFO] Dataset successfully clubbed and perfectly balanced!")

# ==========================================
# 3. Load Combined Datasets
# ==========================================
train_ds = tf.keras.utils.image_dataset_from_directory(
    COMBINED_TRAIN,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    COMBINED_VAL,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 4. Load Phase 8 Model & Train
# ==========================================
print("[INFO] Loading Phase 8 Distress Model...")
model = tf.keras.models.load_model(PHASE8_MODEL_PATH)

# Use a very low learning rate to gently integrate the new normal data without destroying distress weights
optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.AUC(name='auc')
    ]
)

checkpoint = ModelCheckpoint(
    "distress_cbvd5_combined_best.keras",
    monitor="val_recall",
    save_best_only=True,
    mode="max",
    verbose=1
)

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-7)
early_stop = EarlyStopping(monitor='val_recall', patience=4, restore_best_weights=True, mode="max")

print("[INFO] Starting Phase 2 Fine-Tuning...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint, reduce_lr, early_stop]
)

print("[DONE] Best combined model saved as 'distress_cbvd5_combined_best.keras'")
```
