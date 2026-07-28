"""
Phase 8 — Train Binary Distress Classifier
==========================================
Trains an EfficientNetB0 binary classifier (Normal vs Distress) on the cow crops.
Utilizes Transfer Learning, Data Augmentation, and Class Weights to prevent overfitting.

Outputs:
    models/distress_binary_best.keras
    outputs_distress/training_curves.png
    outputs_distress/training_metrics.json

Usage:
    python scripts/distress/09_train_distress_classifier.py --epochs 25
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Suppress TF logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import layers, models, applications, callbacks

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CROPS_ROOT   = PROJECT_ROOT / "data" / "distress_dataset_crops"
MODELS_DIR   = PROJECT_ROOT / "models"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs_distress"

TRAIN_DIR    = CROPS_ROOT / "train"
VAL_DIR      = CROPS_ROOT / "val"
TEST_DIR     = CROPS_ROOT / "test"

BEST_MODEL   = MODELS_DIR / "distress_binary_best.keras"
METRICS_JSON = OUTPUTS_DIR / "training_metrics.json"
PLOT_FILE    = OUTPUTS_DIR / "training_curves.png"

# Hyperparams
IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def get_class_weights(dataset):
    """Calculates class weights dynamically based on the dataset distribution."""
    labels = []
    for _, y in dataset.unbatch():
        labels.append(y.numpy())
    
    labels = np.array(labels)
    total = len(labels)
    
    counts = np.bincount(labels)
    weight_0 = (1 / counts[0]) * (total / 2.0)
    weight_1 = (1 / counts[1]) * (total / 2.0)
    
    return {0: weight_0, 1: weight_1}, counts


def build_model():
    """Builds the EfficientNetB0 binary classifier with built-in augmentation."""
    # Data Augmentation layer (active only during training)
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="data_augmentation")

    # Base Model (Transfer Learning)
    base_model = applications.EfficientNetB0(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # Freeze base model

    # Head
    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = data_augmentation(inputs)
    x = applications.efficientnet.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            "accuracy", 
            tf.keras.metrics.Precision(name="precision"), 
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )
    
    return model


def plot_history(history, save_path):
    """Plots and saves accuracy and loss curves."""
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, "b-", label="Training Acc")
    plt.plot(epochs, val_acc, "r--", label="Validation Acc")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, "b-", label="Training Loss")
    plt.plot(epochs, val_loss, "r--", label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train Binary Distress Classifier")
    parser.add_argument("--epochs", type=int, default=25, help="Max training epochs")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  Phase 8 — Model Architecture & Training")
    print("=" * 65)
    
    if not TRAIN_DIR.exists() or not VAL_DIR.exists():
        print(f"[ERROR] Crops not found. Run Phase 7 first.")
        sys.exit(1)
        
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("\n[INFO] Loading Datasets...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=True
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    )
    
    class_names = train_ds.class_names
    print(f"\n[INFO] Classes detected: {class_names}")
    # We expect normal (0) and distress (1) based on alphabetical ordering
    
    print("\n[INFO] Computing Class Weights...")
    class_weights, counts = get_class_weights(train_ds)
    print(f"       Class 0 ({class_names[0]}): {counts[0]} samples | Weight: {class_weights[0]:.3f}")
    print(f"       Class 1 ({class_names[1]}): {counts[1]} samples | Weight: {class_weights[1]:.3f}")
    
    # Optimize datasets for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    
    print("\n[INFO] Building EfficientNetB0 Model...")
    model = build_model()
    model.summary()
    
    # Callbacks
    cb_early = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    cb_plateau = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1)
    cb_checkpoint = callbacks.ModelCheckpoint(filepath=str(BEST_MODEL), monitor="val_loss", save_best_only=True)
    
    print("\n[INFO] Starting Training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=[cb_early, cb_plateau, cb_checkpoint],
        verbose=1
    )
    
    print(f"\n[INFO] Training complete. Plotting curves to {PLOT_FILE}")
    plot_history(history, PLOT_FILE)
    
    # Save metrics
    best_epoch = np.argmin(history.history["val_loss"])
    metrics = {
        "best_epoch": int(best_epoch + 1),
        "val_loss": float(history.history["val_loss"][best_epoch]),
        "val_accuracy": float(history.history["val_accuracy"][best_epoch]),
        "val_precision": float(history.history["val_precision"][best_epoch]),
        "val_recall": float(history.history["val_recall"][best_epoch]),
        "val_auc": float(history.history["val_auc"][best_epoch]),
        "class_mapping": {0: class_names[0], 1: class_names[1]}
    }
    
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"\n{'─' * 65}")
    print("[DONE] Phase 8 Complete.")
    print(f"       Best Model : {BEST_MODEL}")
    print(f"       Val AUC    : {metrics['val_auc']:.3f}")
    print("\nNext step: run  python scripts/distress/10_evaluate_model.py\n")


if __name__ == "__main__":
    main()
