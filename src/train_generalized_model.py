"""Train a regularized, webcam-invariant 9-class ISL Temporal CNN model.

Uses the exact saved dataset split (``outputs/landmark_features.npz`` and
``outputs/dataset_split_indices.npz``) and ``models/label_mapping.json`` while
applying domain-invariant landmark normalization and realistic webcam data
augmentation so live webcam predictions generalize without overfitting.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

from src import MODELS_DIR, OUTPUTS_DIR, resolve_model_file
from src.data_preprocessing import (
    NUM_FRAMES,
    NUM_INVARIANT_FEATURES,
    extract_invariant_sequence_features,
)

GENERALIZED_MODEL_PATH = MODELS_DIR / "signbridge_cnn_generalized.keras"
EVAL_REPORT_PATH = OUTPUTS_DIR / "generalized_model_evaluation.json"


def augment_webcam_sequences(
    X_in: np.ndarray,
    y_in: np.ndarray,
    copies: int = 28,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic webcam variations from raw ``(N, 30, 126)`` sequences."""
    rng = np.random.default_rng(seed)
    n_samples = len(X_in)
    x_batches = [X_in.copy()]
    y_batches = [y_in.copy()]

    for _ in range(copies):
        xb = X_in.copy().reshape(n_samples, NUM_FRAMES, 2, 21, 3)
        for i in range(n_samples):
            pts = xb[i]
            active = np.any(pts != 0, axis=(2, 3))

            # Temporal speed and start-offset warp
            speed = rng.uniform(0.75, 1.30)
            center = 14.5 + rng.uniform(-3.0, 3.0)
            t_idx = np.clip(
                np.round((np.arange(NUM_FRAMES) - 14.5) / speed + center).astype(int),
                0,
                NUM_FRAMES - 1,
            )
            pts = pts[t_idx]
            active = active[t_idx]

            # Scale, aspect-ratio, rotation, and translation jitter
            sx = rng.uniform(0.70, 2.20)
            sy = sx * rng.uniform(0.88, 1.15)
            dx = rng.uniform(-0.18, 0.18)
            dy = rng.uniform(-0.18, 0.14)
            valid_pts = pts[active]
            cx = float(valid_pts[:, :, 0].mean()) if len(valid_pts) else 0.5
            cy = float(valid_pts[:, :, 1].mean()) if len(valid_pts) else 0.65

            ang = rng.uniform(-0.15, 0.15)
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            for t in range(NUM_FRAMES):
                for h in range(2):
                    if active[t, h]:
                        rx = (pts[t, h, :, 0] - cx) * sx
                        ry = (pts[t, h, :, 1] - cy) * sy
                        pts[t, h, :, 0] = np.clip((rx * ca - ry * sa) + cx + dx, 0.0, 1.0)
                        pts[t, h, :, 1] = np.clip((rx * sa + ry * ca) + cy + dy, 0.0, 1.0)
                        pts[t, h, :, 2] = pts[t, h, :, 2] * sx

            # Brief frame dropout & occasional single-hand occlusion
            if rng.random() < 0.65:
                pts[rng.random((NUM_FRAMES, 2)) < rng.uniform(0.05, 0.22)] = 0.0
            if rng.random() < 0.20:
                pts[:, int(rng.integers(0, 2))] = 0.0

            nz = np.any(pts != 0, axis=(2, 3))
            pts[nz] = pts[nz] + rng.normal(0.0, 0.004, size=pts.shape)[nz]
            xb[i] = pts

        x_batches.append(xb.reshape(n_samples, NUM_FRAMES, -1))
        y_batches.append(y_in.copy())

    return np.concatenate(x_batches, axis=0), np.concatenate(y_batches, axis=0)


def build_generalized_cnn(num_classes: int = 9) -> tf.keras.Model:
    """Build the regularized 153-feature Temporal CNN."""
    reg = tf.keras.regularizers.l2(5e-4)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(NUM_FRAMES, NUM_INVARIANT_FEATURES)),
            tf.keras.layers.SpatialDropout1D(0.15),
            tf.keras.layers.Conv1D(
                64, 3, padding="same", activation="relu", kernel_regularizer=reg
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(2),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Conv1D(
                128, 3, padding="same", activation="relu", kernel_regularizer=reg
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg),
            tf.keras.layers.Dropout(0.40),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=["accuracy"],
    )
    return model


def train_and_save(
    output_path: Path = GENERALIZED_MODEL_PATH,
    report_path: Path = EVAL_REPORT_PATH,
) -> dict:
    """Train on the official train split, validate, test, and save artifacts."""
    features_npz = OUTPUTS_DIR / "landmark_features.npz"
    split_npz = OUTPUTS_DIR / "dataset_split_indices.npz"
    mapping_path = resolve_model_file("label_mapping.json")

    data = np.load(features_npz, allow_pickle=True)
    splits = np.load(split_npz)
    X = data["X"]
    labels = data["labels"]
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    with mapping_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    y = np.array([mapping[str(lbl)] for lbl in labels], dtype=np.int32)
    num_classes = len(mapping)

    tf.keras.utils.set_random_seed(42)
    X_aug_tr, y_aug_tr = augment_webcam_sequences(
        X[train_idx], y[train_idx], copies=28, seed=42
    )

    X_inv_tr_aug = extract_invariant_sequence_features(X_aug_tr)
    X_inv_va = extract_invariant_sequence_features(X[val_idx])
    y_inv_tr_oh = tf.keras.utils.to_categorical(y_aug_tr, num_classes)
    y_inv_va_oh = tf.keras.utils.to_categorical(y[val_idx], num_classes)

    model = build_generalized_cnn(num_classes=num_classes)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
        ),
    ]
    model.fit(
        X_inv_tr_aug,
        y_inv_tr_oh,
        validation_data=(X_inv_va, y_inv_va_oh),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        verbose=0,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)

    metrics = {}
    for split_name, idxs in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        preds = np.argmax(
            model.predict(extract_invariant_sequence_features(X[idxs]), verbose=0),
            axis=1,
        )
        metrics[f"{split_name}_accuracy"] = round(
            float(accuracy_score(y[idxs], preds)), 4
        )

    X_te = X[test_idx]
    X_te_left = X_te.copy()
    X_te_left[:, :, 63:] = 0.0
    X_te_right = X_te.copy()
    X_te_right[:, :, :63] = 0.0

    for key_name, arr in [
        ("test_left_only_accuracy", X_te_left),
        ("test_right_only_accuracy", X_te_right),
    ]:
        preds = np.argmax(
            model.predict(extract_invariant_sequence_features(arr), verbose=0),
            axis=1,
        )
        metrics[key_name] = round(float(accuracy_score(y[test_idx], preds)), 4)

    report = {
        "model_path": str(output_path.relative_to(MODELS_DIR.parent)),
        "input_shape": [None, NUM_FRAMES, NUM_INVARIANT_FEATURES],
        "num_classes": num_classes,
        "train_augmented_samples": int(len(X_aug_tr)),
        "metrics": metrics,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = train_and_save()
    print(json.dumps(result, indent=2))
