"""SignBridge CNN model loading and 9-class ISL sign inference."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from src import resolve_model_file
from src.data_preprocessing import (
    NUM_FEATURES,
    NUM_FRAMES,
    NUM_INVARIANT_FEATURES,
    extract_invariant_sequence_features,
)

MODEL_FILENAME = "signbridge_cnn.keras"
GENERALIZED_MODEL_FILENAME = "signbridge_cnn_generalized.keras"
LABEL_MAPPING_FILENAME = "label_mapping.json"


@dataclass
class SignPrediction:
    """Structured prediction output from ``signbridge_cnn.keras``."""

    class_index: int
    raw_label: str
    display_label: str
    confidence: float  # 0.0 - 1.0
    confidence_percent: float  # 0.0 - 100.0
    is_confident: bool
    all_probabilities: Dict[str, float]


def clean_sign_label(raw_label: str) -> str:
    """Convert raw INCLUDE label (e.g. '83. big large') to readable text."""
    stripped = re.sub(r"^\d+\.\s*", "", raw_label.strip()).lower()
    if stripped == "big large":
        return "big / large"
    if stripped == "small little":
        return "small / little"
    return stripped


def load_label_mapping(mapping_path: Optional[Path | str] = None) -> Dict[str, int]:
    """Load ``label_mapping.json`` dynamically without altering class order."""
    path = (
        Path(mapping_path)
        if mapping_path is not None
        else resolve_model_file(LABEL_MAPPING_FILENAME)
    )
    if not path.is_file():
        raise FileNotFoundError(f"Label mapping file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Invalid label mapping format in {path}")
    return {str(k): int(v) for k, v in mapping.items()}


def invert_label_mapping(label_mapping: Dict[str, int]) -> Dict[int, str]:
    """Return ``{class_index: raw_label}`` ordered by class index."""
    return {idx: label for label, idx in sorted(label_mapping.items(), key=lambda item: item[1])}


def resolve_default_model_path(use_generalized: bool = True) -> Path:
    """Resolve the active model path, preferring the generalized webcam-invariant CNN."""
    if use_generalized:
        try:
            return resolve_model_file(GENERALIZED_MODEL_FILENAME)
        except FileNotFoundError:
            pass
    return resolve_model_file(MODEL_FILENAME)


def load_sign_model(
    model_path: Optional[Path | str] = None,
    use_generalized: bool = True,
) -> tf.keras.Model:
    """Load the SignBridge CNN model (153-D generalized or 126-D baseline)."""
    path = (
        Path(model_path)
        if model_path is not None
        else resolve_default_model_path(use_generalized=use_generalized)
    )
    if not path.is_file():
        raise FileNotFoundError(f"Trained CNN model file not found: {path}")

    model = tf.keras.models.load_model(path, compile=False)
    allowed_inputs = {
        (None, NUM_FRAMES, NUM_FEATURES),
        (None, NUM_FRAMES, NUM_INVARIANT_FEATURES),
    }
    if tuple(model.input_shape) not in allowed_inputs:
        raise ValueError(
            f"Model input shape mismatch: expected one of {sorted(allowed_inputs)}, "
            f"got {model.input_shape}"
        )
    return model


class SignPredictor:
    """Reusable inference wrapper supporting baseline (126-D) and generalized (153-D) CNNs."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        mapping_path: Optional[Path | str] = None,
        use_generalized: bool = True,
    ) -> None:
        self.model = load_sign_model(model_path, use_generalized=use_generalized)
        self.expected_features = int(self.model.input_shape[-1])
        self.label_mapping = load_label_mapping(mapping_path)
        self.index_to_label = invert_label_mapping(self.label_mapping)

        num_classes = len(self.index_to_label)
        output_dim = int(self.model.output_shape[-1])
        if output_dim != num_classes:
            raise ValueError(
                f"Model output classes ({output_dim}) do not match "
                f"label_mapping.json ({num_classes})."
            )

    @property
    def supported_raw_labels(self) -> List[str]:
        return [self.index_to_label[i] for i in range(len(self.index_to_label))]

    @property
    def supported_display_labels(self) -> List[str]:
        return [clean_sign_label(lbl) for lbl in self.supported_raw_labels]

    def predict(
        self,
        features: np.ndarray,
        confidence_threshold: float = 0.5,
    ) -> SignPrediction:
        """Predict an ISL sign from ``(30, 126)`` or ``(1, 30, 126)`` features."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.shape == (NUM_FRAMES, NUM_FEATURES):
            arr = np.expand_dims(arr, axis=0)
        elif arr.shape != (1, NUM_FRAMES, NUM_FEATURES):
            raise ValueError(
                f"Expected shape ({NUM_FRAMES}, {NUM_FEATURES}) or "
                f"(1, {NUM_FRAMES}, {NUM_FEATURES}), got {arr.shape}."
            )

        if not np.isfinite(arr).all():
            raise ValueError("Feature tensor contains NaN or Inf values.")

        if not np.any(arr):
            raise ValueError("No hand landmarks detected in the 30-frame sequence.")

        model_input = (
            extract_invariant_sequence_features(arr)
            if self.expected_features == NUM_INVARIANT_FEATURES
            else arr
        )
        probabilities = self.model.predict(model_input, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index])
        raw_label = self.index_to_label[predicted_index]

        all_probs = {
            self.index_to_label[i]: float(probabilities[i])
            for i in range(len(self.index_to_label))
        }

        return SignPrediction(
            class_index=predicted_index,
            raw_label=raw_label,
            display_label=clean_sign_label(raw_label),
            confidence=confidence,
            confidence_percent=round(confidence * 100.0, 2),
            is_confident=confidence >= confidence_threshold,
            all_probabilities=all_probs,
        )
