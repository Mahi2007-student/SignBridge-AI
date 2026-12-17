"""MediaPipe Hand Landmarker initialization, dual-view detection, and drawing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from src import resolve_model_file

# Standard 21-point MediaPipe hand skeleton connections (matching notebook Cell 88)
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

# Exact crop boundaries from the training notebook (Cells 44, 52, 77, 78)
CROP_X1_RATIO = 0.15
CROP_X2_RATIO = 0.85
CROP_Y1_RATIO = 0.15
CROP_Y2_RATIO = 0.95
CROP_SCALE_FACTOR = 2.0


@dataclass
class DualViewDetectionResult:
    """Container for MediaPipe dual-view hand detection output."""

    selected_result: Any
    use_crop: bool
    original_count: int
    crop_count: int
    frame_width: int
    frame_height: int
    crop_box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    crop_width: int
    crop_height: int


def get_hand_landmarker_path(model_path: Optional[Path | str] = None) -> Path:
    """Return the verified path to ``hand_landmarker.task``."""
    if model_path is not None:
        resolved = Path(model_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Hand landmarker model not found: {resolved}")
        return resolved
    return resolve_model_file("hand_landmarker.task")


def create_hand_landmarker(
    model_path: Optional[Path | str] = None,
    num_hands: int = 2,
    min_hand_detection_confidence: float = 0.3,
    min_hand_presence_confidence: float = 0.3,
) -> mp.tasks.vision.HandLandmarker:
    """Create a MediaPipe HandLandmarker configured identically to the notebook.

    Notebook Cells 38, 52, 77, and 78 use ``RunningMode.IMAGE`` with
    ``num_hands=2``, ``min_hand_detection_confidence=0.3``, and
    ``min_hand_presence_confidence=0.3``.
    """
    resolved_path = get_hand_landmarker_path(model_path)
    base_options = mp.tasks.BaseOptions(
        model_asset_path=str(resolved_path),
        delegate=mp.tasks.BaseOptions.Delegate.CPU,
    )
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=min_hand_detection_confidence,
        min_hand_presence_confidence=min_hand_presence_confidence,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def detect_hands_dual_view(
    frame_bgr: np.ndarray,
    detector: mp.tasks.vision.HandLandmarker,
) -> DualViewDetectionResult:
    """Run MediaPipe detection on original and 2x enlarged cropped views.

    Reproduces the exact notebook strategy (Cells 44, 52, 77, 78):
    1. Run HandLandmarker on the original BGR->RGB frame.
    2. Crop ``[0.15*h:0.95*h, 0.15*w:0.85*w]`` and enlarge 2x via ``INTER_CUBIC``.
    3. Run HandLandmarker on the enlarged crop.
    4. Select the cropped result strictly when ``crop_count > original_count``.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty or None.")

    h, w = frame_bgr.shape[:2]

    # 1. Original frame detection
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    original_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    original_result = detector.detect(original_image)
    original_count = len(original_result.hand_landmarks)

    # 2. Cropped and 2x cubic-enlarged frame detection
    x1 = int(w * CROP_X1_RATIO)
    x2 = int(w * CROP_X2_RATIO)
    y1 = int(h * CROP_Y1_RATIO)
    y2 = int(h * CROP_Y2_RATIO)

    crop = frame_bgr[y1:y2, x1:x2]
    crop_h, crop_w = crop.shape[:2]

    enlarged = cv2.resize(
        crop,
        None,
        fx=CROP_SCALE_FACTOR,
        fy=CROP_SCALE_FACTOR,
        interpolation=cv2.INTER_CUBIC,
    )
    crop_rgb = cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB)
    crop_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
    crop_result = detector.detect(crop_image)
    crop_count = len(crop_result.hand_landmarks)

    use_crop = crop_count > original_count
    selected_result = crop_result if use_crop else original_result

    return DualViewDetectionResult(
        selected_result=selected_result,
        use_crop=use_crop,
        original_count=original_count,
        crop_count=crop_count,
        frame_width=w,
        frame_height=h,
        crop_box=(x1, y1, x2, y2),
        crop_width=crop_w,
        crop_height=crop_h,
    )


def draw_landmarks_from_features(
    frame_bgr: np.ndarray,
    frame_features: np.ndarray,
    draw_crop_guide: bool = False,
) -> np.ndarray:
    """Draw left and right hand skeletons onto a copy of ``frame_bgr``.

    Uses the normalized original-frame coordinates already stored in the
    126-feature vector (Left: ``0:63``, Right: ``63:126``), so landmarks align
    accurately regardless of whether original or cropped detection was chosen.
    """
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]

    if draw_crop_guide:
        x1, x2 = int(w * CROP_X1_RATIO), int(w * CROP_X2_RATIO)
        y1, y2 = int(h * CROP_Y1_RATIO), int(h * CROP_Y2_RATIO)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (180, 180, 180), 1)

    hand_colors = [
        ("Left", (0, 210, 120), (0, 120, 255)),   # Green lines, orange-red joints
        ("Right", (255, 190, 0), (0, 60, 255)),   # Cyan-blue lines, red joints
    ]

    reshaped = np.asarray(frame_features, dtype=np.float32).reshape(2, 21, 3)
    for slot, (_, line_color, point_color) in enumerate(hand_colors):
        hand_xy = reshaped[slot, :, :2]
        if not np.any(hand_xy):
            continue

        points: List[Tuple[int, int]] = [
            (int(np.clip(x, 0.0, 1.0) * w), int(np.clip(y, 0.0, 1.0) * h))
            for x, y in hand_xy
        ]

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(annotated, points[start_idx], points[end_idx], line_color, 2)

        for pt in points:
            cv2.circle(annotated, pt, 4, point_color, -1)

    return annotated
