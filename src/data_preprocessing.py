"""Exact frame and landmark preprocessing reproducing the training notebook."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

from src.hand_landmarks import DualViewDetectionResult, detect_hands_dual_view

NUM_FRAMES = 30
NUM_LANDMARKS_PER_HAND = 21
NUM_COORDS = 3
FEATURES_PER_HAND = NUM_LANDMARKS_PER_HAND * NUM_COORDS  # 63
NUM_FEATURES = FEATURES_PER_HAND * 2  # 126
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
NUM_INVARIANT_FEATURES = 153


def extract_frame_features_from_detection(
    detection: DualViewDetectionResult,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a ``DualViewDetectionResult`` into a 126-D feature vector.

    Reproduces notebook Cells 52, 77, and 78:
    - Left hand -> indices ``0:63`` (``slot = 0``)
    - Right hand -> indices ``63:126`` (``slot = 1``)
    - Missing hands remain zeros.
    - When ``detection.use_crop`` is True, coordinates are projected back to
      normalized original-frame space:
        ``px = (x1 + landmark.x * crop_w) / w``
        ``py = (y1 + landmark.y * crop_h) / h``
        ``pz = landmark.z * crop_w / w``
    """
    features = np.zeros(NUM_FEATURES, dtype=np.float32)
    hand_mask = np.zeros(2, dtype=np.uint8)

    selected = detection.selected_result
    x1, y1, _, _ = detection.crop_box
    w = detection.frame_width
    h = detection.frame_height
    crop_w = detection.crop_width
    crop_h = detection.crop_height

    for hand_number, landmarks in enumerate(selected.hand_landmarks):
        if hand_number >= len(selected.handedness):
            continue

        hand_name = selected.handedness[hand_number][0].category_name
        if hand_name == "Left":
            slot = 0
        elif hand_name == "Right":
            slot = 1
        else:
            continue

        if hand_mask[slot]:
            continue

        coordinates: List[float] = []
        for landmark in landmarks:
            if detection.use_crop:
                px = (x1 + landmark.x * crop_w) / w
                py = (y1 + landmark.y * crop_h) / h
                pz = landmark.z * crop_w / w
            else:
                px = landmark.x
                py = landmark.y
                pz = landmark.z
            coordinates.extend([px, py, pz])

        start = slot * FEATURES_PER_HAND
        end = start + FEATURES_PER_HAND
        features[start:end] = np.asarray(coordinates, dtype=np.float32)
        hand_mask[slot] = 1

    return features, hand_mask


def extract_frame_features(
    frame_bgr: np.ndarray,
    detector: mp.tasks.vision.HandLandmarker,
) -> Tuple[np.ndarray, np.ndarray, DualViewDetectionResult]:
    """Run dual-view detection on a single BGR frame and extract 126 features."""
    detection = detect_hands_dual_view(frame_bgr, detector)
    features, hand_mask = extract_frame_features_from_detection(detection)
    return features, hand_mask, detection


def extract_video_features(
    video_path: Path | str,
    detector: mp.tasks.vision.HandLandmarker,
    num_frames: int = NUM_FRAMES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a ``(30, 126)`` landmark feature sequence from a video file.

    Uses ``np.linspace(0, total_frames - 1, 30, dtype=int)`` matching Cell 52
    and Cell 78 of the training notebook.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError(f"Video contains no readable frames: {video_path}")

        features = np.zeros((num_frames, NUM_FEATURES), dtype=np.float32)
        hand_mask = np.zeros((num_frames, 2), dtype=np.uint8)

        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        for frame_number, frame_index in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()
            if not success or frame is None:
                continue

            frame_features, frame_hand_mask, _ = extract_frame_features(frame, detector)
            features[frame_number] = frame_features
            hand_mask[frame_number] = frame_hand_mask
    finally:
        cap.release()

    return features, hand_mask


def build_sequence_tensor(
    frame_features_sequence: Sequence[np.ndarray] | np.ndarray,
    num_frames: int = NUM_FRAMES,
) -> np.ndarray:
    """Build a ``(1, 30, 126)`` float32 input tensor from 30 feature vectors.

    If more than 30 frames are supplied, samples 30 evenly spaced frames via
    ``np.linspace``; if exactly 30 are supplied, preserves them in order.
    """
    seq = np.asarray(frame_features_sequence, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Expected sequence of shape (N, {NUM_FEATURES}), got {seq.shape}."
        )
    if len(seq) < num_frames:
        raise ValueError(
            f"At least {num_frames} frames are required, got {len(seq)}."
        )
    if len(seq) > num_frames:
        indices = np.linspace(0, len(seq) - 1, num_frames, dtype=int)
        seq = seq[indices]

    return np.expand_dims(seq, axis=0)


def extract_invariant_sequence_features(
    sequences: np.ndarray,
) -> np.ndarray:
    """Convert raw ``(30, 126)`` or ``(N, 30, 126)`` landmarks to ``(N, 30, 153)``.

    Normalizes hand coordinates by sequence median palm scale and wrist anchor
    so predictions generalize across webcam distances, frame positions, aspect
    ratios, and missing single-hand frames without retraining per camera setup:
    - ``0:126``: wrist-centered, palm-scale-normalized Left & Right hand XYZ
    - ``126:136``: palm-normalized fingertip extension ratios (5 per hand)
    - ``136:142``: sequence-centered wrist offsets normalized by ``4 * scale``
    - ``142:145``: inter-hand wrist displacement vector when both hands are visible
    - ``145:151``: frame-to-frame wrist velocity normalized by palm scale
    - ``151:153``: binary Left & Right hand presence indicators
    """
    arr = np.asarray(sequences, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape != (NUM_FRAMES, NUM_FEATURES):
            raise ValueError(
                f"Expected shape ({NUM_FRAMES}, {NUM_FEATURES}), got {arr.shape}."
            )
        arr = np.expand_dims(arr, axis=0)
    elif arr.ndim != 3 or arr.shape[1:] != (NUM_FRAMES, NUM_FEATURES):
        raise ValueError(
            f"Expected shape (N, {NUM_FRAMES}, {NUM_FEATURES}), got {arr.shape}."
        )

    batch_size = arr.shape[0]
    pts = arr.reshape(batch_size, NUM_FRAMES, 2, NUM_LANDMARKS_PER_HAND, NUM_COORDS)
    out = np.zeros((batch_size, NUM_FRAMES, NUM_INVARIANT_FEATURES), dtype=np.float32)

    for i in range(batch_size):
        spans: List[float] = []
        centers: List[np.ndarray] = []
        for t in range(NUM_FRAMES):
            for h in range(2):
                if np.any(pts[i, t, h] != 0):
                    palm = float(np.linalg.norm(pts[i, t, h, 9, :2] - pts[i, t, h, 0, :2]))
                    if palm > 1e-4:
                        spans.append(palm)
                    centers.append(pts[i, t, h, 0, :2])

        scale = max(float(np.median(spans)) if spans else 0.065, 1e-3)
        seq_cx = float(np.median([c[0] for c in centers])) if centers else 0.5
        seq_cy = float(np.median([c[1] for c in centers])) if centers else 0.5

        norm_hands = np.zeros((NUM_FRAMES, 2, NUM_LANDMARKS_PER_HAND, NUM_COORDS), dtype=np.float32)
        ratios = np.zeros((NUM_FRAMES, 2, len(FINGERTIP_INDICES)), dtype=np.float32)
        rel_wrists = np.zeros((NUM_FRAMES, 2, 3), dtype=np.float32)
        hand_present = np.zeros((NUM_FRAMES, 2), dtype=np.float32)

        for t in range(NUM_FRAMES):
            for h in range(2):
                hand = pts[i, t, h]
                if not np.any(hand):
                    continue
                hand_present[t, h] = 1.0
                wrist = hand[0]
                norm_hands[t, h] = (hand - wrist) / scale
                rel_wrists[t, h, 0] = (wrist[0] - seq_cx) / (scale * 4.0)
                rel_wrists[t, h, 1] = (wrist[1] - seq_cy) / (scale * 4.0)
                rel_wrists[t, h, 2] = wrist[2] / scale

                pl = max(float(np.linalg.norm(hand[9, :2] - hand[0, :2])), 1e-4)
                ratios[t, h] = [
                    float(np.linalg.norm(hand[tip_idx, :2] - hand[0, :2])) / pl
                    for tip_idx in FINGERTIP_INDICES
                ]

        inter_hand = np.zeros((NUM_FRAMES, 3), dtype=np.float32)
        both_mask = (hand_present[:, 0] > 0) & (hand_present[:, 1] > 0)
        if np.any(both_mask):
            inter_hand[both_mask] = (
                pts[i, both_mask, 0, 0] - pts[i, both_mask, 1, 0]
            ) / (scale * 4.0)

        vel = np.zeros((NUM_FRAMES, 2, 3), dtype=np.float32)
        for t in range(1, NUM_FRAMES):
            for h in range(2):
                if hand_present[t, h] > 0 and hand_present[t - 1, h] > 0:
                    vel[t, h] = (pts[i, t, h, 0] - pts[i, t - 1, h, 0]) / scale

        out[i] = np.concatenate(
            [
                norm_hands.reshape(NUM_FRAMES, NUM_FEATURES),
                ratios.reshape(NUM_FRAMES, 10),
                rel_wrists.reshape(NUM_FRAMES, 6),
                inter_hand,
                vel.reshape(NUM_FRAMES, 6),
                hand_present,
            ],
            axis=1,
        )

    return out
