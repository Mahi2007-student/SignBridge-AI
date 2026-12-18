"""Unit and integration tests for SignBridge AI components."""

from __future__ import annotations

import numpy as np
import pytest

from src import DATASET_DIR, OUTPUTS_DIR, SIGN_VIDEOS_DIR
from src.data_preprocessing import (
    NUM_FEATURES,
    NUM_FRAMES,
    NUM_INVARIANT_FEATURES,
    build_sequence_tensor,
    extract_frame_features_from_detection,
    extract_video_features,
)
from src.hand_landmarks import DualViewDetectionResult, create_hand_landmarker
from src.sign_prediction import SignPredictor, load_label_mapping
from src.speech_to_text import TranscriptionResult, transcribe_audio_bytes
from src.text_to_sign import load_sign_vocabulary, translate_text_to_signs
from src.text_to_speech import synthesize_speech_wav


class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = x
        self.y = y
        self.z = z


class _FakeCategory:
    def __init__(self, category_name: str) -> None:
        self.category_name = category_name


class _FakeSelectedResult:
    def __init__(self, hand_landmarks, handedness) -> None:
        self.hand_landmarks = hand_landmarks
        self.handedness = handedness


def test_label_mapping_exact_order() -> None:
    mapping = load_label_mapping()
    assert len(mapping) == 9
    expected = {
        "1. loud": 0,
        "3. happy": 1,
        "78. long": 2,
        "79. short": 3,
        "83. big large": 4,
        "84. small little": 5,
        "87. hot": 6,
        "94. good": 7,
        "97. dry": 8,
    }
    assert mapping == expected


def test_model_loads_and_matches_notebook_test_accuracy() -> None:
    predictor = SignPredictor(use_generalized=False)
    assert tuple(predictor.model.input_shape) == (None, NUM_FRAMES, NUM_FEATURES)
    assert tuple(predictor.model.output_shape) == (None, 9)

    features_npz = OUTPUTS_DIR / "landmark_features.npz"
    split_npz = OUTPUTS_DIR / "dataset_split_indices.npz"
    if not features_npz.is_file() or not split_npz.is_file():
        pytest.skip("Saved feature/split NPZ files not available.")

    data = np.load(features_npz, allow_pickle=True)
    splits = np.load(split_npz)
    X = data["X"]
    labels = data["labels"]
    test_idx = splits["test_idx"]

    correct = 0
    for idx in test_idx:
        pred = predictor.predict(X[idx], confidence_threshold=0.0)
        if pred.raw_label == str(labels[idx]):
            correct += 1

    assert len(test_idx) == 29
    assert correct == 19  # 65.52% exact match to notebook Cell 118


def test_generalized_model_handles_webcam_shifts_and_single_hand() -> None:
    predictor = SignPredictor()
    assert tuple(predictor.model.input_shape) == (None, NUM_FRAMES, NUM_INVARIANT_FEATURES)
    assert tuple(predictor.model.output_shape) == (None, 9)

    features_npz = OUTPUTS_DIR / "landmark_features.npz"
    split_npz = OUTPUTS_DIR / "dataset_split_indices.npz"
    if not features_npz.is_file() or not split_npz.is_file():
        pytest.skip("Saved feature/split NPZ files not available.")

    data = np.load(features_npz, allow_pickle=True)
    splits = np.load(split_npz)
    X = data["X"]
    labels = data["labels"]
    test_idx = splits["test_idx"]

    # Clean test set
    clean_correct = sum(
        predictor.predict(X[idx], confidence_threshold=0.0).raw_label == str(labels[idx])
        for idx in test_idx
    )
    assert clean_correct >= 26  # >= 90% on held-out test set

    # Simulated close-up / shifted webcam framing (1.8x zoom + offset)
    zoomed = X[test_idx].copy().reshape(len(test_idx), NUM_FRAMES, 2, 21, 3)
    active = np.any(zoomed != 0, axis=(3, 4))
    zoomed[active, :, 0] = np.clip((zoomed[active, :, 0] - 0.5) * 1.8 + 0.58, 0.0, 1.0)
    zoomed[active, :, 1] = np.clip((zoomed[active, :, 1] - 0.55) * 1.8 + 0.42, 0.0, 1.0)
    zoomed[active, :, 2] = zoomed[active, :, 2] * 1.8
    zoomed = zoomed.reshape(len(test_idx), NUM_FRAMES, NUM_FEATURES)
    webcam_correct = sum(
        predictor.predict(zoomed[k], confidence_threshold=0.0).raw_label == str(labels[idx])
        for k, idx in enumerate(test_idx)
    )
    assert webcam_correct >= 25

    # Single-hand (Right-only) fallback check
    right_only = X[test_idx].copy()
    right_only[:, :, :63] = 0.0
    right_correct = sum(
        predictor.predict(right_only[k], confidence_threshold=0.0).raw_label == str(labels[idx])
        for k, idx in enumerate(test_idx)
    )
    assert right_correct >= 25


def test_zero_sequence_rejected() -> None:
    predictor = SignPredictor()
    zeros = np.zeros((NUM_FRAMES, NUM_FEATURES), dtype=np.float32)
    with pytest.raises(ValueError, match="No hand landmarks detected"):
        predictor.predict(zeros)


def test_left_right_separation_and_crop_coordinate_conversion() -> None:
    # Single Right hand detected in cropped view -> slot 1 (indices 63:126), left slot 0 stays zeros
    landmarks = [_FakeLandmark(0.5, 0.5, -0.1) for _ in range(21)]
    fake_selected = _FakeSelectedResult(
        hand_landmarks=[landmarks],
        handedness=[[_FakeCategory("Right")]],
    )
    detection = DualViewDetectionResult(
        selected_result=fake_selected,
        use_crop=True,
        original_count=0,
        crop_count=1,
        frame_width=1000,
        frame_height=1000,
        crop_box=(150, 150, 850, 950),
        crop_width=700,
        crop_height=800,
    )
    features, hand_mask = extract_frame_features_from_detection(detection)
    assert features.shape == (126,)
    assert hand_mask.tolist() == [0, 1]
    assert np.all(features[:63] == 0.0)
    # px = (150 + 0.5 * 700) / 1000 = 0.50; py = (150 + 0.5 * 800) / 1000 = 0.55; pz = -0.1 * 700 / 1000 = -0.07
    assert np.isclose(features[63], 0.50, atol=1e-6)
    assert np.isclose(features[64], 0.55, atol=1e-6)
    assert np.isclose(features[65], -0.07, atol=1e-6)


def test_mediapipe_extraction_matches_saved_features() -> None:
    sample_rel = "Adjectives/94. good/MVI_9350.MOV"
    sample_video = DATASET_DIR / "raw" / "videos" / sample_rel
    features_npz = OUTPUTS_DIR / "landmark_features.npz"
    if not sample_video.is_file() or not features_npz.is_file():
        pytest.skip("Sample raw video or saved features NPZ not available.")

    data = np.load(features_npz, allow_pickle=True)
    matches = [i for i, p in enumerate(data["video_paths"]) if str(p) == sample_rel]
    assert matches, f"{sample_rel} not found in landmark_features.npz"
    expected_features = data["X"][matches[0]]

    with create_hand_landmarker() as detector:
        extracted, hand_mask = extract_video_features(sample_video, detector)

    assert extracted.shape == (30, 126)
    assert hand_mask.shape == (30, 2)
    assert int(hand_mask.any(axis=1).sum()) > 0
    assert np.allclose(extracted, expected_features, atol=1e-4)

    tensor = build_sequence_tensor(extracted)
    assert tensor.shape == (1, 30, 126)
    pred = SignPredictor().predict(tensor)
    assert pred.raw_label == "94. good"


def test_text_to_speech_generates_wav_and_rejects_empty() -> None:
    with pytest.raises(ValueError):
        synthesize_speech_wav("   ")

    wav_bytes = synthesize_speech_wav("good")
    assert wav_bytes[:4] == b"RIFF"
    assert len(wav_bytes) > 100


def test_text_to_sign_matching_and_unsupported_words() -> None:
    _, entries = load_sign_vocabulary()
    assert len(entries) >= 9

    result = translate_text_to_signs("Good, BIG today!")
    assert result.normalized_text == "good big today"
    matched_words = [phrase for phrase, _ in result.matched_signs]
    assert matched_words == ["good", "big"]
    assert result.unsupported_words == ["today"]
    assert result.missing_video_files == []

    # Verify all 9 canonical videos exist in assets/sign_videos/
    for entry in entries:
        assert entry.video_path.is_file(), f"Missing sign video: {entry.video_path}"


def test_speech_to_text_handles_empty_and_wav_input() -> None:
    empty_res = transcribe_audio_bytes(b"")
    assert isinstance(empty_res, TranscriptionResult)
    assert empty_res.success is False
    assert empty_res.error_message

    invalid_res = transcribe_audio_bytes(b"not-a-wav")
    assert invalid_res.success is False
    assert invalid_res.error_message
