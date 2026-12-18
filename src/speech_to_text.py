"""Microphone capture and Speech-to-Text transcription for Voice to ISL."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np
import speech_recognition as sr

try:
    import sounddevice as _sd
except Exception:
    _sd = None


@dataclass
class TranscriptionResult:
    """Structured result from speech recognition."""

    success: bool
    text: str
    error_message: Optional[str] = None


def _numpy_pcm16_to_wav_bytes(audio_int16: np.ndarray, sample_rate: int) -> bytes:
    """Encode a mono int16 NumPy array into in-memory WAV bytes."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())
    return buffer.getvalue()


def list_input_microphones() -> list[str]:
    """Return available audio input device names on the local machine."""
    if _sd is None:
        return []
    try:
        devices = _sd.query_devices()
        return [
            d["name"]
            for d in devices
            if isinstance(d, dict) and d.get("max_input_channels", 0) > 0
        ]
    except Exception:
        return []


def transcribe_audio_bytes(
    audio_bytes: bytes,
    language: str = "en-IN",
) -> TranscriptionResult:
    """Transcribe WAV/PCM audio bytes (e.g. from ``st.audio_input``) to English text."""
    if not audio_bytes:
        return TranscriptionResult(
            success=False,
            text="",
            error_message="No audio data received. Please record again or type your message.",
        )

    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
    except Exception as exc:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=f"Could not read recorded audio: {exc}",
        )

    try:
        transcript = recognizer.recognize_google(audio_data, language=language)
        transcript = transcript.strip()
        if not transcript:
            return TranscriptionResult(
                success=False,
                text="",
                error_message="Speech was empty. Please speak clearly or enter text manually.",
            )
        return TranscriptionResult(success=True, text=transcript)
    except sr.UnknownValueError:
        return TranscriptionResult(
            success=False,
            text="",
            error_message="Could not understand the audio clearly. Try again or edit text manually.",
        )
    except sr.RequestError as exc:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=(
                f"Speech recognition service unavailable ({exc}). "
                "Please check your internet connection or use manual text input."
            ),
        )


def record_and_transcribe_microphone(
    duration_seconds: float = 4.0,
    sample_rate: int = 16000,
    language: str = "en-IN",
) -> TranscriptionResult:
    """Capture audio directly from the laptop microphone via ``sounddevice`` and transcribe."""
    if duration_seconds <= 0:
        return TranscriptionResult(
            success=False,
            text="",
            error_message="Recording duration must be positive.",
        )

    if _sd is None:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=(
                "System microphone capture is unavailable in this environment. "
                "Use the Browser Microphone instead."
            ),
        )

    selected_device = None
    try:
        default_in = _sd.default.device[0] if _sd.default.device is not None else -1
        if default_in is not None and int(default_in) >= 0:
            selected_device = int(default_in)
        else:
            devices = _sd.query_devices()
            for idx, dev in enumerate(devices):
                if isinstance(dev, dict) and dev.get("max_input_channels", 0) > 0:
                    selected_device = idx
                    break
    except Exception:
        selected_device = None

    if selected_device is None:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=(
                "No system microphone detected. Please use Browser Microphone above "
                "or enable microphone access in your device settings."
            ),
        )

    try:
        num_samples = int(duration_seconds * sample_rate)
        recording = _sd.rec(
            num_samples,
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            device=selected_device,
        )
        _sd.wait()
    except Exception as exc:
        return TranscriptionResult(
            success=False,
            text="",
            error_message=(
                f"Microphone capture failed ({exc}). "
                "Use Browser Microphone or check microphone permissions."
            ),
        )

    if recording.size == 0 or int(np.max(np.abs(recording))) < 50:
        return TranscriptionResult(
            success=False,
            text="",
            error_message="No speech detected from microphone. Please speak louder or use text input.",
        )

    wav_bytes = _numpy_pcm16_to_wav_bytes(recording.reshape(-1), sample_rate)
    return transcribe_audio_bytes(wav_bytes, language=language)
