"""Text-to-Speech (TTS) module using offline Windows SAPI5 via pyttsx3."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pyttsx3


def _clear_pyttsx3_cache() -> None:
    """Reset pyttsx3's global engine cache so Streamlit worker threads stay safe."""
    active = getattr(pyttsx3, "_activeEngines", None)
    if isinstance(active, dict):
        active.clear()


def _init_engine(rate: int = 165, volume: float = 1.0) -> pyttsx3.Engine:
    """Initialize a fresh pyttsx3 engine configured with rate and volume."""
    _clear_pyttsx3_cache()
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.setProperty("volume", volume)
    return engine


def synthesize_speech_wav(
    text: str,
    rate: int = 165,
    volume: float = 1.0,
) -> bytes:
    """Synthesize English text to WAV bytes for Streamlit audio playback.

    Works offline using Windows SAPI5 through ``pyttsx3`` and handles
    multi-threaded COM initialization cleanly.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Cannot synthesize speech from empty text.")

    com_initialized = False
    try:
        import pythoncom  # type: ignore

        pythoncom.CoInitialize()
        com_initialized = True
    except Exception:
        com_initialized = False

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="signbridge_tts_")
    os.close(tmp_fd)
    temp_file = Path(tmp_path)

    engine = None
    try:
        engine = _init_engine(rate=rate, volume=volume)
        engine.save_to_file(cleaned, str(temp_file))
        engine.runAndWait()

        if temp_file.is_file() and temp_file.stat().st_size > 0:
            return temp_file.read_bytes()
    except Exception:
        pass
    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        _clear_pyttsx3_cache()
        if com_initialized:
            try:
                import pythoncom  # type: ignore

                pythoncom.CoUninitialize()
            except Exception:
                pass

    # Linux/cloud fallback using espeak-ng / espeak CLI if pyttsx3 failed
    try:
        espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak_bin:
            proc = subprocess.run(
                [espeak_bin, "-s", str(rate), "-w", str(temp_file), cleaned],
                capture_output=True,
                timeout=20,
            )
            if proc.returncode == 0 and temp_file.is_file() and temp_file.stat().st_size > 0:
                return temp_file.read_bytes()
    finally:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except OSError:
                pass

    raise RuntimeError("TTS engine could not synthesize speech in this environment.")


def speak_text_directly(
    text: str,
    rate: int = 165,
    volume: float = 1.0,
) -> None:
    """Speak English text directly through the local system audio output."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Cannot speak empty text.")

    com_initialized = False
    try:
        import pythoncom  # type: ignore

        pythoncom.CoInitialize()
        com_initialized = True
    except Exception:
        com_initialized = False

    engine = None
    try:
        engine = _init_engine(rate=rate, volume=volume)
        engine.say(cleaned)
        engine.runAndWait()
    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        _clear_pyttsx3_cache()
        if com_initialized:
            try:
                import pythoncom  # type: ignore

                pythoncom.CoUninitialize()
            except Exception:
                pass
