"""SignBridge AI - Two-Way Indian Sign Language Communication Platform."""

from __future__ import annotations

import base64
import hashlib
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src import DATASET_DIR, OUTPUTS_DIR, SIGN_VIDEOS_DIR
from src.data_preprocessing import (
    NUM_FRAMES,
    build_sequence_tensor,
    extract_frame_features,
    extract_video_features,
)
from src.hand_landmarks import create_hand_landmarker, draw_landmarks_from_features
from src.sign_prediction import SignPrediction, SignPredictor
from src.speech_to_text import (
    list_input_microphones,
    record_and_transcribe_microphone,
    transcribe_audio_bytes,
)
from src.text_to_sign import (
    add_sign_mapping,
    load_sign_vocabulary,
    translate_text_to_signs,
)
from src.text_to_speech import synthesize_speech_wav

st.set_page_config(
    page_title="SignBridge AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1220px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0F172A;
    border-right: 1px solid #1E293B;
}
section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}
section[data-testid="stSidebar"] .stButton > button {
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.92rem;
    border: 1px solid transparent;
    padding: 0.55rem 0.9rem;
    text-align: left;
    justify-content: flex-start;
    transition: background-color 0.15s ease, color 0.15s ease;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent;
    color: #CBD5E1;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.08);
    color: #FFFFFF;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #0F766E;
    color: #FFFFFF;
    font-weight: 600;
}

.sb-brand {
    padding: 0.25rem 0.2rem 1rem 0.2rem;
    border-bottom: 1px solid #1E293B;
    margin-bottom: 1rem;
}
.sb-brand-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
}

/* Page Header */
.page-header {
    padding-bottom: 0.75rem;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 1.4rem;
}
.page-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 0;
}

/* Home Hero */
.home-banner {
    background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
    border-radius: 14px;
    padding: 1.85rem 2.2rem;
    margin-bottom: 1.5rem;
    color: #FFFFFF;
}
.home-banner h1 {
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
    color: #FFFFFF;
    letter-spacing: -0.02em;
}

/* Clean Cards */
.clean-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.25rem 1.35rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.clean-card-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #0F766E;
    margin-bottom: 0.3rem;
}
.clean-card h3 {
    margin: 0;
    font-size: 1.12rem;
    font-weight: 600;
    color: #0F172A;
}

/* Vocabulary Chips */
.vocab-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.5rem;
}
.vocab-chip {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    color: #0F172A;
    font-size: 0.88rem;
    font-weight: 500;
    padding: 0.42rem 0.9rem;
    border-radius: 8px;
    text-transform: capitalize;
}

/* Camera Standby & Prediction Display */
.camera-standby {
    background: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 12px;
    padding: 4.5rem 1.5rem;
    text-align: center;
    color: #475569;
}
.camera-standby h4 {
    margin: 0 0 0.3rem 0;
    color: #0F172A;
    font-weight: 600;
}
.status-line {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 3px solid #0F766E;
    border-radius: 8px;
    padding: 0.65rem 0.9rem;
    font-size: 0.86rem;
    color: #334155;
    margin-bottom: 0.9rem;
}
.result-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 4px solid #0F766E;
    border-radius: 12px;
    padding: 1.35rem 1.4rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.result-panel-warn {
    border-top-color: #D97706;
}
.result-caption {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
}
.result-word {
    font-size: 2.1rem;
    font-weight: 700;
    color: #0F172A;
    text-transform: uppercase;
    margin: 0.25rem 0 0.35rem 0;
    letter-spacing: 0.01em;
}
.result-meta {
    font-size: 0.88rem;
    color: #475569;
}

/* Sign Video Card */
.video-label-bar {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-bottom: none;
    border-radius: 10px 10px 0 0;
    padding: 0.55rem 0.85rem;
    font-size: 0.92rem;
    font-weight: 600;
    color: #0F172A;
    text-transform: capitalize;
}

.section-heading {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.5rem;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 500;
}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

PAGES = [
    "Home",
    "Sign to Speech",
    "Text to Sign",
    "Voice to Sign",
    "About",
]


@st.cache_resource(show_spinner="Loading...")
def get_predictor() -> SignPredictor:
    """Load the 126-feature SignBridge CNN and label mapping once."""
    return SignPredictor()


@st.cache_resource(show_spinner="Preparing hand tracking...")
def get_hand_landmarker():
    """Initialize MediaPipe HandLandmarker once per session."""
    return create_hand_landmarker()


BROWSER_CAM_HTML = """
<div class="bcam-root">
  <div class="bcam-stage">
    <video id="bcam-video" autoplay playsinline muted></video>
    <div id="bcam-guide" class="bcam-guide"></div>
    <div id="bcam-badge" class="bcam-badge">Camera Off</div>
  </div>
  <div class="bcam-controls">
    <button id="bcam-toggle" class="bcam-btn bcam-btn-sec" type="button">Enable Camera</button>
    <button id="bcam-capture" class="bcam-btn bcam-btn-pri" type="button" disabled>Capture Sign (2s)</button>
  </div>
  <div id="bcam-status" class="bcam-status">Click Enable Camera to allow browser webcam access.</div>
</div>
"""

BROWSER_CAM_CSS = """
.bcam-root {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 12px;
}
.bcam-stage {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  background: #0f172a;
  border-radius: 10px;
  overflow: hidden;
}
#bcam-video {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transform: scaleX(-1);
  display: block;
}
.bcam-guide {
  position: absolute;
  left: 15%;
  top: 15%;
  width: 70%;
  height: 80%;
  border: 1.5px dashed rgba(255, 255, 255, 0.45);
  border-radius: 6px;
  pointer-events: none;
  box-sizing: border-box;
}
.bcam-badge {
  position: absolute;
  top: 10px;
  left: 10px;
  background: rgba(15, 23, 42, 0.8);
  color: #f8fafc;
  font-size: 12px;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
}
.bcam-controls {
  display: flex;
  gap: 8px;
  margin-top: 10px;
}
.bcam-btn {
  flex: 1;
  border: none;
  border-radius: 8px;
  padding: 9px 14px;
  font-size: 13.5px;
  font-weight: 600;
  cursor: pointer;
}
.bcam-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.bcam-btn-sec {
  background: #f1f5f9;
  color: #0f172a;
  border: 1px solid #cbd5e1;
}
.bcam-btn-pri {
  background: #0f766e;
  color: #ffffff;
}
.bcam-status {
  margin-top: 8px;
  font-size: 12.5px;
  color: #475569;
}
"""

BROWSER_CAM_JS = """
export default function(component) {
  const { setTriggerValue, parentElement, data } = component;
  const video = parentElement.querySelector('#bcam-video');
  const toggleBtn = parentElement.querySelector('#bcam-toggle');
  const captureBtn = parentElement.querySelector('#bcam-capture');
  const badge = parentElement.querySelector('#bcam-badge');
  const statusEl = parentElement.querySelector('#bcam-status');
  const guideEl = parentElement.querySelector('#bcam-guide');

  if (guideEl) {
    guideEl.style.display = (data && data.show_guide === false) ? 'none' : 'block';
  }

  let stream = video.srcObject || null;
  let capturing = false;
  const canvas = document.createElement('canvas');
  canvas.width = 720;
  canvas.height = 405;
  const ctx = canvas.getContext('2d');

  if (stream) {
    toggleBtn.textContent = 'Disable Camera';
    captureBtn.disabled = false;
    badge.textContent = 'Camera Ready';
    statusEl.textContent = 'Camera active. Sit back so both hands fit inside the guide box, then click Capture.';
  }

  async function startCamera() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false
      });
      video.srcObject = stream;
      await video.play();
      toggleBtn.textContent = 'Disable Camera';
      captureBtn.disabled = false;
      badge.textContent = 'Camera Ready';
      statusEl.textContent = 'Sit back so upper torso and both hands fit inside the guide box, then click Capture.';
    } catch (err) {
      badge.textContent = 'Permission Denied';
      statusEl.textContent = 'Camera access failed: ' + (err && err.message ? err.message : err);
    }
  }

  function stopCamera() {
    const active = stream || video.srcObject;
    if (active) {
      active.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
    toggleBtn.textContent = 'Enable Camera';
    captureBtn.disabled = true;
    badge.textContent = 'Camera Off';
    statusEl.textContent = 'Camera stopped.';
  }

  toggleBtn.onclick = () => {
    if (stream || video.srcObject) {
      stopCamera();
    } else {
      startCamera();
    }
  };

  captureBtn.onclick = async () => {
    const active = stream || video.srcObject;
    if (!active || capturing) return;
    stream = active;
    capturing = true;
    captureBtn.disabled = true;
    const mirror = Boolean(data && data.mirror);

    // Match native webcam aspect ratio up to 720px wide (fast upload, clear hands)
    const vw = video.videoWidth || 720;
    const vh = video.videoHeight || 405;
    const scale = Math.min(1, 720 / vw);
    canvas.width = Math.round(vw * scale);
    canvas.height = Math.round(vh * scale);

    for (let s = 2; s >= 1; s--) {
      badge.textContent = `Get Ready (${s})`;
      statusEl.textContent = `Move both hands into view... starting in ${s}s`;
      await new Promise((r) => setTimeout(r, 700));
    }

    const totalFrames = 30;
    const frames = [];

    for (let i = 0; i < totalFrames; i++) {
      ctx.save();
      if (mirror) {
        ctx.translate(canvas.width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      ctx.restore();
      frames.push(canvas.toDataURL('image/jpeg', 0.80));
      badge.textContent = `Capturing ${i + 1}/${totalFrames}`;
      statusEl.textContent = `Recording sign (${i + 1}/${totalFrames})...`;
      await new Promise((r) => setTimeout(r, 65));
    }

    badge.textContent = 'Analyzing...';
    statusEl.textContent = 'Analyzing sign...';
    setTriggerValue('frames', frames);
    capturing = false;
    captureBtn.disabled = false;
    badge.textContent = 'Camera Ready';
  };

  return () => {
    // Only stop webcam when the host element actually unmounts from the page
    const hostNode = parentElement && (parentElement.host || parentElement);
    if (!hostNode || !hostNode.isConnected) {
      stopCamera();
    }
  };
}
"""

_browser_cam_component = st.components.v2.component(
    "signbridge_browser_camera",
    html=BROWSER_CAM_HTML,
    css=BROWSER_CAM_CSS,
    js=BROWSER_CAM_JS,
)


def _is_mock_runtime() -> bool:
    """Return True when running inside a mocked Streamlit Runtime such as AppTest."""
    try:
        from unittest.mock import Base as MockBase
        from streamlit.runtime import Runtime

        return Runtime.exists() and isinstance(Runtime.instance(), MockBase)
    except Exception:
        return False


def _init_session_state() -> None:
    defaults = {
        "nav_page": "Home",
        "webcam_running": False,
        "frame_buffer": deque(maxlen=NUM_FRAMES),
        "hand_mask_buffer": deque(maxlen=NUM_FRAMES),
        "last_prediction": None,
        "last_recognized_raw": None,
        "last_prediction_time": 0.0,
        "tts_audio_bytes": None,
        "audio_play_seq": 0,
        "browser_preview_rgb": None,
        "last_browser_payload_sig": None,
        "recognition_status": "Ready.",
        "voice_transcript": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_live_audio_player(placeholder, wav_bytes: bytes) -> None:
    """Render an autoplay WAV player inside a live loop without duplicate IDs."""
    st.session_state.audio_play_seq += 1
    seq = st.session_state.audio_play_seq
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    html_body = (
        f"<div data-play-seq='{seq}' style='margin:0;padding:0;'>"
        f"<audio controls autoplay style='width:100%;height:42px;'>"
        f"<source src='data:audio/wav;base64,{b64}' type='audio/wav'>"
        f"</audio></div>"
    )
    with placeholder:
        components.html(html_body, height=54)


def _stitch_videos_to_mp4(video_paths: List[Path]) -> Optional[bytes]:
    """Concatenate multiple verified MP4 clips into a single sequential MP4."""
    if not video_paths:
        return None
    if len(video_paths) == 1:
        return video_paths[0].read_bytes()

    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

    with tempfile.TemporaryDirectory(prefix="signbridge_seq_") as tmpdir:
        tmp_dir = Path(tmpdir)
        list_file = tmp_dir / "concat.txt"
        out_file = tmp_dir / "sequence.mp4"

        lines = [
            f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for p in video_paths
        ]
        list_file.write_text("\n".join(lines), encoding="utf-8")

        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-an",
            "-movflags", "+faststart",
            str(out_file),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and out_file.is_file() and out_file.stat().st_size > 0:
            return out_file.read_bytes()
    return None


def _render_page_header(title: str) -> None:
    st.markdown(
        f"""
        <div class='page-header'>
            <h2 class='page-title'>{title}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_vocab_chips(words: List[str]) -> None:
    chips = "".join(f"<span class='vocab-chip'>{w}</span>" for w in words)
    st.markdown(f"<div class='vocab-wrap'>{chips}</div>", unsafe_allow_html=True)


def _render_prediction_panel(
    prediction: Optional[SignPrediction],
    status_text: str,
    auto_play_audio: bool = False,
    show_controls: bool = True,
    render_audio: bool = True,
) -> None:
    st.markdown(
        f"<div class='status-line'><strong>Status:</strong> {status_text}</div>",
        unsafe_allow_html=True,
    )

    if prediction is None:
        lower_status = status_text.lower()
        if "both hands" in lower_status:
            empty_title = "Both Hands Needed"
        elif "no hands" in lower_status:
            empty_title = "No Hands Visible"
        else:
            empty_title = "Ready to Recognize"
        st.markdown(
            f"""
            <div class='clean-card'>
                <div class='clean-card-label'>Output</div>
                <h3>{empty_title}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    panel_cls = "result-panel" if prediction.is_confident else "result-panel result-panel-warn"
    caption = "Recognized Sign" if prediction.is_confident else "Low Confidence"
    st.markdown(
        f"""
        <div class='{panel_cls}'>
            <div class='result-caption'>{caption}</div>
            <div class='result-word'>{prediction.display_label}</div>
            <div class='result-meta'>
                Confidence: <strong>{prediction.confidence_percent:.1f}%</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(max(prediction.confidence, 0.0), 1.0))

    if show_controls:
        col_speak, col_clear = st.columns(2)
        with col_speak:
            if st.button("Speak Word", key="manual_speak_btn", width="stretch"):
                try:
                    st.session_state.tts_audio_bytes = synthesize_speech_wav(
                        prediction.display_label
                    )
                    auto_play_audio = True
                except Exception as exc:
                    st.error(f"Text-to-speech failed: {exc}")

        with col_clear:
            if st.button("Clear", key="clear_pred_panel_btn", width="stretch"):
                st.session_state.last_prediction = None
                st.session_state.last_recognized_raw = None
                st.session_state.tts_audio_bytes = None
                st.session_state.frame_buffer.clear()
                st.session_state.hand_mask_buffer.clear()
                st.session_state.recognition_status = "Ready."
                st.rerun()

    if render_audio and st.session_state.tts_audio_bytes:
        st.audio(
            st.session_state.tts_audio_bytes,
            format="audio/wav",
            autoplay=auto_play_audio,
        )

    if show_controls:
        with st.expander("All Sign Scores"):
            prob_df = pd.DataFrame(
                [
                    {"Sign": k.split(". ", 1)[-1], "Confidence (%)": round(v * 100, 2)}
                    for k, v in sorted(
                        prediction.all_probabilities.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                ]
            )
            st.dataframe(prob_df, width="stretch", hide_index=True)


def _render_sign_sequence_output(text: str) -> None:
    """Shared clean renderer for Text-to-Sign and Voice-to-Sign output."""
    if not text or not text.strip():
        return

    try:
        result = translate_text_to_signs(text)
    except Exception as exc:
        st.error(f"Could not load ISL vocabulary: {exc}")
        return

    if result.unsupported_words:
        unsupported_str = ", ".join(result.unsupported_words)
        st.warning(
            f"Unsupported word(s): {unsupported_str}. Only verified ISL signs are displayed."
        )

    if result.missing_video_files:
        st.error(
            "Missing sign video files: "
            + ", ".join(result.missing_video_files)
        )

    if not result.matched_signs:
        st.info(
            "No matching signs found. Supported words: loud, happy, long, short, "
            "big, large, small, little, hot, good, dry."
        )
        return

    if len(result.matched_signs) > 1:
        st.markdown("<div class='section-heading'>Sequential Sign Playback</div>", unsafe_allow_html=True)
        seq_paths = [entry.video_path for _, entry in result.matched_signs]
        stitched_bytes = _stitch_videos_to_mp4(seq_paths)
        if stitched_bytes:
            _, center_vid, _ = st.columns([0.15, 0.7, 0.15])
            with center_vid:
                st.video(stitched_bytes)

    st.markdown("<div class='section-heading'>Matched Sign Videos</div>", unsafe_allow_html=True)
    cols = st.columns(min(3, len(result.matched_signs)))
    for idx, (phrase, entry) in enumerate(result.matched_signs):
        col = cols[idx % len(cols)]
        with col:
            st.markdown(
                f"<div class='video-label-bar'>{idx + 1}. {phrase}</div>",
                unsafe_allow_html=True,
            )
            st.video(str(entry.video_path))


def page_home(predictor: SignPredictor) -> None:
    st.markdown(
        """
        <div class='home-banner'>
            <h1>SignBridge AI</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """
            <div class='clean-card'>
                <div class='clean-card-label'>Direction 1</div>
                <h3>Sign to Speech</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Sign to Speech", key="home_s2s", type="primary", width="stretch"):
            st.session_state.nav_page = "Sign to Speech"
            st.rerun()

    with c2:
        st.markdown(
            """
            <div class='clean-card'>
                <div class='clean-card-label'>Direction 2</div>
                <h3>Text to Sign</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Text to Sign", key="home_t2s", width="stretch"):
            st.session_state.nav_page = "Text to Sign"
            st.rerun()

    with c3:
        st.markdown(
            """
            <div class='clean-card'>
                <div class='clean-card-label'>Direction 2</div>
                <h3>Voice to Sign</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Voice to Sign", key="home_v2s", width="stretch"):
            st.session_state.nav_page = "Voice to Sign"
            st.rerun()

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-heading'>Supported Signs</div>", unsafe_allow_html=True)
    _render_vocab_chips(predictor.supported_display_labels)


def _run_video_prediction_ui(
    video_path: Path,
    source_label: str,
    predictor: SignPredictor,
    detector,
    confidence_threshold: float,
    auto_speak: bool,
) -> None:
    """Run 30-frame dual-view MediaPipe extraction + CNN prediction on a video file."""
    with st.spinner("Analyzing sign video..."):
        features, hand_mask = extract_video_features(video_path, detector)
        detected_frames = int(hand_mask.any(axis=1).sum())
        if detected_frames == 0:
            st.warning("No hands detected in the selected video.")
            return

        pred = predictor.predict(features, confidence_threshold=confidence_threshold)
        st.session_state.last_prediction = pred
        st.session_state.last_recognized_raw = pred.raw_label
        st.session_state.recognition_status = f"{source_label} analyzed."
        if auto_speak and pred.is_confident:
            try:
                st.session_state.tts_audio_bytes = synthesize_speech_wav(
                    pred.display_label
                )
            except Exception:
                pass
        st.rerun()


def _process_browser_captured_frames(
    encoded_frames: List[str],
    predictor: SignPredictor,
    detector,
    confidence_threshold: float,
    min_hand_frames: int,
    require_both_hands: bool,
    auto_speak: bool,
) -> Optional[np.ndarray]:
    """Decode 30 browser JPEG frames, extract 126-D MediaPipe features, and predict."""
    if not encoded_frames or len(encoded_frames) < NUM_FRAMES:
        return None

    feats: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    preview_bgr: Optional[np.ndarray] = None
    best_hand_score = -1
    mid_idx = len(encoded_frames[:NUM_FRAMES]) // 2

    for idx, data_url in enumerate(encoded_frames[:NUM_FRAMES]):
        b64_part = data_url.split(",", 1)[-1] if "," in data_url else data_url
        raw = base64.b64decode(b64_part)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            feats.append(np.zeros(126, dtype=np.float32))
            masks.append(np.zeros(2, dtype=np.uint8))
            continue

        f_vec, h_mask, _ = extract_frame_features(frame, detector)
        feats.append(f_vec)
        masks.append(h_mask)
        score = int(h_mask.sum()) * 100 - abs(idx - mid_idx)
        if score > best_hand_score:
            best_hand_score = score
            preview_bgr = cv2.flip(draw_landmarks_from_features(frame, f_vec, draw_crop_guide=True), 1)

    mask_arr = np.asarray(masks, dtype=np.uint8)
    frames_with_hands = int(mask_arr.any(axis=1).sum())
    left_frames = int(mask_arr[:, 0].sum())
    right_frames = int(mask_arr[:, 1].sum())

    if frames_with_hands < min_hand_frames:
        st.session_state.last_prediction = None
        st.session_state.tts_audio_bytes = None
        st.session_state.recognition_status = (
            f"No hands detected ({frames_with_hands}/{NUM_FRAMES} active frames). "
            "Move into brighter light and keep your hands inside the box."
        )
        return preview_bgr

    if require_both_hands and (left_frames < 4 or right_frames < 4):
        st.session_state.last_prediction = None
        st.session_state.tts_audio_bytes = None
        st.session_state.recognition_status = (
            f"Both hands needed (detected left in {left_frames}/30, right in {right_frames}/30 frames). "
            "Step back so both hands fit in view, or uncheck 'Require both hands in frame'."
        )
        return preview_bgr

    tensor = build_sequence_tensor(feats)
    pred = predictor.predict(tensor, confidence_threshold=confidence_threshold)
    st.session_state.last_prediction = pred
    st.session_state.last_recognized_raw = pred.raw_label
    st.session_state.recognition_status = "Recognized from browser camera."
    if auto_speak and pred.is_confident:
        try:
            st.session_state.tts_audio_bytes = synthesize_speech_wav(pred.display_label)
        except Exception:
            pass
    return preview_bgr


def page_sign_to_speech(predictor: SignPredictor, detector) -> None:
    _render_page_header("Sign to Speech")

    with st.sidebar:
        st.markdown("---")
        st.caption("Camera & Detection")
        camera_index = st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
        confidence_threshold = st.slider("Confidence Level", min_value=0.20, max_value=0.95, value=0.40, step=0.05)
        min_hand_frames = st.slider("Hand Visibility", min_value=3, max_value=25, value=5, step=1)
        auto_speak = st.checkbox("Auto-speak output", value=True)
        require_both_hands = st.checkbox("Require both hands in frame", value=True)
        mirror_input = st.checkbox("Mirror camera", value=False)
        show_crop_guide = st.checkbox("Show frame guide", value=True)

    is_cloud_linux = sys.platform.startswith("linux")
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    with ctrl1:
        if st.button(
            "Start Webcam",
            type="primary",
            width="stretch",
            disabled=is_cloud_linux,
            help="Use the Browser Camera below when running online." if is_cloud_linux else None,
        ):
            st.session_state.webcam_running = True
            st.session_state.frame_buffer.clear()
            st.session_state.hand_mask_buffer.clear()
            st.session_state.recognition_status = "Watching for sign..."
    with ctrl2:
        if st.button("Stop Webcam", width="stretch", disabled=not st.session_state.webcam_running):
            st.session_state.webcam_running = False
            st.session_state.recognition_status = "Stopped."
    with ctrl3:
        if st.button("Retry", width="stretch"):
            st.session_state.frame_buffer.clear()
            st.session_state.hand_mask_buffer.clear()
            st.session_state.last_recognized_raw = None
            st.session_state.recognition_status = "Sequence reset."
    with ctrl4:
        if st.button("Clear", width="stretch"):
            st.session_state.last_prediction = None
            st.session_state.last_recognized_raw = None
            st.session_state.tts_audio_bytes = None
            st.session_state.browser_preview_rgb = None
            st.session_state.frame_buffer.clear()
            st.session_state.hand_mask_buffer.clear()
            st.session_state.recognition_status = "Ready."

    cam_col, res_col = st.columns([1.45, 1.0], gap="large")
    with cam_col:
        st.markdown("<div class='section-heading'>Camera Feed</div>", unsafe_allow_html=True)
        frame_placeholder = st.empty()
        progress_placeholder = st.empty()

    with res_col:
        st.markdown("<div class='section-heading'>Recognized Output</div>", unsafe_allow_html=True)
        result_placeholder = st.empty()
        audio_placeholder = st.empty()

    if not st.session_state.webcam_running:
        with cam_col:
            cam_res = None
            if not _is_mock_runtime():
                cam_res = _browser_cam_component(
                    key="signbridge_bcam",
                    data={"mirror": mirror_input, "show_guide": show_crop_guide},
                    on_frames_change=lambda: None,
                )
            captured_frames = getattr(cam_res, "frames", None)
            browser_audio_autoplay = False
            if captured_frames:
                digest = hashlib.sha256()
                digest.update(str(len(captured_frames)).encode("utf-8"))
                digest.update(str(captured_frames[0]).encode("utf-8"))
                digest.update(str(captured_frames[-1]).encode("utf-8"))
                sig = digest.hexdigest()
                if sig != st.session_state.get("last_browser_payload_sig"):
                    st.session_state["last_browser_payload_sig"] = sig
                    with st.spinner("Analyzing hand movements..."):
                        preview_bgr = _process_browser_captured_frames(
                            captured_frames,
                            predictor,
                            detector,
                            confidence_threshold,
                            min_hand_frames,
                            require_both_hands,
                            auto_speak,
                        )
                    if preview_bgr is not None:
                        st.session_state["browser_preview_rgb"] = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
                    browser_audio_autoplay = bool(auto_speak and st.session_state.get("tts_audio_bytes"))

            if st.session_state.get("browser_preview_rgb") is not None:
                st.image(
                    st.session_state["browser_preview_rgb"],
                    caption="Captured Sign (Hand Tracking)",
                    width="stretch",
                )
        with res_col:
            with result_placeholder.container():
                _render_prediction_panel(
                    st.session_state.last_prediction,
                    st.session_state.recognition_status,
                    auto_play_audio=browser_audio_autoplay,
                    show_controls=True,
                    render_audio=True,
                )

        with st.expander("Test with Uploaded or Sample ISL Video", expanded=False):
            up_tab, sample_tab = st.tabs(["Upload Video", "Sample ISL Clips"])
            with up_tab:
                uploaded_vid = st.file_uploader(
                    "Upload an ISL sign video",
                    type=["mp4", "mov", "avi"],
                    key="s2s_upload_vid",
                )
                if uploaded_vid is not None and st.button(
                    "Run Uploaded Video", key="run_uploaded_video_btn", type="primary"
                ):
                    suffix = Path(uploaded_vid.name).suffix or ".mp4"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_vid:
                        tmp_vid.write(uploaded_vid.read())
                        tmp_vid_path = Path(tmp_vid.name)
                    try:
                        _run_video_prediction_ui(
                            tmp_vid_path,
                            "Uploaded video",
                            predictor,
                            detector,
                            confidence_threshold,
                            auto_speak,
                        )
                    finally:
                        tmp_vid_path.unlink(missing_ok=True)

            with sample_tab:
                raw_videos = sorted((DATASET_DIR / "raw" / "videos").rglob("*.MOV"))
                if raw_videos:
                    raw_root = DATASET_DIR / "raw" / "videos"
                    choices = {str(p.relative_to(raw_root)): p for p in raw_videos}
                else:
                    sample_mp4s = sorted(SIGN_VIDEOS_DIR.glob("*.mp4"))
                    choices = {p.name: p for p in sample_mp4s}

                if choices:
                    selected_key = st.selectbox("Select video", list(choices.keys()))
                    if st.button("Run Prediction", key="run_sample_video_btn", type="primary"):
                        _run_video_prediction_ui(
                            choices[selected_key],
                            "Tested video",
                            predictor,
                            detector,
                            confidence_threshold,
                            auto_speak,
                        )
                else:
                    st.caption("No sample ISL videos found.")
        return

    cap = (
        cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        if sys.platform.startswith("win")
        else cv2.VideoCapture(int(camera_index))
    )
    if not cap.isOpened() and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(int(camera_index))

    if not cap.isOpened():
        st.session_state.webcam_running = False
        if sys.platform.startswith("linux"):
            st.warning(
                "Direct server webcam is unavailable online. Use the Browser Camera, "
                "Upload Video, or Sample Clips below."
            )
        else:
            st.error(
                f"Unable to access webcam at index {camera_index}. "
                "Verify camera permissions in Windows Settings."
            )
        return

    # Request 16:9 HD framing matching the 1920x1080 INCLUDE training aspect ratio
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    with result_placeholder.container():
        _render_prediction_panel(
            st.session_state.last_prediction,
            st.session_state.recognition_status,
            auto_play_audio=False,
            show_controls=False,
            render_audio=False,
        )

    try:
        while st.session_state.webcam_running:
            ok, frame = cap.read()
            if not ok or frame is None:
                st.session_state.recognition_status = "Failed to read frame from webcam."
                break

            # Run MediaPipe on unflipped frame by default to preserve training Left/Right handedness
            proc_frame = cv2.flip(frame, 1) if mirror_input else frame
            frame_features, frame_mask, _ = extract_frame_features(proc_frame, detector)

            st.session_state.frame_buffer.append(frame_features)
            st.session_state.hand_mask_buffer.append(frame_mask)

            annotated = draw_landmarks_from_features(
                proc_frame,
                frame_features,
                draw_crop_guide=show_crop_guide,
            )
            display_frame = annotated if mirror_input else cv2.flip(annotated, 1)

            buf_len = len(st.session_state.frame_buffer)
            has_left = bool(frame_mask[0])
            has_right = bool(frame_mask[1])
            has_hand_now = has_left or has_right
            overlay_text = (
                f"Sign: {buf_len}/{NUM_FRAMES} | "
                f"Left:{'OK' if has_left else '-'} Right:{'OK' if has_right else '-'}"
            )
            cv2.putText(
                display_frame,
                overlay_text,
                (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (16, 200, 140) if (has_left and has_right) else ((0, 190, 255) if has_hand_now else (0, 110, 255)),
                2,
            )

            frame_placeholder.image(
                cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                width="stretch",
            )
            progress_placeholder.progress(buf_len / NUM_FRAMES)

            trigger_audio = False
            if buf_len == NUM_FRAMES:
                mask_arr = np.asarray(st.session_state.hand_mask_buffer, dtype=np.uint8)
                frames_with_hands = int(mask_arr.any(axis=1).sum())
                left_frames = int(mask_arr[:, 0].sum())
                right_frames = int(mask_arr[:, 1].sum())

                if frames_with_hands < min_hand_frames:
                    st.session_state.recognition_status = "No hands detected."
                    for _ in range(NUM_FRAMES // 2):
                        if st.session_state.frame_buffer:
                            st.session_state.frame_buffer.popleft()
                            st.session_state.hand_mask_buffer.popleft()
                elif require_both_hands and (left_frames < 4 or right_frames < 4):
                    st.session_state.recognition_status = (
                        "Keep both hands visible inside the frame."
                    )
                    for _ in range(NUM_FRAMES // 2):
                        if st.session_state.frame_buffer:
                            st.session_state.frame_buffer.popleft()
                            st.session_state.hand_mask_buffer.popleft()
                else:
                    tensor = build_sequence_tensor(list(st.session_state.frame_buffer))
                    pred = predictor.predict(tensor, confidence_threshold=confidence_threshold)

                    now = time.time()
                    is_duplicate = (
                        pred.raw_label == st.session_state.last_recognized_raw
                        and (now - st.session_state.last_prediction_time) < 4.0
                    )

                    if not pred.is_confident:
                        st.session_state.last_prediction = pred
                        st.session_state.recognition_status = (
                            f"Low confidence ({pred.confidence_percent:.1f}%)."
                        )
                    elif is_duplicate:
                        st.session_state.recognition_status = (
                            f"Holding '{pred.display_label}' ({pred.confidence_percent:.1f}%)."
                        )
                    else:
                        st.session_state.last_prediction = pred
                        st.session_state.last_recognized_raw = pred.raw_label
                        st.session_state.last_prediction_time = now
                        st.session_state.recognition_status = (
                            f"Recognized '{pred.display_label}' ({pred.confidence_percent:.1f}%)."
                        )
                        if auto_speak:
                            try:
                                st.session_state.tts_audio_bytes = synthesize_speech_wav(
                                    pred.display_label
                                )
                                trigger_audio = True
                            except Exception:
                                pass

                    st.session_state.frame_buffer.clear()
                    st.session_state.hand_mask_buffer.clear()

                with result_placeholder.container():
                    _render_prediction_panel(
                        st.session_state.last_prediction,
                        st.session_state.recognition_status,
                        auto_play_audio=False,
                        show_controls=False,
                        render_audio=False,
                    )

            if trigger_audio and st.session_state.tts_audio_bytes:
                _render_live_audio_player(audio_placeholder, st.session_state.tts_audio_bytes)
    finally:
        cap.release()


def page_text_to_sign() -> None:
    _render_page_header("Text to Sign")

    try:
        _, entries = load_sign_vocabulary()
        supported_words = [e.canonical_sign for e in entries]
    except Exception as exc:
        st.error(f"Could not load vocabulary: {exc}")
        supported_words = []

    with st.container(border=True):
        examples = ["good happy", "hot dry", "big small", "loud short long"]
        ex_cols = st.columns(len(examples))
        for i, ex in enumerate(examples):
            if ex_cols[i].button(ex, key=f"ex_btn_{i}", width="stretch"):
                st.session_state["text_to_sign_input"] = ex

        user_text = st.text_input(
            "Enter English text",
            key="text_to_sign_input",
            placeholder="Type English words (e.g., good happy hot)...",
        )

    if supported_words:
        with st.expander("Supported Vocabulary"):
            _render_vocab_chips(supported_words)

    _render_sign_sequence_output(user_text)

    with st.expander("Add Verified ISL Sign Video"):
        c1, c2 = st.columns(2)
        with c1:
            new_word = st.text_input("Sign word or phrase", key="new_sign_word")
            new_aliases = st.text_input("Aliases (comma-separated)", key="new_sign_aliases")
        with c2:
            new_source = st.text_input(
                "Source",
                value="User-verified ISL recording",
                key="new_sign_source",
            )
            uploaded_video = st.file_uploader("Upload .mp4 video", type=["mp4"], key="new_sign_file")

        if st.button("Save Sign", key="save_new_sign_btn", type="primary"):
            if not new_word.strip() or uploaded_video is None:
                st.error("Provide both a sign word and an .mp4 video file.")
            else:
                SIGN_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
                safe_name = new_word.strip().lower().replace(" ", "_") + ".mp4"
                (SIGN_VIDEOS_DIR / safe_name).write_bytes(uploaded_video.read())
                aliases_list = [a.strip() for a in new_aliases.split(",") if a.strip()]
                add_sign_mapping(
                    canonical_sign=new_word.strip(),
                    video_filename=safe_name,
                    aliases=aliases_list,
                    source=new_source.strip() or "User-verified ISL recording",
                )
                st.success(f"Added sign '{new_word.strip()}'.")
                st.rerun()


def page_voice_to_sign() -> None:
    _render_page_header("Voice to Sign")

    c_audio, c_edit = st.columns([1.05, 1.0], gap="large")

    with c_audio:
        with st.container(border=True):
            tab_browser, tab_mic = st.tabs(["Browser Microphone", "Laptop Microphone"])

            with tab_browser:
                audio_input = st.audio_input("Record speech")
                if audio_input is not None:
                    if st.button("Transcribe Audio", type="primary", key="transcribe_browser_btn", width="stretch"):
                        with st.spinner("Transcribing..."):
                            res = transcribe_audio_bytes(audio_input.getvalue())
                        if res.success:
                            st.session_state.voice_transcript = res.text
                            st.success(f"Transcribed: {res.text}")
                        else:
                            st.warning(res.error_message or "Transcription failed.")

            with tab_mic:
                mics = list_input_microphones()
                st.caption(
                    f"{len(mics)} input device(s) available."
                    if mics
                    else "No input microphones detected."
                )
                duration = st.slider("Duration (seconds)", min_value=2, max_value=8, value=4)
                if st.button("Record Speech", key="record_sys_mic_btn", width="stretch"):
                    with st.spinner(f"Listening for {duration} seconds..."):
                        res = record_and_transcribe_microphone(duration_seconds=float(duration))
                    if res.success:
                        st.session_state.voice_transcript = res.text
                        st.success(f"Transcribed: {res.text}")
                    else:
                        st.warning(res.error_message or "Microphone transcription failed.")

    with c_edit:
        with st.container(border=True):
            edited_text = st.text_area(
                "Transcript (editable)",
                value=st.session_state.voice_transcript,
                height=160,
                placeholder="Transcribed text appears here, or type manually...",
            )
            st.session_state.voice_transcript = edited_text

    _render_sign_sequence_output(edited_text)


def page_about(predictor: SignPredictor) -> None:
    _render_page_header("About")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class='clean-card'>
                <div class='clean-card-label'>Purpose</div>
                <h3>Two-Way Sign Communication</h3>
                <p style='margin-top:0.5rem; font-size:0.88rem; color:#475569;'>
                    Helps bridge everyday conversations between Indian Sign Language users and non-signers through sign recognition and sign video playback.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class='clean-card'>
                <div class='clean-card-label'>Capabilities</div>
                <h3>Included Features</h3>
                <p style='margin-top:0.5rem; font-size:0.88rem; color:#475569;'>
                    Sign to Speech via camera or video, Text to Sign playback, and Voice to Sign with editable transcripts.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div class='section-heading'>Supported Signs</div>", unsafe_allow_html=True)
    _render_vocab_chips(predictor.supported_display_labels)

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Notes**")
        st.markdown(
            "- This initial release supports 9 common Indian Sign Language words.\n"
            "- Keep both hands clearly inside the camera frame for best sign recognition.\n"
            "- Text and Voice to Sign play matching sign clips sequentially word by word.\n"
            "- Manual typing is always available if voice recording cannot be used."
        )


def main() -> None:
    _init_session_state()

    try:
        predictor = get_predictor()
        detector = get_hand_landmarker()
    except Exception as exc:
        st.error(f"Startup asset initialization failed: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown(
            """
            <div class='sb-brand'>
                <div class='sb-brand-title'>SignBridge AI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for page_name in PAGES:
            is_active = st.session_state.nav_page == page_name
            if st.button(
                page_name,
                key=f"nav_btn_{page_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if not is_active:
                    st.session_state.nav_page = page_name
                    if page_name != "Sign to Speech":
                        st.session_state.webcam_running = False
                    st.rerun()

    if st.session_state.nav_page == "Home":
        page_home(predictor)
    elif st.session_state.nav_page == "Sign to Speech":
        page_sign_to_speech(predictor, detector)
    elif st.session_state.nav_page == "Text to Sign":
        page_text_to_sign()
    elif st.session_state.nav_page == "Voice to Sign":
        page_voice_to_sign()
    elif st.session_state.nav_page == "About":
        page_about(predictor)


if __name__ == "__main__":
    main()
