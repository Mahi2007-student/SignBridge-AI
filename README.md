# SignBridge AI – Two-Way Indian Sign Language Communication Platform

SignBridge AI is an AI-powered two-way communication platform designed to reduce communication barriers between Deaf or hard-of-hearing Indian Sign Language (ISL) users and people who do not understand sign language.

---

## 1. Problem Statement

Everyday conversations in **education, healthcare, workplaces, and public services** break down when Deaf or hard-of-hearing ISL signers and non-signing English speakers cannot understand each other in real time.

SignBridge AI bridges both communication directions inside one local **Streamlit** application:

1. **Direction 1 — ISL → English Text & Speech**
   - `Webcam → MediaPipe Hand Landmarker (126 dual-view features × 30 frames) → Original Temporal CNN (signbridge_cnn.keras) → English Text → Offline TTS Audio`
2. **Direction 2 — English Text / Voice → ISL**
   - `Text or Microphone → Speech Recognition (when voice) → Text Normalization & Vocabulary Matching → Verified ai4bharat/INCLUDE ISL Sign Videos`

---

## 2. Project Structure

```text
SignBridge_AI/
├── app.py                          # Main 5-page Streamlit application
├── requirements.txt                # Compatible local Python dependencies
├── README.md
├── .gitignore
├── assets/
│   ├── sign_vocabulary.json        # Structured verified ISL vocabulary mapping
│   └── sign_videos/                # Browser-playable verified INCLUDE ISL .mp4 clips
├── dataset/
│   ├── processed/                  # Video manifests from ai4bharat/INCLUDE
│   └── raw/                        # Raw INCLUDE dataset videos
├── models/
│   └── models/                     # signbridge_cnn.keras, label_mapping.json, hand_landmarker.task
├── outputs/                        # Extracted features & notebook evaluation reports
├── src/
│   ├── __init__.py                 # Shared paths and model file resolver
│   ├── hand_landmarks.py           # MediaPipe dual-view hand detection & skeleton overlay
│   ├── data_preprocessing.py       # Exact 126-feature coordinate mapping & 30-frame tensors
│   ├── sign_prediction.py          # Cached CNN loading, label mapping & inference
│   ├── text_to_sign.py             # Text normalization & verified ISL video retrieval
│   ├── speech_to_text.py           # Browser audio / system mic capture & transcription
│   └── text_to_speech.py           # Offline Windows SAPI5 speech synthesis (pyttsx3)
└── tests/
    └── test_signbridge.py          # Automated module & end-to-end verification tests
```

---

## 3. Machine-Learning Model & Dataset Details

- **Dataset:** `ai4bharat/INCLUDE` — `192` unique ISL videos across `9` adjective classes (`134` train / `29` validation / `29` held-out test).
- **Exact Feature Extraction (reproduced in `src/hand_landmarks.py` & `src/data_preprocessing.py`):**
  - `30` frames sampled per video (`np.linspace(0, total_frames - 1, 30, dtype=int)`).
  - MediaPipe `HandLandmarker` (`RunningMode.IMAGE`, `num_hands=2`, `min_hand_detection_confidence=0.3`, `min_hand_presence_confidence=0.3`).
  - Dual-view detection comparing original frame vs. central crop (`15%–85%` width, `15%–95%` height) enlarged 2× (`cv2.INTER_CUBIC`); selects crop when `crop_count > original_count`.
  - `126` features per frame: Left hand (`0:63`) + Right hand (`63:126`), zero-padded when a hand is missing. Final tensor shape: `(1, 30, 126)`.
- **Selected Production Model:** `signbridge_cnn.keras` (Original Temporal CNN, `126` features)
  - `Conv1D(64, k=3, relu)` → `MaxPooling1D(2)` → `Dropout(0.3)` → `Conv1D(128, k=3, relu)` → `GlobalAveragePooling1D` → `Dense(64, relu)` → `Dropout(0.3)` → `Dense(9, softmax)`
- **Held-Out Test Comparison (29 samples):**

| Model | Features | Correct | Test Accuracy |
|---|---|---|---|
| Original LSTM | 126 | 16 / 29 | 55.17% |
| **Original CNN (Selected)** | **126** | **19 / 29** | **65.52%** |
| Experimental LSTM | 136 | 23 / 29 | 79.31% |
| Experimental CNN | 136 | 24 / 29 | 82.76% |

---

## 4. Supported Vocabulary (Initial 9-Class Release)

| Class ID & Label | Display Word |
|---|---|
| `1. loud` | `loud` |
| `3. happy` | `happy` |
| `78. long` | `long` |
| `79. short` | `short` |
| `83. big large` | `big / large` |
| `84. small little` | `small / little` |
| `87. hot` | `hot` |
| `94. good` | `good` |
| `97. dry` | `dry` |

---

## 5. Windows Setup & Running Locally

Open PowerShell in `SignBridge_AI/`:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

*(If your Python `Scripts\` directory is on `PATH`, `streamlit run app.py` also works.)*

### Running Tests

```powershell
pytest -v
```

---

## 6. Usage Guide

1. **Home / Dashboard:** Overview of both communication directions and quick navigation.
2. **Sign to Speech:** Click **Start Webcam**, perform one of the 9 supported ISL signs for 30 frames, view the recognized word & confidence, and listen to automatic/manual speech output. You can also test offline on local dataset `.MOV` videos.
3. **Text to Sign:** Enter an English word or sentence. Supported words display verified `ai4bharat/INCLUDE` ISL videos sequentially; unsupported words are clearly listed.
4. **Voice to Sign:** Record via browser microphone or laptop system mic, edit the transcribed sentence if needed, and play the matching ISL sign sequence.
5. **About the Project:** Review model metrics, architecture, supported classes, and limitations.

---

## 7. Known Limitations & Future Improvements

- **Vocabulary scope:** Initial release supports 9 adjective classes only.
- **Accuracy:** The selected 126-feature CNN scored `65.52%` on the 29-sample test set (`short` and `small little` have similar wrist/hand trajectories).
- **Grammar:** Text/Voice-to-Sign performs word-by-word lookup rather than full English-to-ISL syntactic reordering.
- **STT connectivity:** Google Speech Recognition in `SpeechRecognition` requires internet access (editable text fallback is always available).
- **Future improvements:** Expand vocabulary across INCLUDE categories, integrate finger-extension geometric features or pose context, and add offline Whisper/Vosk speech recognition.
