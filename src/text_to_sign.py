"""English Text-to-ISL vocabulary matching and verified sign video retrieval."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src import ASSETS_DIR, SIGN_VIDEOS_DIR

DEFAULT_VOCAB_PATH = ASSETS_DIR / "sign_vocabulary.json"


@dataclass
class SignVideoEntry:
    """Represents a verified ISL sign video entry in the vocabulary library."""

    canonical_sign: str
    video_filename: str
    video_path: Path
    source: str
    aliases: Tuple[str, ...]

    @property
    def exists(self) -> bool:
        return self.video_path.is_file() and self.video_path.stat().st_size > 0


@dataclass
class TextToSignResult:
    """Result of translating normalized English text into verified ISL signs."""

    original_text: str
    normalized_text: str
    tokens: List[str]
    matched_signs: List[Tuple[str, SignVideoEntry]]
    unsupported_words: List[str]
    missing_video_files: List[str]


def normalize_english_text(text: str) -> str:
    """Lowercase text, strip punctuation, and normalize whitespace."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def load_sign_vocabulary(
    vocab_path: Optional[Path | str] = None,
    videos_dir: Optional[Path | str] = None,
) -> Tuple[Dict[str, SignVideoEntry], List[SignVideoEntry]]:
    """Load the structured ISL vocabulary JSON and build phrase lookup maps.

    Supports two JSON structures cleanly:
    1. Structured metadata dictionary under ``"signs"`` (preferred).
    2. Simple ``{"word": "filename.mp4"}`` flat mapping.
    """
    resolved_vocab = Path(vocab_path) if vocab_path is not None else DEFAULT_VOCAB_PATH
    resolved_videos_dir = Path(videos_dir) if videos_dir is not None else SIGN_VIDEOS_DIR

    if not resolved_vocab.is_file():
        raise FileNotFoundError(
            f"Sign vocabulary file not found: {resolved_vocab}"
        )

    with resolved_vocab.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    lookup: Dict[str, SignVideoEntry] = {}
    entries: List[SignVideoEntry] = []

    if isinstance(raw_data, dict) and "signs" in raw_data and isinstance(raw_data["signs"], dict):
        for canonical, meta in raw_data["signs"].items():
            filename = str(meta["video"])
            source = str(meta.get("source", "ai4bharat/INCLUDE (ISL)"))
            aliases = tuple(
                normalize_english_text(a)
                for a in meta.get("aliases", [canonical])
                if normalize_english_text(a)
            )
            if not aliases:
                aliases = (normalize_english_text(canonical),)

            entry = SignVideoEntry(
                canonical_sign=str(canonical),
                video_filename=filename,
                video_path=resolved_videos_dir / filename,
                source=source,
                aliases=aliases,
            )
            entries.append(entry)
            for alias in aliases:
                lookup[alias] = entry
            lookup[normalize_english_text(canonical)] = entry
    elif isinstance(raw_data, dict):
        for word, filename in raw_data.items():
            norm_word = normalize_english_text(str(word))
            if not norm_word:
                continue
            entry = SignVideoEntry(
                canonical_sign=norm_word,
                video_filename=str(filename),
                video_path=resolved_videos_dir / str(filename),
                source="Verified ISL Vocabulary",
                aliases=(norm_word,),
            )
            entries.append(entry)
            lookup[norm_word] = entry
    else:
        raise ValueError(f"Unsupported vocabulary JSON structure in {resolved_vocab}")

    return lookup, entries


def add_sign_mapping(
    canonical_sign: str,
    video_filename: str,
    aliases: Optional[List[str]] = None,
    source: str = "User-verified ISL recording",
    vocab_path: Optional[Path | str] = None,
) -> Path:
    """Persist a new verified ISL sign mapping into ``sign_vocabulary.json``."""
    resolved_vocab = Path(vocab_path) if vocab_path is not None else DEFAULT_VOCAB_PATH
    resolved_vocab.parent.mkdir(parents=True, exist_ok=True)

    if resolved_vocab.is_file():
        with resolved_vocab.open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"notes": "Verified ISL sign vocabulary", "signs": {}}

    if "signs" not in data or not isinstance(data["signs"], dict):
        data = {"notes": "Verified ISL sign vocabulary", "signs": {}}

    norm_canonical = normalize_english_text(canonical_sign)
    if not norm_canonical:
        raise ValueError("Canonical sign name cannot be empty.")

    cleaned_aliases = sorted(
        {
            norm_canonical,
            *(normalize_english_text(a) for a in (aliases or []) if normalize_english_text(a)),
        }
    )

    data["signs"][norm_canonical] = {
        "video": video_filename,
        "source": source,
        "aliases": cleaned_aliases,
    }

    with resolved_vocab.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return resolved_vocab


def translate_text_to_signs(
    text: str,
    vocab_path: Optional[Path | str] = None,
    videos_dir: Optional[Path | str] = None,
) -> TextToSignResult:
    """Match English words/phrases sequentially against the verified ISL library.

    Uses greedy longest-phrase matching (up to 3 words) so compound entries like
    ``"big large"`` or ``"small little"`` match cleanly while single words like
    ``"big"`` or ``"large"`` also resolve to their verified sign videos.
    """
    normalized = normalize_english_text(text)
    if not normalized:
        return TextToSignResult(
            original_text=text or "",
            normalized_text="",
            tokens=[],
            matched_signs=[],
            unsupported_words=[],
            missing_video_files=[],
        )

    lookup, _ = load_sign_vocabulary(vocab_path=vocab_path, videos_dir=videos_dir)
    tokens = normalized.split()

    matched_signs: List[Tuple[str, SignVideoEntry]] = []
    unsupported_words: List[str] = []
    missing_video_files: List[str] = []

    max_phrase_len = max((len(k.split()) for k in lookup), default=1)
    idx = 0
    while idx < len(tokens):
        matched_entry: Optional[SignVideoEntry] = None
        matched_phrase = ""
        matched_span = 1

        for span in range(min(max_phrase_len, len(tokens) - idx), 0, -1):
            candidate = " ".join(tokens[idx : idx + span])
            if candidate in lookup:
                matched_entry = lookup[candidate]
                matched_phrase = candidate
                matched_span = span
                break

        if matched_entry is not None:
            if matched_entry.exists:
                matched_signs.append((matched_phrase, matched_entry))
            else:
                if matched_entry.video_filename not in missing_video_files:
                    missing_video_files.append(matched_entry.video_filename)
                unsupported_words.append(matched_phrase)
            idx += matched_span
        else:
            unsupported_words.append(tokens[idx])
            idx += 1

    return TextToSignResult(
        original_text=text or "",
        normalized_text=normalized,
        tokens=tokens,
        matched_signs=matched_signs,
        unsupported_words=unsupported_words,
        missing_video_files=missing_video_files,
    )
