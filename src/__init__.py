"""SignBridge AI core package and shared project path helpers."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"
SIGN_VIDEOS_DIR = ASSETS_DIR / "sign_videos"


def resolve_model_file(filename: str) -> Path:
    """Resolve a model or config file from ``models/`` or ``models/models/``.

    The user's local workspace may place model artifacts directly under
    ``models/`` or inside the nested ``models/models/`` directory created when
    extracting Drive archives. Direct ``models/`` paths take precedence.
    """
    direct_path = MODELS_DIR / filename
    if direct_path.is_file():
        return direct_path

    nested_path = MODELS_DIR / "models" / filename
    if nested_path.is_file():
        return nested_path

    raise FileNotFoundError(
        f"Required model asset '{filename}' was not found in "
        f"'{MODELS_DIR}' or '{MODELS_DIR / 'models'}'."
    )
