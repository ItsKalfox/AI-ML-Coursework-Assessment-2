"""Image preprocessing and official FER2013 class label definitions.

This module serves as the single source of truth for:
  1. Official FER2013 expression class labels (0..6), preventing alphabetical
     folder-sorting mismatches (`Sad`, `Surprise`, `Neutral`).
  2. Face-region preprocessing that mirrors the exact 48x48 grayscale conversion,
     [0, 1] scaling, and training-split z-score normalisation used during CNN
     training and saved inside `checkpoints/best_model.pth`.
"""

from __future__ import annotations

from typing import Dict, List

# Standard FER2013 input image dimensions (48 x 48 grayscale)
IMAGE_SIZE: int = 48

# Official FER2013 class order (index -> human-readable expression label)
CLASS_NAMES: List[str] = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

# Explicit mapping from dataset folder names to official integer labels
FOLDER_TO_LABEL: Dict[str, int] = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "sad": 4,
    "surprise": 5,
    "neutral": 6,
}

LABEL_TO_NAME: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Default leak-free training-split normalisation constants (from Notebook 01)
DEFAULT_NORM_MEAN: float = 0.507922
DEFAULT_NORM_STD: float = 0.255219
