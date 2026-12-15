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

import cv2
import numpy as np
import torch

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


def preprocess_face_roi(
    face_roi: np.ndarray,
    mean: float = DEFAULT_NORM_MEAN,
    std: float = DEFAULT_NORM_STD,
) -> torch.Tensor:
    """Convert a cropped face ROI into a normalised (1, 1, 48, 48) float32 tensor.

    Parameters
    ----------
    face_roi : np.ndarray
        Cropped facial region in either OpenCV BGR (H, W, 3) or grayscale (H, W) format.
    mean : float
        Training-split pixel mean in [0, 1] (loaded from the model checkpoint).
    std : float
        Training-split pixel standard deviation in [0, 1] (loaded from the model checkpoint).

    Returns
    -------
    torch.Tensor
        Tensor of shape (1, 1, 48, 48), dtype float32, ready for ExpressionCNN inference.
    """
    if face_roi is None or face_roi.size == 0:
        raise ValueError("Cannot preprocess an empty face region.")

    # Convert BGR/BGRA images to single-channel grayscale
    if face_roi.ndim == 3:
        if face_roi.shape[2] == 4:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGRA2GRAY)
        elif face_roi.shape[2] == 3:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_roi[:, :, 0]
    elif face_roi.ndim == 2:
        gray = face_roi
    else:
        raise ValueError(f"Unsupported face ROI dimensions: {face_roi.shape}")

    # Resize to 48x48 using INTER_AREA when downsampling (best anti-aliasing) or INTER_LINEAR when upsampling
    h, w = gray.shape[:2]
    if (w, h) != (IMAGE_SIZE, IMAGE_SIZE):
        interp = cv2.INTER_AREA if (w > IMAGE_SIZE or h > IMAGE_SIZE) else cv2.INTER_LINEAR
        resized = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interp)
    else:
        resized = gray

    # Scale uint8 [0, 255] -> float32 [0.0, 1.0] and apply exact z-score normalisation
    normalised = (resized.astype(np.float32) / 255.0 - float(mean)) / float(std)

    # Add batch and channel dimensions -> (1, 1, 48, 48)
    tensor = torch.from_numpy(normalised).unsqueeze(0).unsqueeze(0)
    return tensor