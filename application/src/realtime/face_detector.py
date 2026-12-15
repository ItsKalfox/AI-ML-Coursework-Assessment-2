"""OpenCV Haar Cascade face detection module.

Responsibility boundary:
  - This module handles ONLY face localisation (finding bounding boxes in BGR frames).
  - Expression classification is handled separately by PyTorch in `inference.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


class FaceDetector:
    """Wrapper around OpenCV's pre-trained frontal Haar Cascade face detector."""

    def __init__(
        self,
        cascade_path: str | Path | None = None,
        scale_factor: float = 1.15,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (60, 60),
    ) -> None:
        if cascade_path is None:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        else:
            cascade_path = Path(cascade_path)

        if not cascade_path.exists():
            raise FileNotFoundError(f"Haar cascade file not found: {cascade_path}")

        self.cascade_path = cascade_path
        self.classifier = cv2.CascadeClassifier(str(cascade_path))
        if self.classifier.empty():
            raise RuntimeError(f"Failed to load OpenCV Haar cascade from: {cascade_path}")

        self.scale_factor = float(scale_factor)
        self.min_neighbors = int(min_neighbors)
        self.min_size = (int(min_size[0]), int(min_size[1]))

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces in a BGR frame and return boxes sorted largest-first.

        Returns
        -------
        List[Tuple[int, int, int, int]]
            List of (x, y, w, h) pixel bounding boxes sorted by descending area.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        # Histogram equalisation improves Haar Cascade robustness under uneven indoor lighting
        # (used ONLY for face detection; the raw grayscale ROI is passed to the CNN).
        equalised = cv2.equalizeHist(gray)

        raw_faces = self.classifier.detectMultiScale(
            equalised,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if len(raw_faces) == 0:
            return []

        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in raw_faces]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    @staticmethod
    def extract_roi(
        frame: np.ndarray,
        box: Tuple[int, int, int, int],
        padding_ratio: float = 0.0,
    ) -> np.ndarray:
        """Safely crop a face bounding box (x, y, w, h) clamped to frame boundaries."""
        frame_h, frame_w = frame.shape[:2]
        x, y, w, h = box
        pad_x = int(w * padding_ratio)
        pad_y = int(h * padding_ratio)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(frame_w, x + w + pad_x)
        y2 = min(frame_h, y + h + pad_y)
        return frame[y1:y2, x1:x2]