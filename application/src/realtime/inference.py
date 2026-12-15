"""Real-time PyTorch CNN inference engine with automatic CUDA/CPU selection.

Loads `checkpoints/best_model.pth` independently of any Jupyter Notebook,
reconstructing the exact `ExpressionCNN` architecture, normalisation constants,
and class label order saved inside the checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from ..data.preprocessing import (
    CLASS_NAMES,
    DEFAULT_NORM_MEAN,
    DEFAULT_NORM_STD,
    preprocess_face_roi,
)
from ..models.cnn import ExpressionCNN


def select_device(force_cpu: bool = False) -> Tuple[torch.device, str]:
    """Automatically select a dedicated CUDA GPU when available, else fall back to CPU."""
    if not force_cpu and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        dev = torch.device("cuda")
        desc = f"CUDA ({torch.cuda.get_device_name(0)})"
        return dev, desc
    return torch.device("cpu"), "CPU (fallback)"


class ExpressionClassifier:
    """Loads a trained ExpressionCNN checkpoint and runs real-time expression inference."""

    def __init__(self, checkpoint_path: str | Path, force_cpu: bool = False) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.checkpoint_path}\n"
                "Run Notebooks 01–04 first to generate checkpoints/best_model.pth."
            )

        self.device, self.device_description = select_device(force_cpu=force_cpu)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        self.model_config: Dict = checkpoint["model_config"]
        self.class_names = list(checkpoint.get("class_names", CLASS_NAMES))
        norm = checkpoint.get("normalisation", {})
        self.norm_mean = float(norm.get("mean", DEFAULT_NORM_MEAN))
        self.norm_std = float(norm.get("std", DEFAULT_NORM_STD))
        self.experiment_name = str(checkpoint.get("selected_from", checkpoint.get("experiment_name", "unknown")))
        self.display_name = str(checkpoint.get("display_name", self.experiment_name))

        self.model = ExpressionCNN.from_config(self.model_config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # Warm up GPU kernels once so first live webcam frame has minimal latency
        with torch.no_grad():
            dummy = torch.zeros((1, 1, 48, 48), dtype=torch.float32, device=self.device)
            _ = self.model(dummy)

    def predict(self, face_roi: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Classify a cropped face ROI into one of the seven visible facial expressions.

        Returns
        -------
        predicted_label : str
            Top predicted expression category (e.g. 'Happy').
        confidence_pct : float
            Softmax confidence percentage in [0.0, 100.0].
        probabilities : Dict[str, float]
            Per-class softmax probabilities in [0.0, 1.0] for all 7 classes.
        """
        tensor = preprocess_face_roi(face_roi, mean=self.norm_mean, std=self.norm_std)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_idx = int(np.argmax(probs))
        predicted_label = self.class_names[top_idx]
        confidence_pct = float(probs[top_idx] * 100.0)
        prob_dict = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
        return predicted_label, confidence_pct, prob_dict