from pathlib import Path
import numpy as np
import torch

from ..data.preprocessing import CLASS_NAMES, preprocess_face_roi
from ..models.cnn import ExpressionCNN


class ExpressionClassifier:
    def __init__(self, checkpoint_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(Path(checkpoint_path), map_location=self.device, weights_only=False)

        self.class_names = list(checkpoint.get("class_names", CLASS_NAMES))
        norm = checkpoint.get("normalisation", {})
        self.norm_mean = float(norm.get("mean", 0.507922))
        self.norm_std = float(norm.get("std", 0.255219))

        self.model = ExpressionCNN.from_config(checkpoint["model_config"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, face_roi):
        tensor = preprocess_face_roi(face_roi, mean=self.norm_mean, std=self.norm_std).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_idx = int(np.argmax(probs))
        label = self.class_names[top_idx]
        confidence = float(probs[top_idx] * 100.0)
        prob_dict = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
        return label, confidence, prob_dict
