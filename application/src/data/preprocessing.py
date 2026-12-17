import cv2
import numpy as np
import torch

IMAGE_SIZE = 48

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

FOLDER_TO_LABEL = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "sad": 4,
    "surprise": 5,
    "neutral": 6,
}


def preprocess_face_roi(face_roi, mean=0.507922, std=0.255219):
    if face_roi.ndim == 3:
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_roi

    resized = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    normalised = (resized.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(normalised).unsqueeze(0).unsqueeze(0)
