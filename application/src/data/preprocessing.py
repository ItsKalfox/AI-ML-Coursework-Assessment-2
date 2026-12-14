"""Official FER2013 class label definitions and input image constants."""

IMAGE_SIZE: int = 48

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

LABEL_TO_NAME = {idx: name for idx, name in enumerate(CLASS_NAMES)}
