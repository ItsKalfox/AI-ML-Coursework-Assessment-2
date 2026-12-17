from pathlib import Path
import cv2


class FaceDetector:
    def __init__(self, scale_factor=1.15, min_neighbors=5, min_size=(60, 60)):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.classifier = cv2.CascadeClassifier(str(cascade_path))
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        equalised = cv2.equalizeHist(gray)
        faces = self.classifier.detectMultiScale(
            equalised,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    @staticmethod
    def extract_roi(frame, box):
        x, y, w, h = box
        return frame[y : y + h, x : x + w]
