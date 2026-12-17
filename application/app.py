import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from application.src.data.preprocessing import CLASS_NAMES
from application.src.realtime.face_detector import FaceDetector
from application.src.realtime.inference import ExpressionClassifier

CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "best_model.pth"
CAMERA_INDEX = 0

EXPRESSION_COLORS = {
    "Angry": (60, 60, 235),
    "Disgust": (40, 170, 90),
    "Fear": (190, 80, 190),
    "Happy": (50, 200, 80),
    "Sad": (220, 140, 50),
    "Surprise": (40, 195, 245),
    "Neutral": (200, 200, 200),
}


def draw_face_box(frame, box, label, confidence):
    x, y, w, h = box
    color = EXPRESSION_COLORS.get(label, (0, 220, 0))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)

    text = f"{label}: {confidence:.1f}%"
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    banner_y1 = max(0, y - th - baseline - 8)
    banner_y2 = max(th + baseline + 8, y)
    cv2.rectangle(frame, (x, banner_y1), (x + max(w, tw + 12), banner_y2), color, cv2.FILLED)

    text_color = (15, 15, 15) if label in ("Surprise", "Neutral", "Happy") else (255, 255, 255)
    cv2.putText(frame, text, (x + 5, banner_y2 - baseline - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1, cv2.LINE_AA)


def draw_score_panel(frame, probs):
    h, w = frame.shape[:2]
    x1, y1 = max(10, w - 242), 12
    x2, y2 = w - 12, 212

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 24), cv2.FILLED)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 100), 1)

    cv2.putText(frame, "Visible Expression Scores", (x1 + 10, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)

    bar_x = x1 + 84
    max_bar_w = (x2 - bar_x) - 44
    for i, name in enumerate(CLASS_NAMES):
        row_y = y1 + 44 + i * 23
        p = probs.get(name, 0.0) if probs else 0.0
        color = EXPRESSION_COLORS.get(name, (200, 200, 200))

        cv2.putText(frame, name, (x1 + 10, row_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 225, 225), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (bar_x, row_y - 8), (bar_x + max_bar_w, row_y + 5), (55, 55, 62), cv2.FILLED)
        fill_w = int(round(max_bar_w * np.clip(p, 0.0, 1.0)))
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, row_y - 8), (bar_x + fill_w, row_y + 5), color, cv2.FILLED)
        cv2.putText(frame, f"{p * 100:4.0f}%", (bar_x + max_bar_w + 5, row_y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)


def draw_no_face(frame):
    h, w = frame.shape[:2]
    msg = "No face detected"
    (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cx = (w - tw) // 2
    cy = h - 30
    cv2.rectangle(frame, (cx - 10, cy - th - 8), (cx + tw + 10, cy + 8), (30, 30, 180), cv2.FILLED)
    cv2.putText(frame, msg, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    classifier = ExpressionClassifier(CHECKPOINT_PATH)
    detector = FaceDetector()

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    window_title = "Facial Expression Recognition"
    print(f"Running on {classifier.device}. Press 'q' or 'Esc' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            boxes = detector.detect(frame)
            primary_probs = None

            for i, box in enumerate(boxes):
                face_roi = detector.extract_roi(frame, box)
                if face_roi.size == 0:
                    continue
                label, confidence, probs = classifier.predict(face_roi)
                if i == 0:
                    primary_probs = probs
                draw_face_box(frame, box, label, confidence)

            if not boxes:
                draw_no_face(frame)

            draw_score_panel(frame, primary_probs)
            cv2.imshow(window_title, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
