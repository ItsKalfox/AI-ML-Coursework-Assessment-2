"""Real-time Facial Expression Recognition Desktop Application (Python + OpenCV + PyTorch).

Usage (from repository root):
    python application/app.py
    python application/app.py --camera 0
    python application/app.py --image FER2013-Dataset/test/happy/PrivateTest_10077120.jpg

Controls while live window is open:
    q / Esc : Exit application cleanly

Note: Predictions classify visible facial expressions based on FER2013 visual patterns
and should not be interpreted as definitive assessments of internal emotional state.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

# Ensure repository root is on sys.path whether executed as `python application/app.py` or inside `application/`
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from application.src.realtime.face_detector import FaceDetector
from application.src.realtime.inference import ExpressionClassifier

# Distinct BGR colours per expression category for clear visual feedback
EXPRESSION_COLORS: Dict[str, tuple[int, int, int]] = {
    "Angry": (60, 60, 235),       # Red
    "Disgust": (40, 170, 90),     # Dark green
    "Fear": (190, 80, 190),       # Purple
    "Happy": (50, 200, 80),       # Bright green
    "Sad": (220, 140, 50),        # Blue
    "Surprise": (40, 195, 245),   # Amber / yellow
    "Neutral": (200, 200, 200),   # Light grey
}


def draw_face_overlay(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    confidence_pct: float,
) -> None:
    """Draw bounding box and filled label/confidence banner for a detected face."""
    x, y, w, h = box
    color = EXPRESSION_COLORS.get(label, (0, 220, 0))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    text = f"{label}: {confidence_pct:.1f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    banner_y1 = max(0, y - th - baseline - 10)
    banner_y2 = max(th + baseline + 10, y)
    banner_x2 = min(frame.shape[1], x + max(w, tw + 14))

    cv2.rectangle(frame, (x, banner_y1), (banner_x2, banner_y2), color, cv2.FILLED)
    cv2.putText(
        frame,
        text,
        (x + 6, banner_y2 - baseline - 4),
        font,
        font_scale,
        (15, 15, 15) if label in ("Surprise", "Neutral", "Happy") else (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def open_webcam(camera_index: int) -> cv2.VideoCapture:
    """Open a webcam capture device with Windows DirectShow fallback when needed."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    return cap


def run_single_image_mode(
    image_path: Path,
    detector: FaceDetector,
    classifier: ExpressionClassifier,
    skip_detection: bool = False,
) -> None:
    """Offline diagnostic mode: run inference on a single image file (useful for verification)."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"OpenCV failed to read image: {image_path}")

    boxes = [] if skip_detection else detector.detect(img)
    if boxes:
        print(f"Detected {len(boxes)} face(s) in {image_path.name}:")
        for idx, box in enumerate(boxes, start=1):
            roi = detector.extract_roi(img, box)
            label, conf, probs = classifier.predict(roi)
            print(f"  Face #{idx} {box} -> {label} ({conf:.2f}%)")
    else:
        # Fallback for pre-cropped 48x48 FER2013 images where Haar Cascade expects a larger frame
        label, conf, probs = classifier.predict(img)
        print(f"Direct ROI classification ({image_path.name}, shape={img.shape}) -> {label} ({conf:.2f}%)")
        top3 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print("  Top-3 probabilities:", ", ".join(f"{k}: {v*100:.1f}%" for k, v in top3))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Facial Expression Recognition Desktop Application (PyTorch + OpenCV)"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "best_model.pth",
        help="Path to the trained PyTorch model checkpoint (default: checkpoints/best_model.pth).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference even when a CUDA GPU is available.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to a single image for non-interactive verification instead of live webcam.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=== Real-Time Facial Expression Recognition Application ===")
    print(f"Loading checkpoint : {args.checkpoint}")

    classifier = ExpressionClassifier(args.checkpoint, force_cpu=args.cpu)
    detector = FaceDetector()

    print(f"Model loaded       : {classifier.display_name} ({classifier.experiment_name})")
    print(f"Architecture       : {classifier.model_config}")
    print(f"Normalisation      : mean={classifier.norm_mean:.6f}, std={classifier.norm_std:.6f}")
    print(f"Compute device     : {classifier.device_description}")
    print(f"Face detector      : {detector.cascade_path.name}")

    if args.image is not None:
        run_single_image_mode(args.image, detector, classifier)
        return

    cap = open_webcam(args.camera)
    if not cap.isOpened():
        print(
            f"\n[ERROR] Could not open webcam at index {args.camera}.\n"
            "Troubleshooting tips:\n"
            "  1. Ensure no other application (Zoom, Teams, Camera) is using the webcam.\n"
            "  2. Check Windows Settings -> Privacy & security -> Camera permissions.\n"
            "  3. Try a different camera index: python application/app.py --camera 1"
        )
        sys.exit(1)

    window_title = "Facial Expression Recognition (Visible Expressions)"
    print("\nWebcam started successfully. Press 'q' or 'Esc' in the video window to exit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARNING] Failed to capture frame from webcam. Exiting...")
                break

            boxes = detector.detect(frame)
            for box in boxes:
                face_roi = detector.extract_roi(frame, box)
                if face_roi.size == 0:
                    continue
                label, conf_pct, _ = classifier.predict(face_roi)
                draw_face_overlay(frame, box, label, conf_pct)

            cv2.imshow(window_title, frame)

            # Exit if user presses 'q', 'Esc', or clicks the window close (X) button
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released and application closed cleanly.")


if __name__ == "__main__":
    main()
