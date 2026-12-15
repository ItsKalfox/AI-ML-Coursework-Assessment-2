"""Real-time Facial Expression Recognition Desktop Application (Python + OpenCV + PyTorch).

Usage (from repository root):
    python application/app.py
    python application/app.py --camera 0
    python application/app.py --image FER2013-Dataset/test/happy/PrivateTest_10077120.jpg

Note: Predictions classify visible facial expressions based on FER2013 visual patterns
and should not be interpreted as definitive assessments of internal emotional state.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

# Ensure repository root is on sys.path whether executed as `python application/app.py` or inside `application/`
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from application.src.realtime.face_detector import FaceDetector
from application.src.realtime.inference import ExpressionClassifier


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

    print("Pass --image <path> for offline single-image inference.")


if __name__ == "__main__":
    main()
