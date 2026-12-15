"""Real-time Facial Expression Recognition Desktop Application (Python + OpenCV + PyTorch).

Usage (from repository root):
    python application/app.py
    python application/app.py --camera 0
    python application/app.py --image FER2013-Dataset/test/happy/PrivateTest_10077120.jpg

Controls while live window is open:
    q / Esc : Exit application cleanly
    m       : Toggle horizontal mirror (selfie view)
    s       : Toggle temporal probability smoothing (reduces frame-to-frame flicker)
    b       : Toggle 7-class probability bar panel

Note: Predictions classify visible facial expressions based on FER2013 visual patterns
and should not be interpreted as definitive assessments of internal emotional state.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

# Ensure repository root is on sys.path whether executed as `python application/app.py` or inside `application/`
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from application.src.data.preprocessing import CLASS_NAMES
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


def draw_probability_panel(frame: np.ndarray, probs: Optional[Dict[str, float]]) -> None:
    """Render a semi-transparent 7-class probability bar panel in the top-right corner."""
    panel_w = 240
    panel_h = 205
    h, w = frame.shape[:2]
    x1 = max(10, w - panel_w - 12)
    y1 = 12
    x2 = min(w - 12, x1 + panel_w)
    y2 = min(h - 12, y1 + panel_h)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 24), cv2.FILLED)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 100), 1)

    cv2.putText(
        frame,
        "Visible Expression Scores",
        (x1 + 10, y1 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    bar_x = x1 + 88
    max_bar_w = max(40, (x2 - bar_x) - 48)
    for idx, cname in enumerate(CLASS_NAMES):
        row_y = y1 + 45 + idx * 23
        p = probs.get(cname, 0.0) if probs is not None else 0.0
        color = EXPRESSION_COLORS.get(cname, (200, 200, 200))

        cv2.putText(
            frame,
            cname,
            (x1 + 10, row_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(frame, (bar_x, row_y - 8), (bar_x + max_bar_w, row_y + 5), (55, 55, 62), cv2.FILLED)
        fill_w = int(round(max_bar_w * np.clip(p, 0.0, 1.0)))
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, row_y - 8), (bar_x + fill_w, row_y + 5), color, cv2.FILLED)
        cv2.putText(
            frame,
            f"{p * 100:4.0f}%",
            (bar_x + max_bar_w + 6, row_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )


def draw_hud(
    frame: np.ndarray,
    device_desc: str,
    fps: float,
    num_faces: int,
    smoothing_enabled: bool,
) -> None:
    """Draw top-left status HUD, no-face indicator, and bottom scope/controls footer."""
    h, w = frame.shape[:2]

    # Top-left status bar
    hud_lines = [
        f"Device: {device_desc} | FPS: {fps:.1f}",
        f"Faces detected: {num_faces} | Smoothing: {'ON' if smoothing_enabled else 'OFF'}",
    ]
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (365, 62), (20, 20, 24), cv2.FILLED)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    for idx, line in enumerate(hud_lines):
        cv2.putText(
            frame,
            line,
            (18, 30 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    # Clear "No face detected" indicator when no faces are visible
    if num_faces == 0:
        msg = "No face detected - centre your face in good lighting"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        cx = max(12, (w - tw) // 2)
        cy = max(95, h - 55)
        cv2.rectangle(frame, (cx - 10, cy - th - 10), (cx + tw + 10, cy + 10), (30, 30, 180), cv2.FILLED)
        cv2.putText(frame, msg, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    # Bottom footer with disclaimer & keyboard shortcuts
    footer = "Visible facial expression classification only | [q/Esc] Quit  [m] Mirror  [s] Smooth  [b] Bars"
    overlay_b = frame.copy()
    cv2.rectangle(overlay_b, (0, h - 28), (w, h), (18, 18, 22), cv2.FILLED)
    cv2.addWeighted(overlay_b, 0.78, frame, 0.22, 0, frame)
    cv2.putText(
        frame,
        footer,
        (10, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (215, 215, 215),
        1,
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
        "--no-mirror",
        action="store_true",
        help="Disable horizontal selfie-mirroring of the webcam feed.",
    )
    parser.add_argument(
        "--smooth",
        action="store_true",
        help="Enable exponential moving average smoothing on primary face probabilities at startup.",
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
    mirror_view = not args.no_mirror
    smoothing_enabled = bool(args.smooth)
    show_bars = True
    ema_alpha = 0.35
    smoothed_probs: Optional[Dict[str, float]] = None

    print("\nWebcam started successfully. Press 'q' or 'Esc' in the video window to exit.")

    prev_time = time.perf_counter()
    fps_smooth = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARNING] Failed to capture frame from webcam. Exiting...")
                break

            if mirror_view:
                frame = cv2.flip(frame, 1)

            boxes = detector.detect(frame)
            primary_probs: Optional[Dict[str, float]] = None

            for idx, box in enumerate(boxes):
                face_roi = detector.extract_roi(frame, box, padding_ratio=0.04)
                if face_roi.size == 0:
                    continue

                label, conf_pct, probs = classifier.predict(face_roi)

                # Apply optional EMA smoothing to primary (largest) face to reduce visual flicker
                if idx == 0:
                    if smoothing_enabled:
                        if smoothed_probs is None:
                            smoothed_probs = dict(probs)
                        else:
                            for cname in CLASS_NAMES:
                                smoothed_probs[cname] = (
                                    ema_alpha * probs[cname] + (1.0 - ema_alpha) * smoothed_probs[cname]
                                )
                        label = max(smoothed_probs, key=smoothed_probs.get)
                        conf_pct = smoothed_probs[label] * 100.0
                        primary_probs = smoothed_probs
                    else:
                        smoothed_probs = None
                        primary_probs = probs

                draw_face_overlay(frame, box, label, conf_pct)

            if len(boxes) == 0:
                smoothed_probs = None

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            inst_fps = 1.0 / dt
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.15 * inst_fps + 0.85 * fps_smooth)

            draw_hud(frame, classifier.device_description, fps_smooth, len(boxes), smoothing_enabled)
            if show_bars:
                draw_probability_panel(frame, primary_probs)

            cv2.imshow(window_title, frame)

            # Exit if user presses 'q', 'Esc', or clicks the window close (X) button
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                mirror_view = not mirror_view
            elif key in (ord("s"), ord("S")):
                smoothing_enabled = not smoothing_enabled
                smoothed_probs = None
            elif key in (ord("b"), ord("B")):
                show_bars = not show_bars

            if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released and application closed cleanly.")


if __name__ == "__main__":
    main()
