"""AnalFace - Facial Attractiveness Analyzer.

Real-time webcam-based facial analysis that detects a face, classifies gender,
analyzes symmetry and proportions, and displays a 1-10 attractiveness rating.

Controls:
    q - Quit
    l - Toggle landmark display
    s - Save screenshot
"""

import argparse
import sys
import threading
import cv2

import config
from model_downloader import ensure_all_models
from face_detector import FaceDetector
from gender_classifier import GenderClassifier
from symmetry_analyzer import SymmetryAnalyzer
from proportions_analyzer import ProportionsAnalyzer
from attractiveness_scorer import AttractivenessScorer
from rating_engine import RatingEngine
from overlay_renderer import OverlayRenderer


def _camera_backend():
    """Return the fastest camera backend for the current platform."""
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def open_camera(index):
    """Open a camera by index. Returns (cap, index) or (None, index)."""
    cap = cv2.VideoCapture(index, _camera_backend())
    if cap.isOpened():
        return cap, index
    cap.release()
    return None, index


def _probe_next_camera(current_index, result):
    """Probe for the next available camera (runs in a background thread).

    Writes into *result* dict: 'cap' (VideoCapture or None) and 'index'.
    """
    backend = _camera_backend()
    for offset in range(1, 10):
        next_index = (current_index + offset) % 10
        cap = cv2.VideoCapture(next_index, backend)
        if cap.isOpened():
            result["cap"] = cap
            result["index"] = next_index
            return
        cap.release()
    result["cap"] = None


def main():
    parser = argparse.ArgumentParser(description="AnalFace - Facial Attractiveness Analyzer")
    parser.add_argument("--camera", "-c", type=int, default=config.CAMERA_INDEX,
                        help="Camera index to use (default: 0)")
    args = parser.parse_args()

    print("=" * 50)
    print("  AnalFace - Facial Attractiveness Analyzer")
    print("=" * 50)
    print()

    # Download models on first run
    print("Checking models...")
    model_status = ensure_all_models()
    print()

    # Initialize components
    print("Initializing...")
    face_detector = FaceDetector()
    gender_classifier = GenderClassifier()
    symmetry_analyzer = SymmetryAnalyzer()
    proportions_analyzer = ProportionsAnalyzer()
    attractiveness_scorer = AttractivenessScorer()
    rating_engine = RatingEngine()
    overlay = OverlayRenderer()

    rating_engine.set_ml_available(attractiveness_scorer.available)

    # Open webcam
    camera_index = args.camera
    print(f"Opening camera {camera_index}...")
    cap, camera_index = open_camera(camera_index)
    if cap is None:
        print("Error: Could not open webcam.")
        sys.exit(1)

    print("\nControls: [h] Help  [q] Quit  [l] Landmarks  [s] Screenshot  [c] Switch camera")
    print("-" * 50)

    # Create resizable window so content scales when maximized
    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    # Set a reasonable default size
    cv2.resizeWindow(config.WINDOW_NAME, 960, 720)

    frames_since_face = 0
    camera_switch_thread = None
    camera_switch_result = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break

            # Mirror for natural interaction
            frame = cv2.flip(frame, 1)

            # Check for completed camera switch
            if camera_switch_thread and not camera_switch_thread.is_alive():
                if camera_switch_result.get("cap") is not None:
                    cap.release()
                    cap = camera_switch_result["cap"]
                    camera_index = camera_switch_result["index"]
                    print(f"Switched to camera {camera_index}")
                else:
                    print("No other cameras found.")
                camera_switch_thread = None
                camera_switch_result = None

            # 1. Face detection
            detection = face_detector.detect(frame)

            gender_result = None
            rating_result = None

            if detection is not None:
                frames_since_face = 0
                landmarks = detection["landmarks"]
                face_crop = detection["face_crop"]

                # 2. Gender classification
                gender_result = gender_classifier.classify(face_crop)
                gender = gender_result["gender"] if gender_result else "Female"

                # 3. Symmetry analysis
                symmetry_score = symmetry_analyzer.analyze(landmarks)

                # 4. Proportions analysis
                proportions_result = proportions_analyzer.analyze(landmarks, gender)
                proportions_score = proportions_result["score"] if proportions_result else None

                # 5. ML beauty prediction
                ml_score = attractiveness_scorer.predict(face_crop)

                # 6. Combined rating
                rating_result = rating_engine.compute(
                    symmetry_score, proportions_score, ml_score, gender
                )
            else:
                frames_since_face += 1
                # Reset classifiers after face is lost for a while
                if frames_since_face > 30:
                    gender_classifier.reset()
                    attractiveness_scorer.reset()
                    rating_engine.reset()
                    frames_since_face = 0

            # 7. Draw overlay
            overlay.render(frame, detection, gender_result, rating_result)
            if camera_switch_thread:
                overlay.render_status(frame, "Switching camera...")
            if overlay.show_help:
                overlay.render_help(frame)

            # Show frame
            cv2.imshow(config.WINDOW_NAME, frame)

            # Handle keyboard input and window close
            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("q"):
                break
            elif key == ord("h"):
                overlay.toggle_help()
            elif key == ord("l"):
                overlay.toggle_landmarks()
                print("Landmarks:", "ON" if overlay.show_landmarks else "OFF")
            elif key == ord("s"):
                overlay.save_screenshot(frame)
            elif key == ord("c"):
                if camera_switch_thread is None:
                    camera_switch_result = {}
                    camera_switch_thread = threading.Thread(
                        target=_probe_next_camera,
                        args=(camera_index, camera_switch_result),
                        daemon=True,
                    )
                    camera_switch_thread.start()

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_detector.close()
        print("Done.")


if __name__ == "__main__":
    main()
