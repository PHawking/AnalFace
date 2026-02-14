"""MediaPipe FaceLandmarker wrapper for face detection and landmark extraction."""

import cv2
import numpy as np
import mediapipe as mp

import config

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class FaceDetector:
    """Detects faces and extracts 478 facial landmarks using MediaPipe FaceLandmarker."""

    def __init__(self):
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=config.FACE_LANDMARKER_MODEL),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=config.FACE_MESH_MAX_FACES,
            min_face_detection_confidence=config.FACE_MESH_MIN_DETECTION_CONFIDENCE,
            min_face_presence_confidence=config.FACE_MESH_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.FACE_MESH_MIN_TRACKING_CONFIDENCE,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def detect(self, frame):
        """Detect face and return landmarks and bounding box.

        Args:
            frame: BGR OpenCV frame.

        Returns:
            dict with keys:
                - 'landmarks': dict mapping landmark name to (x, y) pixel coords
                - 'all_landmarks': list of all 478 (x, y) pixel coords
                - 'bbox': (x, y, w, h) bounding box
                - 'face_crop': cropped face region (BGR)
            or None if no face detected.
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image and advance timestamp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._timestamp_ms += 33  # ~30fps
        results = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

        if not results.face_landmarks:
            return None

        face_lm = results.face_landmarks[0]

        # Convert normalized landmarks to pixel coordinates
        all_points = []
        for lm in face_lm:
            px = int(lm.x * w)
            py = int(lm.y * h)
            all_points.append((px, py))

        # Extract named landmarks
        named = {}
        for name, idx in config.LANDMARKS.items():
            if idx < len(all_points):
                named[name] = all_points[idx]

        # Compute bounding box from all landmarks
        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        # Add padding
        pad_x = int((x_max - x_min) * 0.15)
        pad_y = int((y_max - y_min) * 0.15)
        x1 = max(0, x_min - pad_x)
        y1 = max(0, y_min - pad_y)
        x2 = min(w, x_max + pad_x)
        y2 = min(h, y_max + pad_y)

        bbox = (x1, y1, x2 - x1, y2 - y1)
        face_crop = frame[y1:y2, x1:x2].copy()

        return {
            "landmarks": named,
            "all_landmarks": all_points,
            "bbox": bbox,
            "face_crop": face_crop,
        }

    def close(self):
        """Release MediaPipe resources."""
        self.landmarker.close()
