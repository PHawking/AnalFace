"""Gender classification using OpenCV DNN with pre-trained Caffe model."""

import os
from collections import deque

import cv2
import numpy as np

import config


class GenderClassifier:
    """Classifies gender from face crops with rolling vote smoothing."""

    def __init__(self):
        self.net = None
        self.available = False
        self._vote_history = deque(maxlen=config.GENDER_VOTE_WINDOW)
        self._current_gender = None
        self._current_confidence = 0.0
        self._load_model()

    def _load_model(self):
        """Load the Caffe gender model."""
        if not os.path.exists(config.GENDER_PROTO) or not os.path.exists(config.GENDER_MODEL):
            print("Gender model files not found. Gender classification disabled.")
            return

        try:
            self.net = cv2.dnn.readNet(config.GENDER_PROTO, config.GENDER_MODEL)
            self.available = True
            print("Gender classification model loaded.")
        except Exception as e:
            print(f"Failed to load gender model: {e}")

    def classify(self, face_crop):
        """Classify gender from a face crop.

        Args:
            face_crop: BGR face image.

        Returns:
            dict with 'gender' ("Male"/"Female") and 'confidence' (0-1),
            or None if unavailable.
        """
        if not self.available or face_crop is None or face_crop.size == 0:
            return None

        try:
            blob = cv2.dnn.blobFromImage(
                face_crop,
                1.0,
                config.GENDER_INPUT_SIZE,
                config.GENDER_MEAN_VALUES,
                swapRB=False,
            )
            self.net.setInput(blob)
            preds = self.net.forward()

            gender_idx = preds[0].argmax()
            confidence = float(preds[0][gender_idx])
            gender = config.GENDER_LABELS[gender_idx]

            # Add to rolling vote
            self._vote_history.append(gender)

            # Count votes
            male_votes = sum(1 for v in self._vote_history if v == "Male")
            female_votes = len(self._vote_history) - male_votes

            if male_votes > female_votes:
                self._current_gender = "Male"
                self._current_confidence = male_votes / len(self._vote_history)
            else:
                self._current_gender = "Female"
                self._current_confidence = female_votes / len(self._vote_history)

            return {
                "gender": self._current_gender,
                "confidence": self._current_confidence,
            }

        except Exception as e:
            print(f"Gender classification error: {e}")
            return None

    def reset(self):
        """Clear vote history (e.g., when face is lost)."""
        self._vote_history.clear()
        self._current_gender = None
        self._current_confidence = 0.0
