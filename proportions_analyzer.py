"""Facial proportions analysis with gender-specific ideals."""

import math

import numpy as np

import config


def _dist(p1, p2):
    """Euclidean distance between two points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


class ProportionsAnalyzer:
    """Measures facial proportions and scores against gender-specific ideals."""

    def analyze(self, landmarks, gender="Female"):
        """Compute proportions score.

        Args:
            landmarks: dict mapping landmark names to (x, y) pixel coords.
            gender: "Male" or "Female" for gender-specific ideals.

        Returns:
            dict with 'score' (0.0-1.0) and 'ratios' (dict of measured ratios),
            or None if insufficient landmarks.
        """
        if not landmarks:
            return None

        ratios = self._measure_ratios(landmarks)
        if not ratios:
            return None

        score = self._score_ratios(ratios, gender)
        return {"score": score, "ratios": ratios}

    def _measure_ratios(self, lm):
        """Measure facial ratios from landmarks."""
        ratios = {}

        # Face dimensions
        face_height = self._safe_dist(lm, "forehead_top", "chin")
        face_width = self._face_width(lm)
        if face_height and face_width and face_height > 0:
            ratios["face_width_to_height"] = face_width / face_height

        # Jaw to cheekbone width
        jaw_width = self._safe_dist(lm, "left_jaw", "right_jaw")
        cheekbone_width = self._safe_dist(lm, "left_cheekbone", "right_cheekbone")
        if jaw_width and cheekbone_width and cheekbone_width > 0:
            ratios["jaw_to_cheekbone"] = jaw_width / cheekbone_width

        # Eye width relative to face
        left_eye_w = self._safe_dist(lm, "left_eye_inner", "left_eye_outer")
        right_eye_w = self._safe_dist(lm, "right_eye_inner", "right_eye_outer")
        if left_eye_w and right_eye_w and face_width and face_width > 0:
            avg_eye_w = (left_eye_w + right_eye_w) / 2
            ratios["eye_width_to_face"] = avg_eye_w / face_width

        # Inter-eye distance to eye width
        inter_eye = self._safe_dist(lm, "left_eye_inner", "right_eye_inner")
        if inter_eye and left_eye_w and right_eye_w:
            avg_eye = (left_eye_w + right_eye_w) / 2
            if avg_eye > 0:
                ratios["inter_eye_to_eye_width"] = inter_eye / avg_eye

        # Nose width to inter-eye distance
        nose_width = self._safe_dist(lm, "nose_left", "nose_right")
        if nose_width and inter_eye and inter_eye > 0:
            ratios["nose_width_to_inter_eye"] = nose_width / inter_eye

        # Lip ratio (upper lip / total lip height)
        if all(k in lm for k in ("upper_lip_top", "upper_lip_bottom", "lower_lip_bottom")):
            upper_lip = abs(lm["upper_lip_top"][1] - lm["upper_lip_bottom"][1])
            total_lip = abs(lm["upper_lip_top"][1] - lm["lower_lip_bottom"][1])
            if total_lip > 0:
                ratios["lip_ratio"] = upper_lip / total_lip

        # Facial thirds
        if face_height and face_height > 0:
            if "forehead_top" in lm and "left_brow_top" in lm and "right_brow_top" in lm:
                brow_y = (lm["left_brow_top"][1] + lm["right_brow_top"][1]) / 2
                upper = abs(brow_y - lm["forehead_top"][1])
                ratios["upper_third"] = upper / face_height

            if "nose_bottom" in lm:
                if "left_brow_top" in lm and "right_brow_top" in lm:
                    brow_y = (lm["left_brow_top"][1] + lm["right_brow_top"][1]) / 2
                    middle = abs(lm["nose_bottom"][1] - brow_y)
                    ratios["middle_third"] = middle / face_height

                if "chin" in lm:
                    lower = abs(lm["chin"][1] - lm["nose_bottom"][1])
                    ratios["lower_third"] = lower / face_height

        # Mouth width to face width
        mouth_width = self._safe_dist(lm, "mouth_left", "mouth_right")
        if mouth_width and face_width and face_width > 0:
            ratios["mouth_to_face_width"] = mouth_width / face_width

        return ratios

    def _score_ratios(self, ratios, gender):
        """Score measured ratios against gender-specific ideals."""
        total_score = 0.0
        count = 0

        for ratio_name, measured in ratios.items():
            if ratio_name not in config.PROPORTION_IDEALS:
                continue

            ideals = config.PROPORTION_IDEALS[ratio_name]
            if gender not in ideals:
                continue

            ideal, tolerance = ideals[gender]

            # Score: 1.0 when measured == ideal, decreasing with deviation
            deviation = abs(measured - ideal)
            if tolerance > 0:
                # Gaussian-like scoring
                ratio_score = math.exp(-0.5 * (deviation / tolerance) ** 2)
            else:
                ratio_score = 1.0 if deviation == 0 else 0.0

            total_score += ratio_score
            count += 1

        if count == 0:
            return None

        return total_score / count

    def _safe_dist(self, lm, name1, name2):
        """Compute distance between two named landmarks, or None."""
        if name1 in lm and name2 in lm:
            return _dist(lm[name1], lm[name2])
        return None

    def _face_width(self, lm):
        """Estimate face width from available landmarks."""
        pairs = [
            ("left_cheek", "right_cheek"),
            ("left_cheekbone", "right_cheekbone"),
            ("left_temple", "right_temple"),
        ]
        widths = [self._safe_dist(lm, a, b) for a, b in pairs]
        widths = [w for w in widths if w is not None]
        return np.mean(widths) if widths else None
