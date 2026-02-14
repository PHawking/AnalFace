"""Facial symmetry analysis using landmark pairs."""

import numpy as np

import config


class SymmetryAnalyzer:
    """Measures facial symmetry by comparing left/right landmark pairs."""

    def analyze(self, landmarks):
        """Compute symmetry score from facial landmarks.

        Args:
            landmarks: dict mapping landmark names to (x, y) pixel coords.

        Returns:
            float from 0.0 (asymmetric) to 1.0 (perfect symmetry),
            or None if insufficient landmarks.
        """
        if not landmarks:
            return None

        # Find the vertical midline using nose bridge and chin
        midline_points = []
        for name in ("nose_bridge", "nose_tip", "chin", "forehead_top"):
            if name in landmarks:
                midline_points.append(landmarks[name])

        if len(midline_points) < 2:
            return None

        # Midline x-coordinate (average of midline points)
        midline_x = np.mean([p[0] for p in midline_points])

        # Compute face width for normalization
        face_width = self._get_face_width(landmarks)
        if face_width < 1:
            return None

        total_weight = 0.0
        weighted_score = 0.0

        for left_name, right_name in config.SYMMETRY_PAIRS:
            if left_name not in landmarks or right_name not in landmarks:
                continue

            left_pt = landmarks[left_name]
            right_pt = landmarks[right_name]
            weight = config.SYMMETRY_WEIGHTS.get((left_name, right_name), 1.0)

            # Horizontal distance symmetry: compare distances from midline
            left_dist = abs(left_pt[0] - midline_x)
            right_dist = abs(right_pt[0] - midline_x)

            if max(left_dist, right_dist) > 0:
                h_symmetry = 1.0 - abs(left_dist - right_dist) / face_width
            else:
                h_symmetry = 1.0

            # Vertical alignment: compare y-coordinates
            v_diff = abs(left_pt[1] - right_pt[1]) / face_width
            v_symmetry = 1.0 - min(v_diff * 4.0, 1.0)  # Scale up small differences

            # Combined pair score
            pair_score = 0.6 * h_symmetry + 0.4 * v_symmetry
            pair_score = max(0.0, min(1.0, pair_score))

            weighted_score += pair_score * weight
            total_weight += weight

        if total_weight == 0:
            return None

        raw_score = weighted_score / total_weight

        # Apply slight curve to make scores more discriminating
        # Most faces are fairly symmetric, so we want to spread the 0.8-1.0 range
        score = self._apply_curve(raw_score)

        return max(0.0, min(1.0, score))

    def _get_face_width(self, landmarks):
        """Estimate face width from landmarks."""
        width_pairs = [
            ("left_cheek", "right_cheek"),
            ("left_temple", "right_temple"),
            ("left_cheekbone", "right_cheekbone"),
        ]
        widths = []
        for left, right in width_pairs:
            if left in landmarks and right in landmarks:
                w = abs(landmarks[left][0] - landmarks[right][0])
                widths.append(w)

        return np.mean(widths) if widths else 0

    def _apply_curve(self, score):
        """Apply curve to spread out the typical 0.7-1.0 range."""
        # Remap: 0.7 -> 0.3, 0.85 -> 0.65, 0.95 -> 0.9, 1.0 -> 1.0
        if score >= 0.7:
            return 0.3 + (score - 0.7) / 0.3 * 0.7
        else:
            return score * 0.3 / 0.7
