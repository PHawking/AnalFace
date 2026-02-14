"""Combines symmetry, proportions, and ML scores into a final 1-10 rating."""

import math
from collections import deque

import config


class RatingEngine:
    """Computes smoothed, gender-weighted attractiveness rating."""

    def __init__(self):
        self._history = deque(maxlen=config.RATING_SMOOTHING_WINDOW)
        self._has_ml = False

    def set_ml_available(self, available):
        """Set whether the ML beauty model is available."""
        self._has_ml = available

    def compute(self, symmetry_score, proportions_score, ml_score, gender="Female"):
        """Compute final 1-10 rating.

        Args:
            symmetry_score: 0.0-1.0 or None.
            proportions_score: 0.0-1.0 or None.
            ml_score: 0.0-1.0 or None.
            gender: "Male" or "Female".

        Returns:
            dict with 'rating' (1-10), 'raw' (unsmoothed), and component scores.
        """
        # Pick weights based on ML availability
        if self._has_ml and ml_score is not None:
            weights_map = config.RATING_WEIGHTS
        else:
            weights_map = config.RATING_WEIGHTS_NO_ML

        w_sym, w_prop, w_ml = weights_map.get(gender, weights_map["Female"])

        # Build weighted sum with available scores
        total_weight = 0.0
        weighted_sum = 0.0

        if symmetry_score is not None:
            weighted_sum += symmetry_score * w_sym
            total_weight += w_sym

        if proportions_score is not None:
            weighted_sum += proportions_score * w_prop
            total_weight += w_prop

        if ml_score is not None and w_ml > 0:
            weighted_sum += ml_score * w_ml
            total_weight += w_ml

        if total_weight == 0:
            return None

        combined = weighted_sum / total_weight  # 0.0 to 1.0

        # Map through S-curve to 1-10 scale
        raw_rating = self._s_curve_map(combined)

        # Smooth over recent frames
        self._history.append(raw_rating)
        smoothed = sum(self._history) / len(self._history)

        # Round to 1 decimal
        smoothed = round(smoothed, 1)

        return {
            "rating": smoothed,
            "raw": round(raw_rating, 1),
            "symmetry": symmetry_score,
            "proportions": proportions_score,
            "ml_beauty": ml_score,
            "combined_raw": round(combined, 3),
        }

    def _s_curve_map(self, x):
        """Map 0-1 combined score to 1-10 using sigmoid curve.

        This spreads out the middle range where most scores fall,
        making differences more visible.
        """
        # Shift and scale sigmoid: center at 0.5, spread factor 8
        sigmoid = 1.0 / (1.0 + math.exp(-8.0 * (x - 0.5)))
        # Map sigmoid [0,1] to rating [1,10]
        return 1.0 + sigmoid * 9.0

    def reset(self):
        """Clear smoothing history."""
        self._history.clear()
