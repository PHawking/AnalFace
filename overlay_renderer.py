"""Draws analysis results onto the OpenCV frame."""

import cv2
import numpy as np


def _color_for_score(score):
    """Return BGR color based on score (1-10)."""
    if score >= 8.0:
        return (0, 220, 0)       # Green
    elif score >= 5.0:
        return (0, 220, 220)     # Yellow
    else:
        return (0, 140, 255)     # Orange


def _draw_text_with_bg(frame, text, pos, font_scale=0.6, color=(255, 255, 255),
                       bg_color=(0, 0, 0), thickness=1, padding=4):
    """Draw text with a background rectangle for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(
        frame,
        (x - padding, y - th - padding),
        (x + tw + padding, y + baseline + padding),
        bg_color,
        -1,
    )
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


class OverlayRenderer:
    """Renders analysis results onto the video frame."""

    def __init__(self):
        self.show_landmarks = False
        self.show_help = False

    def toggle_landmarks(self):
        """Toggle landmark point display."""
        self.show_landmarks = not self.show_landmarks

    def toggle_help(self):
        """Toggle help screen display."""
        self.show_help = not self.show_help

    def render(self, frame, detection, gender_result, rating_result):
        """Draw all overlays onto the frame.

        Args:
            frame: BGR OpenCV frame (modified in-place).
            detection: dict from FaceDetector.detect() or None.
            gender_result: dict with 'gender' and 'confidence' or None.
            rating_result: dict from RatingEngine.compute() or None.
        """
        h, w = frame.shape[:2]

        if detection is None:
            _draw_text_with_bg(
                frame, "No face detected", (w // 2 - 100, h // 2),
                font_scale=0.8, color=(100, 100, 255),
            )
            return frame

        bbox = detection["bbox"]
        bx, by, bw, bh = bbox

        # Draw bounding box
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)

        # Draw landmarks
        if self.show_landmarks and detection.get("all_landmarks"):
            for px, py in detection["all_landmarks"]:
                cv2.circle(frame, (px, py), 1, (0, 255, 0), -1)

        # --- Top HUD panel ---
        self._draw_top_panel(frame, gender_result, rating_result)

        return frame

    def _draw_top_panel(self, frame, gender_result, rating_result):
        """Draw score, gender, and component bars in a top panel."""
        h, w = frame.shape[:2]
        panel_height = 90

        # Semi-transparent dark background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_height), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Gender label - top left
        if gender_result:
            gender_text = f"{gender_result['gender']} ({gender_result['confidence']:.0%})"
            _draw_text_with_bg(
                frame, gender_text, (10, 25),
                font_scale=0.6, color=(255, 255, 255), bg_color=(80, 80, 80),
            )

        if not rating_result:
            return

        rating = rating_result["rating"]
        color = _color_for_score(rating)

        # Main score - large, top left area
        score_text = f"Score: {rating:.1f}/10"
        _draw_text_with_bg(
            frame, score_text, (10, 65),
            font_scale=1.1, color=color, bg_color=(20, 20, 20), thickness=2, padding=6,
        )

        # Component bars - right side of top panel
        self._draw_component_bars(frame, rating_result, w)

    def _draw_component_bars(self, frame, rating_result, frame_width):
        """Draw component score bars in the top-right area."""
        bar_height = 14
        bar_max_width = 100

        components = []
        if rating_result.get("symmetry") is not None:
            components.append(("Sym", rating_result["symmetry"]))
        if rating_result.get("proportions") is not None:
            components.append(("Prop", rating_result["proportions"]))
        if rating_result.get("ml_beauty") is not None:
            components.append(("ML", rating_result["ml_beauty"]))

        if not components:
            return

        # Position from right side
        x_start = frame_width - bar_max_width - 110
        y = 12

        for i, (label, score) in enumerate(components):
            row_y = y + i * 25

            # Label and value
            cv2.putText(
                frame, f"{label}: {score:.2f}", (x_start, row_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
            )

            # Bar background
            bar_x = x_start + 80
            cv2.rectangle(
                frame, (bar_x, row_y - 10), (bar_x + bar_max_width, row_y - 10 + bar_height),
                (60, 60, 60), -1,
            )

            # Bar fill
            fill_width = int(score * bar_max_width)
            bar_color = _color_for_score(score * 10)
            cv2.rectangle(
                frame, (bar_x, row_y - 10), (bar_x + fill_width, row_y - 10 + bar_height),
                bar_color, -1,
            )

            # Bar border
            cv2.rectangle(
                frame, (bar_x, row_y - 10), (bar_x + bar_max_width, row_y - 10 + bar_height),
                (100, 100, 100), 1,
            )

    def render_help(self, frame):
        """Draw a help overlay listing all keyboard controls."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        lines = [
            ("H", "Toggle this help screen"),
            ("Q", "Quit application"),
            ("L", "Toggle landmark points"),
            ("S", "Save screenshot"),
            ("C", "Switch camera"),
        ]

        line_height = 32
        title_height = 40
        pad = 20
        box_h = title_height + len(lines) * line_height + pad * 2
        box_w = 340

        x0 = (w - box_w) // 2
        y0 = (h - box_h) // 2

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (30, 30, 30), -1)
        cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (120, 120, 120), 2)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # Title
        cv2.putText(frame, "AnalFace Controls", (x0 + 60, y0 + pad + 22),
                     font, 0.75, (0, 220, 220), 2, cv2.LINE_AA)

        # Key lines
        for i, (key, desc) in enumerate(lines):
            row_y = y0 + title_height + pad + i * line_height + 20
            cv2.putText(frame, f"[{key}]", (x0 + pad, row_y),
                         font, 0.6, (100, 255, 100), 1, cv2.LINE_AA)
            cv2.putText(frame, desc, (x0 + pad + 50, row_y),
                         font, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    def render_status(self, frame, message):
        """Draw a status message at the bottom center of the frame."""
        h, w = frame.shape[:2]
        _draw_text_with_bg(
            frame, message, (w // 2 - 100, h - 30),
            font_scale=0.7, color=(0, 220, 220), bg_color=(40, 40, 40), padding=8,
        )

    def save_screenshot(self, frame):
        """Save current frame as screenshot."""
        import time
        filename = f"screenshot_{int(time.time())}.png"
        cv2.imwrite(filename, frame)
        print(f"Screenshot saved: {filename}")
        return filename
