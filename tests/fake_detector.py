"""A fake detector for tests: no YOLO, no weights, no internet.

It reports every bright rectangle-like area of an image as a "car", so tests can paint a white
box on a black image and know exactly which answer is right.
"""

from typing import List

import numpy as np

from safeview360.detection.detector import Detection, Detector, check_frame

# Pixels brighter than this (0 to 255) belong to the fake object.
BRIGHT = 200


class FakeDetector(Detector):
    """Finds one "car": the smallest box around all bright pixels of the image."""

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Return one detection around the bright pixels, or an empty list if there are none."""
        check_frame(frame)
        rows, columns = np.nonzero(frame.max(axis=2) > BRIGHT)
        if len(rows) == 0:
            return []
        box = (
            float(columns.min()),
            float(rows.min()),
            float(columns.max() + 1),
            float(rows.max() + 1),
        )
        return [Detection(label="car", confidence=0.9, box_xyxy=box)]


def black_image(width: int = 160, height: int = 120) -> np.ndarray:
    """An image with nothing in it."""
    return np.zeros((height, width, 3), dtype=np.uint8)


def image_with_box(left: int, top: int, right: int, bottom: int) -> np.ndarray:
    """A black image with one white rectangle (the fake object)."""
    image = black_image()
    image[top:bottom, left:right] = 255
    return image
