"""Run the object detector on raw camera frames, draw the boxes and report the time per frame.

For each frame index and camera it writes one JPEG with the boxes, to a folder OUTSIDE the repo,
because dataset images must never be committed. Needs real data and the real model, so it is a
script and not a unit test. One camera at a time, so it also runs on the 4 GB laptop.

Install once: pip install -e ".[detection]". The weights are downloaded on the first run.

Usage (from the repo root):
    python scripts/show_detections.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --index 700 790
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import List, Optional, Sequence

import cv2
import numpy as np
from show_ground_points import is_inside_repo, save_image

from safeview360.detection.detector import Detection, Detector
from safeview360.detection.detector_config import load_detector_config
from safeview360.detection.yolo_detector import YoloDetector
from safeview360.io.image_sequence import ImageSequenceSource

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DETECTION_CONFIG = REPO_ROOT / "configs" / "detection.json"
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_detections"

# Look of the boxes: colour (B, G, R), line width in pixels, text size.
BOX_COLOUR = (0, 255, 0)
BOX_THICKNESS_PX = 2
TEXT_SCALE = 0.7
# Lowest text position (pixels from the top), so a box at the top edge keeps its label visible.
TEXT_MIN_Y_PX = 20


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="image sequence config (JSON)")
    parser.add_argument(
        "--detection-config", default=str(DEFAULT_DETECTION_CONFIG), help="detector config (JSON)"
    )
    parser.add_argument("--index", type=int, nargs="+", default=[700], help="frame index(es)")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args(argv)


def draw_detections(image: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Return a copy of the raw image with a box, class name and confidence per detection."""
    result = image.copy()
    for detection in detections:
        left, top, right, bottom = (int(round(value)) for value in detection.box_xyxy)
        cv2.rectangle(result, (left, top), (right, bottom), BOX_COLOUR, BOX_THICKNESS_PX)
        text = f"{detection.label} {detection.confidence:.2f}"
        position = (left, max(top - BOX_THICKNESS_PX * 2, TEXT_MIN_Y_PX))
        cv2.putText(
            result, text, position, cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, BOX_COLOUR,
            BOX_THICKNESS_PX,
        )
    return result


def main(argv: Optional[List[str]] = None, detector: Optional[Detector] = None) -> int:
    """Detect, draw, save and time. `detector` is only given by tests (a fake one)."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    if detector is None:
        detector = YoloDetector(load_detector_config(args.detection_config))
    out_dir.mkdir(parents=True, exist_ok=True)

    source = ImageSequenceSource.from_config_file(args.root, args.config)
    times_ms = []
    warmed_up = False
    for index in args.index:
        for camera_id, frame in source.frame_set_at(index).frames.items():
            if not warmed_up:
                # The first call also prepares the model, so it is slower and not counted.
                detector.detect(frame)
                warmed_up = True
            start = time.perf_counter()
            detections = detector.detect(frame)
            times_ms.append((time.perf_counter() - start) * 1000)
            path = out_dir / f"detections_{camera_id.value}_{index}.jpg"
            save_image(path, draw_detections(frame, detections))
            found = ", ".join(f"{d.label} {d.confidence:.2f}" for d in detections) or "nothing"
            print(f"{index} {camera_id.value:<6} {times_ms[-1]:6.0f} ms  {found}")
    source.close()
    print(
        f"Time per frame: median {median(times_ms):.0f} ms, "
        f"min {min(times_ms):.0f}, max {max(times_ms):.0f} ({len(times_ms)} frames)"
    )
    print(f"Images: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
