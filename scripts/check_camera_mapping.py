"""Save one frame per camera folder so a human can check which camera is front/back/left/right.

Needs the real dataset, so it is a script and not a unit test. Output goes to a temporary
folder OUTSIDE the git repo (dataset images must never be committed).

Usage (from the repo root):
    python scripts/check_camera_mapping.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json

Then open the printed folder. Each file is named <folder>_config_says_<camera>.jpg.
If a picture does not match its name, fix "camera_folders" in the config.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2

from safeview360.core.config import load_json_config
from safeview360.io.image_sequence import ImageSequenceSource
from safeview360.io.image_sequence_config import parse_image_sequence_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_camera_check"


def parse_args() -> argparse.Namespace:
    """Read the command-line options (dataset folder, config file, output folder)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="JSON config with camera_folders")
    parser.add_argument(
        "--out", default=str(DEFAULT_OUT_DIR), help="output folder (must be outside the repo)"
    )
    return parser.parse_args()


def is_inside_repo(path: Path) -> bool:
    """Return True if `path` is inside this git repo.

    Why: images from the dataset must never end up where git could commit them.
    """
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except ValueError:
        return False


def main() -> int:
    """Save the first complete frame of every camera and print where they are."""
    args = parse_args()
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write inside the repo: {out_dir.resolve()}. Choose a folder outside.")
        return 1

    config = parse_image_sequence_config(load_json_config(args.config))
    folder_of_camera = {camera: folder for folder, camera in config.camera_folders.items()}

    source = ImageSequenceSource(args.root, config)
    frame_set = next(source.frames())  # reads only the first FrameSet
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Frame file name number: {frame_set.timestamp_ns // config.name_to_ns_factor}")
    for camera, image in frame_set.frames.items():
        folder = folder_of_camera[camera]
        out_path = out_dir / f"{folder}_config_says_{camera.value}.jpg"
        # imencode + tofile instead of imwrite: works with non-English Windows paths.
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            print(f"Could not encode the image of {folder}")
            return 1
        encoded.tofile(str(out_path))
        print(f"{folder:>10} -> config says {camera.value:<5} saved: {out_path}")

    if source.missing_names:
        print(f"Note: {len(source.missing_names)} file names are missing in some cameras.")
    print(f"\nOpen this folder and check each picture: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
