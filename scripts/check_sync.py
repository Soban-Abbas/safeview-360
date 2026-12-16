"""Check that all camera folders have the same file names (timestamps) and report the gaps.

Reads file NAMES only (no image is opened), so it is fast even on the 4 GB laptop.
Needs the real dataset, so it is a script and not a unit test.

Usage (from the repo root):
    python scripts/check_sync.py --root data/avm_slam/data1 --config configs/avm_slam_data1.json

Exit code: 0 when all cameras are in sync, 1 when they are not.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from safeview360.core.config import load_json_config
from safeview360.io.image_sequence import index_camera_folders
from safeview360.io.image_sequence_config import parse_image_sequence_config
from safeview360.io.sync_check import DEFAULT_GAP_COUNT, build_sync_report, format_sync_report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options (dataset folder, config file, number of gaps to show).

    argv: the options as a list (None = the real command line). A list lets tests call it.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="JSON config with camera_folders")
    parser.add_argument(
        "--gaps", type=int, default=DEFAULT_GAP_COUNT, help="how many of the largest gaps to show"
    )
    args = parser.parse_args(argv)
    # 0 or a negative number would make the slice in biggest_gaps behave strangely.
    if args.gaps < 1:
        parser.error("--gaps must be 1 or more")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    """Build the sync report for the dataset folder and print it.

    Returns the exit code: 0 when all cameras are in sync, 1 when they are not.
    """
    args = parse_args(argv)
    config = parse_image_sequence_config(load_json_config(args.config))
    index = index_camera_folders(args.root, config)
    report = build_sync_report(index, config.name_to_ns_factor, args.gaps)

    print(f"Sync check of {args.root} (name_to_ns_factor = {config.name_to_ns_factor})")
    for line in format_sync_report(report):
        print(line)
    return 0 if report.in_sync else 1


if __name__ == "__main__":
    sys.exit(main())
