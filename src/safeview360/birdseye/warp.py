"""Ground warp: put one RAW camera image onto the bird's-eye canvas (task C1).

For every canvas pixel we know its ground point (canvas.py). GroundProjector tells which raw
pixel of a camera sees that ground point. Storing that answer for every canvas pixel gives a
lookup table ("maps"), built ONCE per camera; each frame is then one fast cv2.remap.
Canvas pixels the camera cannot see (behind it, outside its image, beyond its lens limit)
stay empty (black) and are marked False in `valid`, so the stitch (task C2) knows which
camera can fill which pixel.

Why straight from the raw image (no undistort step first): the image is sampled only once
(sharper), and a fisheye sees the ground beside the car at 90 degrees or more off-axis,
which a straight-line (undistorted) image cannot show.

Limits: the ground is flat (Z = 0) and the car body is not modelled. Things that stick up
(people, pillars, the car itself) are smeared outward, and ground under or behind the car
body still gets pixels (showing the body).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.calibration.model import CalibrationFile
from safeview360.core.types import CameraId
from safeview360.geometry.ground_projection import GroundProjector

# Ground points sent to GroundProjector at once while building the maps. Splitting a big
# canvas into batches keeps the memory peak small on the 4 GB laptop (each point needs a
# few float64 rows on the way); the result is the same.
POINTS_PER_BATCH = 250_000

# Map value for canvas pixels the camera cannot see. Any number far outside the image works;
# the pixel is set to 0 afterwards anyway, using `valid`.
OUTSIDE_MAP_VALUE = -1000.0


@dataclass(frozen=True)
class GroundWarpMaps:
    """Lookup table that puts one camera's raw image onto the bird's-eye canvas.

    - camera_id: which camera these maps belong to.
    - map_x, map_y: float32 arrays (canvas height, canvas width). Canvas pixel (u, v) takes
      its colour from raw pixel (map_x[v, u], map_y[v, u]).
    - valid: bool array (canvas height, canvas width); True where this camera sees the ground.
    - input_size: (width, height) the raw image must have (the calibration image_size).
    - canvas_size: (width, height) of the bird's-eye canvas.

    Why a class: the maps, the mask and the sizes always belong together.
    """

    camera_id: CameraId
    map_x: np.ndarray
    map_y: np.ndarray
    valid: np.ndarray
    input_size: Tuple[int, int]
    canvas_size: Tuple[int, int]


def build_ground_warp_maps(
    calibration: CalibrationFile, canvas: BirdseyeCanvas
) -> Dict[CameraId, GroundWarpMaps]:
    """Build the ground warp maps of every camera in the calibration (once per run).

    Inputs: calibration (lens and pose of each camera), canvas (scale and ground range).
    Output: dict CameraId -> GroundWarpMaps, one entry per camera of the calibration.
    Why all cameras at once: the canvas ground grid and the GroundProjector are shared.
    """
    projector = GroundProjector(calibration)
    X, Y = canvas.pixel_centres_to_ground()
    ground = np.stack([X.ravel(), Y.ravel()], axis=1)
    all_maps = {}
    for camera_id, camera in calibration.cameras.items():
        image_size = (int(camera.image_size[0]), int(camera.image_size[1]))
        pixels = _ground_to_pixels_in_batches(projector, camera_id, ground)
        all_maps[camera_id] = _maps_from_pixels(camera_id, pixels, image_size, canvas.size)
    return all_maps


def warp_to_canvas(image: np.ndarray, maps: GroundWarpMaps) -> np.ndarray:
    """Warp one raw camera image onto the bird's-eye canvas.

    Inputs: image = raw frame (height, width) or (height, width, channels) of maps.camera_id;
    maps = from build_ground_warp_maps.
    Output: canvas image (canvas height, canvas width[, channels]), same dtype as the input.
    Pixels this camera cannot see are 0 (black); maps.valid tells which ones.

    Why BORDER_REPLICATE and then zeroing: pixels on the outer half-pixel edge of the image are
    valid but their interpolation reaches past the edge; replicating avoids a dark fringe.
    The pixels that are not valid are then set to 0 explicitly.
    Why the size check: K only fits the calibrated image size (a resized frame from --dev
    mode would give a silently wrong picture).
    """
    height, width = image.shape[:2]
    if (width, height) != tuple(maps.input_size):
        raise ValueError(
            f'Image size {(width, height)} of camera "{maps.camera_id.value}" does not match '
            f"the calibration image_size {tuple(maps.input_size)}"
        )
    warped = cv2.remap(
        image,
        maps.map_x,
        maps.map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped[~maps.valid] = 0
    return warped


def _ground_to_pixels_in_batches(
    projector: GroundProjector, camera_id: CameraId, ground: np.ndarray
) -> np.ndarray:
    """GroundProjector.ground_to_pixels over many points, in batches (see POINTS_PER_BATCH)."""
    pixels = np.empty_like(ground)
    for start in range(0, len(ground), POINTS_PER_BATCH):
        stop = start + POINTS_PER_BATCH
        pixels[start:stop] = projector.ground_to_pixels(camera_id, ground[start:stop])
    return pixels


def _maps_from_pixels(
    camera_id: CameraId,
    pixels: np.ndarray,
    image_size: Tuple[int, int],
    canvas_size: Tuple[int, int],
) -> GroundWarpMaps:
    """Turn the (N, 2) raw pixel of every canvas pixel (NaN = not seen) into GroundWarpMaps."""
    width, height = canvas_size
    valid = ~np.isnan(pixels[:, 0])
    pixels = np.where(valid[:, None], pixels, OUTSIDE_MAP_VALUE)
    return GroundWarpMaps(
        camera_id=camera_id,
        map_x=pixels[:, 0].reshape(height, width).astype(np.float32),
        map_y=pixels[:, 1].reshape(height, width).astype(np.float32),
        valid=valid.reshape(height, width),
        input_size=image_size,
        canvas_size=canvas_size,
    )
