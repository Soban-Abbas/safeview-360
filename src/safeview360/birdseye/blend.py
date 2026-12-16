"""Blend the warped cameras into one bird's-eye image (task C2).

Each canvas pixel takes its colour from the camera whose region it is in (seam_fixed.py).
Only inside a narrow band centred on a seam are the two neighbouring cameras mixed, with a
weight that goes linearly from one camera to the other across the band. The weights depend
only on the regions and the cameras' valid masks (warp.py), not on the frame, so they are
built ONCE per run; each frame is then a weighted sum of the warped images.

The valid masks are always respected: a camera never gets weight where it sees nothing.
If the camera that owns a pixel cannot see it, the pixel goes to the camera that is valid
there and whose region is nearest, so there are no black holes where at least one camera
sees the ground. Pixels no camera sees stay black.

Limits: the ground is flat and the car body is not modelled (see warp.py); the seam does
not look at the picture (tall objects can still be cut at the seam; that is C5's job).
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from safeview360.core.types import CameraId


def signed_distance_m(region: np.ndarray, pixels_per_meter: float) -> np.ndarray:
    """Distance of every canvas pixel to the border of a region, in meters.

    Input: region = bool array (height, width); pixels_per_meter = canvas scale.
    Output: float32 array (height, width): positive inside the region, negative outside,
    about 0 on the border. Pixels on both sides next to the border get +0.5 and -0.5 pixel.

    Math: cv2.distanceTransform gives each non-zero pixel its distance (in pixels) to the
    nearest zero pixel; done once for the region and once for the rest. The border runs
    between the two pixel rows, so half a pixel is taken off on each side. The canvas edge
    is not a border (only pixels of the other side count).
    Why: the blend weight is a function of this distance, so the band has the same width
    in meters everywhere along the seam.
    """
    inside = region.astype(np.uint8)
    distance_in = cv2.distanceTransform(inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distance_out = cv2.distanceTransform(1 - inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    signed = np.where(region, distance_in - 0.5, -(distance_out - 0.5))
    return (signed / pixels_per_meter).astype(np.float32)


def build_stitch_weights(
    regions: Dict[CameraId, np.ndarray],
    valid: Dict[CameraId, np.ndarray],
    blend_width_m: float,
    pixels_per_meter: float,
) -> Dict[CameraId, np.ndarray]:
    """Weight of every camera at every canvas pixel for the stitch (once per run).

    Inputs:
    - regions: CameraId -> bool array, every pixel in exactly one region (camera_regions).
    - valid: CameraId -> bool array, True where that camera sees the ground (maps.valid).
      A camera without an entry is treated as seeing nothing.
    - blend_width_m: width of the mixing band centred on each seam, meters (0 = hard cut).
    - pixels_per_meter: canvas scale.
    Output: CameraId -> float32 array (height, width) for every camera in `regions`. Where at
    least one camera is valid the weights add up to 1; elsewhere all are 0. A weight is 0
    wherever its camera is not valid.

    Math: weight = 0.5 + signed distance / blend width, clipped to 0..1. On a seam both
    cameras get 0.5; half a band inside a region its camera gets 1 and the neighbour 0, so
    the colour changes linearly across the band. Then the weights of cameras that are not
    valid are set to 0 and the rest are scaled to add up to 1. If that leaves no weight at a
    pixel that some camera sees (its owner cannot see it and no neighbour is inside the band),
    the valid camera with the largest signed distance (nearest region) gets weight 1.
    """
    camera_ids = list(regions)
    if not camera_ids:
        raise ValueError("No camera regions given")
    if blend_width_m < 0:
        raise ValueError(f"blend_width_m must be >= 0, got {blend_width_m}")
    shape = regions[camera_ids[0]].shape
    distances = np.stack([signed_distance_m(regions[c], pixels_per_meter) for c in camera_ids])
    seen = np.stack([_valid_mask(valid, c, shape) for c in camera_ids])
    if blend_width_m > 0:
        weights = np.clip(0.5 + distances / blend_width_m, 0.0, 1.0)
    else:
        weights = (distances > 0).astype(np.float32)
    weights = weights * seen
    total = weights.sum(axis=0)

    # Fallback where no camera got weight but some camera sees the pixel: nearest valid region.
    needs_fallback = (total == 0) & seen.any(axis=0)
    nearest = np.argmax(np.where(seen, distances, -np.inf), axis=0)
    for index in range(len(camera_ids)):
        weights[index][needs_fallback & (nearest == index)] = 1.0
    total = weights.sum(axis=0)
    weights = weights / np.where(total > 0, total, 1.0)
    return {c: weights[index].astype(np.float32) for index, c in enumerate(camera_ids)}


def stitch(warped: Dict[CameraId, np.ndarray], weights: Dict[CameraId, np.ndarray]) -> np.ndarray:
    """Join the warped camera images into one bird's-eye image (once per frame).

    Inputs: warped = CameraId -> canvas image from warp_to_canvas (all the same shape and
    dtype, grey or colour); weights = from build_stitch_weights.
    Output: bird's-eye image, same shape and dtype as the warped images.
    Why a weighted sum: outside the bands one weight is 1 and the rest 0, so the pixel is a
    plain copy; inside a band it is the mix of the two neighbours.
    """
    missing = [c.value for c in weights if c not in warped and weights[c].any()]
    if missing:
        raise ValueError(f"Missing warped image of camera(s) {missing}")
    first = next(iter(warped.values()))
    total = np.zeros(first.shape, dtype=np.float32)
    for camera_id, image in warped.items():
        if camera_id not in weights:
            continue
        if image.shape != first.shape:
            raise ValueError(f'Warped image of "{camera_id.value}" has a different shape')
        weight = weights[camera_id]
        if image.ndim == 3:
            weight = weight[..., None]
        total += image.astype(np.float32) * weight
    if np.issubdtype(first.dtype, np.integer):
        limits = np.iinfo(first.dtype)
        total = np.clip(np.round(total), limits.min, limits.max)
    return total.astype(first.dtype)


def _valid_mask(valid: Dict[CameraId, np.ndarray], camera_id: CameraId, shape) -> np.ndarray:
    """The valid mask of a camera, or all False if the camera has no entry (not installed)."""
    if camera_id not in valid:
        return np.zeros(shape, dtype=bool)
    mask = valid[camera_id]
    if mask.shape != shape:
        raise ValueError(f'Valid mask of "{camera_id.value}" does not match the canvas size')
    return mask.astype(bool)
