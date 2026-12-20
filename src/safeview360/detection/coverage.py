"""Camera coverage and blind region around the car (task D5).

Built ONCE per calibration (not per frame): a grid of ground cells around the car, and for every
cell the number of cameras that see it WELL. A camera sees a cell well when the C1 warp maps say
it sees the cell centre on the ground (B4) AND that raw pixel is inside the usable lens area:
- inside the visible fisheye circle (max_fisheye_angle_deg, the dark ring is not "seen"),
- at least image_border_margin_px pixels inside the image edge.

A ground point is BLIND when:
- it is outside the car rectangle (distance > 0; under the car is RED in D3, never BLIND),
- it is at most region_distance_m from the car rectangle, and
- its cell is seen well by NO camera.

`CoverageMap.is_blind` is the function D3's `classify(..., blind_region)` takes.

Limits: flat ground and no car body model (as in C1): ground hidden behind the car body or a
tall object still counts as seen. The answer is per cell (its centre decides for the whole cell).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.warp import GroundWarpMaps, build_ground_warp_maps
from safeview360.calibration.model import CalibrationFile
from safeview360.core.types import CameraId
from safeview360.detection.coverage_config import CoverageConfig
from safeview360.geometry.lens_area import inside_border_margin, inside_lens_circle
from safeview360.vehicle.profile import VehicleProfile


@dataclass(frozen=True)
class CoverageMap:
    """How many cameras see each ground cell well, and which points are blind.

    - grid: the cells, as a BirdseyeCanvas (one canvas pixel = one cell of cell_size_m).
      It reaches one cell further than region_distance_m on every side of the car.
    - camera_count: int array (grid height, grid width), cameras that see the cell well.
    - footprint_corners_m: the car rectangle (VehicleProfile.footprint_corners_m()).
    - region_distance_m: points farther than this from the car rectangle are never blind.
    """

    grid: BirdseyeCanvas
    camera_count: np.ndarray
    footprint_corners_m: Tuple[Tuple[float, float], ...]
    region_distance_m: float

    def blind_mask(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """Return True for every ground point (x_m[i], y_m[i]) that is blind.

        Inputs: arrays of the same shape, meters in the vehicle frame.
        Output: bool array of that shape. A point outside the grid is not blind (the grid
        covers the whole region, so this only happens far from the car).
        Why an array version: the bird's-eye overlay asks for every canvas pixel at once.
        """
        x_m = np.asarray(x_m, dtype=np.float64)
        y_m = np.asarray(y_m, dtype=np.float64)
        distance = distances_to_rectangle_m(x_m, y_m, self.footprint_corners_m)
        in_region = (distance > 0.0) & (distance <= self.region_distance_m)
        unseen = self.camera_count_at(x_m, y_m) == 0
        return in_region & unseen

    def camera_count_at(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """Number of cameras that see the cell of each ground point well; -1 outside the grid.

        The cell of a point is the grid pixel it falls in (edge-based positions, C3 helpers).
        """
        u, v = self.grid.ground_to_pixel(np.asarray(x_m, float), np.asarray(y_m, float))
        column = np.floor(np.nan_to_num(u, nan=-1.0)).astype(np.int64)
        row = np.floor(np.nan_to_num(v, nan=-1.0)).astype(np.int64)
        height, width = self.camera_count.shape
        inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
        counts = np.full(np.shape(column), -1, dtype=np.int64)
        counts[inside] = self.camera_count[row[inside], column[inside]]
        return counts

    def is_blind(self, point_xy_m: Tuple[float, float]) -> bool:
        """Is this one ground point (x, y meters) blind? The function D3's hook takes."""
        x, y = point_xy_m
        return bool(self.blind_mask(np.array([x]), np.array([y]))[0])


def build_coverage_map(
    calibration: CalibrationFile, profile: VehicleProfile, config: CoverageConfig
) -> CoverageMap:
    """Build the coverage map of a calibration and car (once per calibration).

    Inputs: calibration (cameras), profile (car rectangle), config (lens area and region).
    Output: a CoverageMap whose grid reaches region_distance_m + one cell around the car.
    """
    corners = tuple(tuple(corner) for corner in profile.footprint_corners_m())
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]
    pad_m = config.region_distance_m + config.cell_size_m
    grid = BirdseyeCanvas(
        pixels_per_meter=1.0 / config.cell_size_m,
        x_min_m=min(xs) - pad_m,
        x_max_m=max(xs) + pad_m,
        y_min_m=min(ys) - pad_m,
        y_max_m=max(ys) + pad_m,
    )
    counts = camera_counts(calibration, grid, config)
    return CoverageMap(grid, counts, corners, float(config.region_distance_m))


def camera_counts(
    calibration: CalibrationFile, canvas: BirdseyeCanvas, config: CoverageConfig
) -> np.ndarray:
    """For every canvas pixel: how many cameras see its ground point (pixel centre) well.

    Inputs: calibration, any BirdseyeCanvas (the coverage grid, or the display canvas for a
    picture), config (lens circle angle and border margin).
    Output: int array (canvas height, canvas width).
    Why reuse the C1 warp maps: they already hold, for every canvas pixel, the raw pixel of
    each camera that sees that ground point, and `valid` where B4 gives one.
    """
    maps = build_ground_warp_maps(calibration, canvas)
    width, height = canvas.size
    counts = np.zeros((height, width), dtype=np.int64)
    for well in seen_well_masks(calibration, maps, config).values():
        counts += well
    return counts


def seen_well_masks(
    calibration: CalibrationFile,
    maps: Dict[CameraId, GroundWarpMaps],
    config: CoverageConfig,
) -> Dict[CameraId, np.ndarray]:
    """Per camera, a bool canvas mask: True where the camera sees the ground point well.

    Well = `maps.valid` (B4 sees it) and the raw pixel is inside the lens circle and the
    border margin (geometry/lens_area.py).
    """
    result = {}
    for camera_id, camera_maps in maps.items():
        camera = calibration.cameras[camera_id]
        pixels = np.stack([camera_maps.map_x.ravel(), camera_maps.map_y.ravel()], axis=1).astype(
            np.float64
        )
        valid = camera_maps.valid.ravel()
        pixels[~valid] = np.nan
        well = (
            valid
            & inside_lens_circle(camera, pixels, config.max_fisheye_angle_deg)
            & inside_border_margin(camera, pixels, config.image_border_margin_px)
        )
        result[camera_id] = well.reshape(camera_maps.valid.shape)
    return result


def distances_to_rectangle_m(
    x_m: np.ndarray, y_m: np.ndarray, corners: List[Tuple[float, float]] | Tuple
) -> np.ndarray:
    """Distance (meters) of every point to the car rectangle; 0 on or inside it.

    The same math as D2's distance_to_footprint_m (per axis, then Pythagoras), for arrays.
    Why a copy for arrays: the D2 function takes one point; the coverage asks for thousands.
    The tests check both give the same numbers.
    """
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]
    outside_x = np.maximum(np.maximum(min(xs) - x_m, 0.0), x_m - max(xs))
    outside_y = np.maximum(np.maximum(min(ys) - y_m, 0.0), y_m - max(ys))
    return np.sqrt(outside_x**2 + outside_y**2)
