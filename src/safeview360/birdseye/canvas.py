"""Bird's-eye canvas: the size, scale and ground area of the top-view image.

The canvas is a picture of the flat ground seen from straight above, "forward up":
- the top of the image is the front of the car (+Y), the right of the image is +X;
- one meter on the ground is `pixels_per_meter` pixels in both directions;
- it covers the ground rectangle x_range_m x y_range_m in the vehicle frame
  (X right, Y forward, Z up, origin on the ground at the car centre, meters).
Nothing here knows the car or the cameras; the numbers come from a JSON config
(configs/birdseye.json), so the same code works for any car.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np

from safeview360.core.config import load_json_config

# Keys of the canvas config. Keys starting with "_" (for example "_note") are comments.
CANVAS_KEYS = ("pixels_per_meter", "x_range_m", "y_range_m")

# Largest canvas we accept (pixels). 25 million is about 5000 x 5000; above that the warp
# tables of 4 cameras need gigabytes of memory, which is almost always a typo in the config.
MAX_CANVAS_PIXELS = 25_000_000

# A single number or a numpy array of numbers (the pixel/meter helpers accept both).
ArrayOrFloat = Union[float, np.ndarray]


@dataclass(frozen=True)
class BirdseyeCanvas:
    """Size and ground area of the bird's-eye image.

    - pixels_per_meter: scale, the same along X and Y (pixels per meter, > 0).
    - x_min_m, x_max_m: ground covered from left (-X) to right (+X), meters.
    - y_min_m, y_max_m: ground covered from back (-Y) to front (+Y), meters.

    The image size is the range times the scale, rounded to whole pixels. The top-left corner
    of the image is the ground corner (x_min_m, y_max_m); if the range is not a whole number
    of pixels, the right / bottom edge moves by less than one pixel.

    Why a frozen dataclass: the canvas is fixed for a whole run, and every camera's warp
    table is built for exactly this canvas.
    """

    pixels_per_meter: float
    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float

    def __post_init__(self) -> None:
        """Check the numbers so a bad config fails early with a clear message."""
        if not self.pixels_per_meter > 0:
            raise ValueError(f"pixels_per_meter must be > 0, got {self.pixels_per_meter}")
        if not self.x_max_m > self.x_min_m:
            raise ValueError(
                f"x range must go from small to large, got [{self.x_min_m}, {self.x_max_m}]"
            )
        if not self.y_max_m > self.y_min_m:
            raise ValueError(
                f"y range must go from small to large, got [{self.y_min_m}, {self.y_max_m}]"
            )
        width, height = self.size
        if width < 1 or height < 1:
            raise ValueError(f"Canvas is smaller than one pixel ({width} x {height})")
        if width * height > MAX_CANVAS_PIXELS:
            raise ValueError(
                f"Canvas {width} x {height} pixels is too big (max {MAX_CANVAS_PIXELS} pixels); "
                "lower pixels_per_meter or the ground range"
            )

    @property
    def size(self) -> Tuple[int, int]:
        """(width, height) of the canvas image in pixels."""
        width = int(round((self.x_max_m - self.x_min_m) * self.pixels_per_meter))
        height = int(round((self.y_max_m - self.y_min_m) * self.pixels_per_meter))
        return width, height

    def pixel_centres_to_ground(self) -> Tuple[np.ndarray, np.ndarray]:
        """Ground point (X, Y in meters) under the centre of every canvas pixel.

        Output: two arrays X, Y of shape (height, width); pixel (u, v) = (column, row) shows
        the ground point (X[v, u], Y[v, u]).

        Math: pixel u covers [u, u + 1) pixels from the left edge, so its centre is u + 0.5
        pixels = (u + 0.5) / pixels_per_meter meters right of x_min_m. Rows go DOWN the image
        while Y goes forward (UP the image), so Y = y_max_m - (v + 0.5) / pixels_per_meter.
        Why: the warp needs, for every canvas pixel, which ground point it must show.
        """
        width, height = self.size
        u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        X = self.x_min_m + (u + 0.5) / self.pixels_per_meter
        Y = self.y_max_m - (v + 0.5) / self.pixels_per_meter
        return X, Y

    def meters_to_pixels(self, length_m: float) -> float:
        """Length on the ground (meters) -> length on the canvas (pixels, not rounded).

        Why: drawing code (car icon, scale bar, later the safety zones) needs sizes in
        pixels; one helper keeps the scale in one place.
        """
        return length_m * self.pixels_per_meter

    def pixels_to_meters(self, length_px: float) -> float:
        """Length on the canvas (pixels) -> length on the ground (meters)."""
        return length_px / self.pixels_per_meter

    def ground_to_pixel(self, x_m: ArrayOrFloat, y_m: ArrayOrFloat) -> Tuple[Any, Any]:
        """Ground point (meters, vehicle frame) -> continuous canvas position (u, v) in pixels.

        Works on single numbers and on numpy arrays.
        Convention: pixel (u, v) covers [u, u + 1) x [v, v + 1), so the result is measured from
        the top-left EDGE of the image; the centre of pixel (0, 0) is (0.5, 0.5). To find
        which pixel contains the point, use floor(u), floor(v).
        Math: u = (x - x_min) * scale; rows go down while Y goes forward, so
        v = (y_max - y) * scale. This is the inverse of pixel_to_ground.
        Why: the car icon and other overlays are defined in meters and must land on the
        same pixels as the warped ground.
        """
        u = (x_m - self.x_min_m) * self.pixels_per_meter
        v = (self.y_max_m - y_m) * self.pixels_per_meter
        return u, v

    def pixel_to_ground(self, u: ArrayOrFloat, v: ArrayOrFloat) -> Tuple[Any, Any]:
        """Continuous canvas position (u, v) in pixels -> ground point (x, y) in meters.

        Same convention as ground_to_pixel (edge-based: pixel centre = integer + 0.5).
        Why: turn a click or a detected pixel on the bird's-eye image back into meters.
        """
        x = self.x_min_m + u / self.pixels_per_meter
        y = self.y_max_m - v / self.pixels_per_meter
        return x, y


def canvas_from_dict(data: Dict[str, Any]) -> BirdseyeCanvas:
    """Build a BirdseyeCanvas from a parsed config dict.

    Input: {"pixels_per_meter": 50, "x_range_m": [-7, 7], "y_range_m": [-8.5, 8.5]};
    keys starting with "_" are ignored (comments).
    Output: BirdseyeCanvas. Raises ValueError with the key name if something is wrong.
    Why: one clear place that turns the JSON into numbers, so typos are caught at start-up.
    """
    keys = [key for key in data if not str(key).startswith("_")]
    missing = [key for key in CANVAS_KEYS if key not in data]
    if missing:
        raise ValueError(f"Bird's-eye config: missing key(s) {missing}")
    unknown = [key for key in keys if key not in CANVAS_KEYS]
    if unknown:
        raise ValueError(
            f"Bird's-eye config: unknown key(s) {unknown}. Allowed: {list(CANVAS_KEYS)}"
        )
    x_min, x_max = _range(data, "x_range_m")
    y_min, y_max = _range(data, "y_range_m")
    try:
        scale = float(data["pixels_per_meter"])
    except (TypeError, ValueError) as e:
        raise ValueError("Bird's-eye config: pixels_per_meter must be a number") from e
    return BirdseyeCanvas(scale, x_min, x_max, y_min, y_max)


def load_canvas(path: str | Path) -> BirdseyeCanvas:
    """Load a bird's-eye canvas from a JSON config file (for example configs/birdseye.json)."""
    return canvas_from_dict(load_json_config(path))


def _range(data: Dict[str, Any], key: str) -> Tuple[float, float]:
    """Read a [min, max] pair of meters from the config, with a clear error."""
    value = data[key]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Bird's-eye config: {key} must be a list [min, max] in meters")
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError) as e:
        raise ValueError(f"Bird's-eye config: {key} must contain two numbers") from e
