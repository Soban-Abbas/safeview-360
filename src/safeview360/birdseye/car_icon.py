"""Car icon on the bird's-eye image (task C3): a simple top-down car drawn in code.

The icon covers EXACTLY the car footprint of the VehicleProfile (length x width, centred on
the vehicle origin), at the canvas scale. It hides what the cameras show there: the black
hole no camera sees and the car body stretched over the ground. It does NOT hide anything
outside the footprint: the car body seen by the side cameras is still stretched outward
beside the car (flat-ground limit, see warp.py), and so are tall objects.

The drawing is generic (no real car model, no logo): a rounded body, a windscreen, a rear
window, wheel hints at the axle positions of the profile, head lights at the front and tail
lights at the back (so the driver sees which way the car points). Every shape is defined in
meters as a fraction of the car's length or width, so the icon follows any profile.

How it works: the icon is built ONCE per run (build_car_icon). Every canvas pixel whose
CENTRE lies inside the footprint gets an icon colour; the layers are painted in order.
Each frame, draw_car_icon pastes those pixels onto the stitched image; all other pixels
stay unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.vehicle.profile import VehicleProfile

# Colours (blue, green, red as in OpenCV), 0..255.
UNDER_CAR_COLOUR = (80, 80, 80)  # footprint corners outside the rounded body
WHEEL_COLOUR = (20, 20, 20)
BODY_COLOUR = (200, 200, 200)
WINDOW_COLOUR = (90, 70, 50)
HEAD_LIGHT_COLOUR = (170, 240, 255)  # pale yellow
TAIL_LIGHT_COLOUR = (40, 40, 210)  # red

# Body: rounded rectangle, narrower than the footprint by BODY_SIDE_INSET of the width on each
# side, so the wheels show as thin strips along the sides. Corner radius as part of the width.
BODY_SIDE_INSET = 0.06
BODY_CORNER_RADIUS = 0.2

# Wheels: length as part of the car length, width as part of the car width. They are drawn
# at the sides of the footprint whatever track_width_m says, because only the strip outside
# the body shows; a wheel at the true track width would be hidden under the body.
WHEEL_LENGTH = 0.14
WHEEL_WIDTH = 0.14

# Windows: (start, end) measured from the front bumper as parts of the length; width and
# corner radius as parts of the car width.
WINDSCREEN_SPAN = (0.27, 0.42)
REAR_WINDOW_SPAN = (0.80, 0.88)
WINDOW_WIDTH = 0.70
WINDOW_CORNER_RADIUS = 0.08

# Lights: one at each front and back corner. Depth (along the car) as part of the length,
# measured from the bumper after a small gap; width and centre offset as parts of the width.
LIGHT_GAP = 0.012
LIGHT_DEPTH = 0.03
LIGHT_WIDTH = 0.18
LIGHT_OFFSET_X = 0.27


# Tolerance (meters) for "pixel centre on the car edge". A centre that lies exactly on the
# edge must count as inside, but float rounding of the canvas math can put it 1e-15 m
# outside. 1e-6 m is far below any pixel size, so it only decides those exact-edge cases.
EDGE_TOLERANCE_M = 1e-6


@dataclass(frozen=True)
class CarIcon:
    """Pixels of the car icon on one canvas, built once per run.

    - canvas_size: (width, height) of the canvas the icon was built for.
    - rows, cols: the box of the canvas that holds the footprint (slices).
    - mask: bool (box height, box width), True where the icon covers the canvas.
    - pixels: uint8 (box height, box width, 3), the icon colours (only used where mask).

    Why a box and not the full canvas: pasting a small box every frame is cheap.
    """

    canvas_size: Tuple[int, int]
    rows: slice
    cols: slice
    mask: np.ndarray
    pixels: np.ndarray


def car_footprint_mask(profile: VehicleProfile, canvas: BirdseyeCanvas) -> np.ndarray:
    """Canvas pixels whose centre lies inside the car footprint (border included).

    A centre exactly on the edge counts as inside (within EDGE_TOLERANCE_M), so float
    rounding cannot make the car one pixel narrower or off-centre.

    Inputs: profile = the car (its footprint_corners_m()), canvas = scale and ground area.
    Output: bool array (height, width) of the canvas.
    Why: one exact rule for "this pixel is the car", shared by the icon and its tests
    (and later by anything that must skip the car area).
    """
    xs = [x for x, _ in profile.footprint_corners_m()]
    ys = [y for _, y in profile.footprint_corners_m()]
    X, Y = canvas.pixel_centres_to_ground()
    tol = EDGE_TOLERANCE_M
    inside_x = (X >= min(xs) - tol) & (X <= max(xs) + tol)
    inside_y = (Y >= min(ys) - tol) & (Y <= max(ys) + tol)
    return inside_x & inside_y


def build_car_icon(profile: VehicleProfile, canvas: BirdseyeCanvas) -> CarIcon:
    """Draw the car icon for this profile and canvas (once per run).

    Inputs: profile = the car size, canvas = scale and ground area.
    Output: CarIcon. If the footprint is not on the canvas at all, the mask is empty and
    draw_car_icon changes nothing.
    Why: the icon depends only on the car and the canvas, not on the frame.
    """
    footprint = car_footprint_mask(profile, canvas)
    rows, cols = _bounding_box(footprint)
    X, Y = canvas.pixel_centres_to_ground()
    x, y = X[rows, cols], Y[rows, cols]
    mask = footprint[rows, cols]
    pixels = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for colour, inside in _layers(profile, x, y):
        pixels[inside & mask] = colour
    return CarIcon(canvas.size, rows, cols, mask, pixels)


def draw_car_icon(image: np.ndarray, icon: CarIcon) -> np.ndarray:
    """Return a copy of the bird's-eye image with the car icon pasted on the footprint.

    Inputs: image = uint8 (height, width, 3) on the canvas the icon was built for.
    Output: new image; only the footprint pixels differ from the input.
    Why a copy: the stitched image may be used elsewhere (saving, detection overlays).
    """
    width, height = icon.canvas_size
    if image.shape[:2] != (height, width):
        raise ValueError(
            f"Image is {image.shape[1]} x {image.shape[0]} pixels, "
            f"the car icon was built for a {width} x {height} canvas"
        )
    result = image.copy()
    box = result[icon.rows, icon.cols]
    box[icon.mask] = icon.pixels[icon.mask]
    return result


def _layers(
    profile: VehicleProfile, x: np.ndarray, y: np.ndarray
) -> List[Tuple[Tuple[int, int, int], np.ndarray]]:
    """The icon's shapes in painting order: (colour, bool mask over the x, y points).

    x, y are ground points (meters). Later layers paint over earlier ones.
    """
    half_w = profile.width_m / 2.0
    half_l = profile.length_m / 2.0
    width, length = profile.width_m, profile.length_m

    layers = [(UNDER_CAR_COLOUR, np.ones(x.shape, dtype=bool))]

    wheel_half = (WHEEL_WIDTH * width / 2.0, WHEEL_LENGTH * length / 2.0)
    # Wheel hints sit at the body sides (only the strip outside the body is seen), at the
    # profile's axle positions; they never leave the footprint.
    wheel_x = half_w - wheel_half[0]
    for axle_y in (profile.front_axle_y_m(), profile.rear_axle_y_m()):
        for side in (-1.0, 1.0):
            centre = (side * wheel_x, axle_y)
            layers.append((WHEEL_COLOUR, _inside_rounded_rect(x, y, centre, wheel_half, 0.0)))

    body_half = (half_w - BODY_SIDE_INSET * width, half_l)
    body = _inside_rounded_rect(x, y, (0.0, 0.0), body_half, BODY_CORNER_RADIUS * width)
    layers.append((BODY_COLOUR, body))

    for start, end in (WINDSCREEN_SPAN, REAR_WINDOW_SPAN):
        centre_y = half_l - length * (start + end) / 2.0
        half = (WINDOW_WIDTH * width / 2.0, length * (end - start) / 2.0)
        window = _inside_rounded_rect(x, y, (0.0, centre_y), half, WINDOW_CORNER_RADIUS * width)
        layers.append((WINDOW_COLOUR, window))

    light_half = (LIGHT_WIDTH * width / 2.0, LIGHT_DEPTH * length / 2.0)
    light_y = half_l - length * (LIGHT_GAP + LIGHT_DEPTH / 2.0)
    for colour, sign in ((HEAD_LIGHT_COLOUR, 1.0), (TAIL_LIGHT_COLOUR, -1.0)):
        for side in (-1.0, 1.0):
            centre = (side * LIGHT_OFFSET_X * width, sign * light_y)
            light = _inside_rounded_rect(x, y, centre, light_half, 0.0) & body
            layers.append((colour, light))
    return layers


def _inside_rounded_rect(
    x: np.ndarray,
    y: np.ndarray,
    centre: Tuple[float, float],
    half_size: Tuple[float, float],
    radius: float,
) -> np.ndarray:
    """True for points (x, y) inside an axis-aligned rectangle with rounded corners.

    Math: shrink the rectangle by the radius; a point is inside when its distance to that
    smaller rectangle is at most the radius (0 for points inside it). radius = 0 gives a
    plain rectangle. The radius is limited to the smaller half size.
    """
    radius = min(radius, half_size[0], half_size[1])
    qx = np.abs(x - centre[0]) - (half_size[0] - radius)
    qy = np.abs(y - centre[1]) - (half_size[1] - radius)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    return outside <= radius


def _bounding_box(mask: np.ndarray) -> Tuple[slice, slice]:
    """Smallest (rows, cols) slices holding every True pixel; empty slices if none."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return slice(0, 0), slice(0, 0)
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
