# Module C: Bird's-eye view and smart seam (features F2, F3)

**Purpose:** join the 4 undistorted camera images into one top view and keep tall objects from being cut at seams.
**Code:** `src/safeview360/birdseye/`.
**Depends on:** B1, B2, B4 (calibration and ground projection), A1. C3 also needs F1a (`VehicleProfile`, docs/modules/B-calibration.md). C5 also needs D1 and D2 (detections on the ground).

## Background
The ground warp assumes everything lies on the ground. Tall objects are stretched in different directions by
neighbouring cameras, so near a seam they appear twice, cut, or vanish. In the overlap between two cameras the
software picks a seam: one camera is shown on one side, the other on the other side. Smart seam rotates that line inside
the overlap so a tall object falls fully on one side.

## Tasks
| ID | Task | Done when | Status |
|---|---|---|---|
| C1 | Per-camera ground warp into a common bird's-eye canvas (scale from config). Pixels outside a camera's view stay empty | Image of each camera placed correctly; test with synthetic calibration | DONE |
| C2 | Fixed-seam stitch: a fixed seam angle per corner and a short blend | Full bird's-eye image from `data1`; compare by eye with the dataset `BEV` image | DONE |
| C3 | Car icon at the right size from `VehicleProfile` (needs F1a), scale bar, and pixel/meter helpers | Car size matches the profile | DONE |
| C4 | Make the seam a parameter (angle inside the overlap per corner) and export the overlap region per corner | Test: changing the angle moves the seam | DONE |
| C5 | Smart seam: take objects on the ground, choose the angle that keeps each object fully on one camera's side, with limits, smoothing and a small delay to avoid flicker | Works on a Blender scene with an object placed on a seam | TODO |
| C6 | Comparison harness: run the SAME recorded frames through fixed and smart seam; write images and a metric "object visible near seam: yes/no" | Table for the report | TODO |

## Notes
- Smart seam must never depend on the stitched image for detection: detections come from raw frames (module D).
- Keep the seam algorithm in its own file (`seam_smart.py`) so it can be replaced.

## Status and next task
- Owner: Soban
- C1 DONE (2026-12-16): `birdseye/canvas.py` (`BirdseyeCanvas`, `load_canvas`: scale and
  ground range from `configs/birdseye.json`, "forward up", top-left pixel = ground corner
  (x_min, y_max)) and `birdseye/warp.py` (`build_ground_warp_maps(calibration, canvas)` once
  per run, then `warp_to_canvas(image, maps)` per frame). For every canvas pixel the ground
  point goes through `GroundProjector.ground_to_pixels` to the RAW image (no undistort step:
  one resampling, and the fisheye ground at 90 degrees or more off-axis stays visible).
  Pixels a camera cannot see are black and `maps.valid` is False there (used by C2).
  Check by eye: `scripts/show_birdseye_warp.py` (per-camera canvases, 2 x 2 overview,
  average of the cameras, and average | reference side by side; outside the repo). On data1
  frame 700 with a canvas matching the reference BEV (95 px/m, 1354 x 1632) the parking-slot
  lines, slot numbers and yellow lane line land on the same places as in the reference.
- Limits (C1): the ground is flat (Z = 0); the car body is not modelled, so canvas pixels
  under the car and near it show the car body from the cameras, and tall things (people,
  pillars, other cars) are stretched outward. The fisheye black corners are not masked
  (B4 note), so they appear as dark wedges inside `valid`. Far from a camera one raw pixel
  covers a lot of ground, so the picture there is blurred.
- C2 DONE (2026-12-16): `birdseye/seam_fixed.py` (`load_seam_config`, `camera_regions`) and
  `birdseye/blend.py` (`build_stitch_weights` once per run, then `stitch(warped, weights)` per
  frame). Seams come from `configs/seam_fixed.json`: per corner a start point `origin_m` (the
  car corner) and `angle_deg` (from +X, counter-clockwise, must point outward between the two
  car sides), plus `blend_width_m` (0 = hard cut). The 4 seams split the canvas into one region
  per camera (under the car the regions meet at the centre of the corners). Each pixel takes its
  colour from its region's camera; only in a band of `blend_width_m` centred on the seam are the
  two neighbours mixed (linear). A camera never gets weight where `maps.valid` is False; if the
  owner cannot see a pixel, the valid camera with the nearest region fills it, so there are no
  black holes where any camera sees the ground. Default corners are the data1 car
  (4.872 x 1.96 m), seams at 45 degrees, band 0.3 m.
  Check: `scripts/show_birdseye_stitch.py` (stitch, stitch with seam lines, stitch | reference,
  outside the repo). data1 frames 700 and 750 (car moving), canvas 95 px/m 1354 x 1632: same
  slot lines, numbers and yellow lane line as the reference, lines continue across the seams.
  Correlation with the reference near the car on each camera's own side (1.6 to 5 m from the
  car outline, own region only): 0.98 to 0.99 for all 4 cameras, best shift 0 or 1 px
  (C1 average of the cameras on the same pixels: 0.58 to 0.80). The reference BEV is built by
  the dataset from the same images and calibration, so this shows agreement with the dataset's
  stitch, NOT accuracy on the real ground; do not use it as an accuracy claim in the report.
- Limits (C2): flat ground and no car body model as in C1, so tall things (pillars, other
  cars) are stretched and can be cut or doubled at a seam (that is what C5 is for). The area
  under the car is neither hidden nor drawn (it shows the car body, and a black hole where no
  camera sees; C3 now draws the car icon). The seams do not look at the picture. The car corners
  are in the seam config, not yet taken from `VehicleProfile` (C3).
- C3 DONE (2026-12-17): pixel/meter helpers on `BirdseyeCanvas` (`meters_to_pixels`,
  `pixels_to_meters`, `ground_to_pixel`, `pixel_to_ground`; positions are measured from the
  image's top-left EDGE, so the centre of pixel (0, 0) is (0.5, 0.5)). `birdseye/car_icon.py`
  (`build_car_icon(profile, canvas)` once per run, then `draw_car_icon(image, icon)` per frame):
  a generic top-down car drawn in code (rounded body, windscreen, rear window, wheel hints at
  the profile's axle positions, head lights at the front and tail lights at the back; no real
  car picture, no logo). Every shape is a part of the profile's length or width, so the icon
  follows any car and any scale. It covers EXACTLY the canvas pixels whose centre lies inside
  `footprint_corners_m()` (`car_footprint_mask`; a centre exactly on the edge counts as
  inside, with a 1e-6 m tolerance against float rounding); every other pixel is unchanged.
  `birdseye/scale_bar.py` (`draw_scale_bar`): white bar in the bottom-left corner, length
  `round(length_m x pixels_per_meter)` pixels, label "2 m"; the length is chosen from
  0.5/1/2/5/10/20 m (longest that takes at most a quarter of the canvas width) unless given.
  If the bar or its label does not fit the image (width or height), it raises a clear error.
  Check: `scripts/show_birdseye_car.py` (stitch, stitch with car and scale bar, zoomed
  before | after; outside the repo). data1 frames 700 and 750, canvas 95 px/m 1354 x 1632,
  profile `configs/vehicles/avm_slam_data1.json`: the black hole and the smeared car body
  under the car are hidden, the icon points forward and is centred on the car.
- Limits (C3): the icon hides ONLY the footprint. Outside it the flat-ground warp still shows
  the car body stretched outward: a thin strip in front of the front bumper and behind the
  rear bumper is visible on data1 frames 700 and 750, and the car sides seen by the side
  cameras can look stretched near the car. Tall objects are stretched as before (C1/C2).
  The icon is not anti-aliased (edges are on whole pixels). Wheel hints are always drawn at
  the body sides (only for looks); `track_width_m` is not used. The seam corners are still
  in `configs/seam_fixed.json`, not taken from the profile (later task, unchanged in C3).
- C4 DONE (2026-12-17): the seam angle is a parameter per corner; nothing chooses it yet (C5).
  `birdseye/seam_overlap.py` (`corner_overlaps(config, canvas, valid, limits)`, once per run)
  gives per corner a `CornerOverlap`: the two cameras, the overlap `mask` (both `valid`, between
  the two car sides at the corner) and the smallest and largest allowed angle
  (`allows`, `clamp_angle_deg`). The range is searched from the fixed angle outward and stops
  where the seam line would leave the overlap; if there is no overlap only the fixed angle is
  allowed. Settings: `configs/seam_overlap.json` (checked seam length, search step, margin to
  the car sides). `birdseye/seam_adjust.py`: `seams_with_angles(config, {corner: degrees},
  overlaps)` gives a new seam config (an angle outside the range is an error), and
  `update_weights(weights, old_config, new_config, ...)` rebuilds the stitch weights only around
  the corners whose angle changed, equal to a full rebuild in the tests. Measured on Soban's laptop, 700 x 850 canvas: 41 ms for one corner, full
  rebuild 175 ms, `stitch` itself 83 ms per frame. The fixed seam (C2) is unchanged.
  Check: `scripts/show_birdseye_seam_angle.py` (fixed | turned by hand, with and without seam
  lines, overlap image; outside the repo). data1: both cameras see the whole corner area at all
  4 corners, so the margin sets the range (5 to 85 degrees from the car side). Frames 700 and
  750: floor lines continue across the turned seams, no black holes. Frame 790: with the back
  seams at 190 and 350 degrees the two parked cars behind are no longer cut.
- Limits (C4): the overlap uses `valid`, so ground hidden by the car body or by a tall object
  and dark fisheye corners still count as seen. Flat ground and no car body model as in C1. A
  seam nearly parallel to the front bumper shows a longer strip of stretched car body beside
  the bumper. The allowed seam must be seen by both cameras up to `seam_length_m`; further out
  the C2 fallback still fills every pixel some camera sees. The check starts at the car corner
  itself: if one camera cannot see the ground right there (narrow lens, bumper in the way), that
  corner keeps its fixed angle even if the overlap further out is large (not the case on data1).
  The angle search works in steps (`angle_step_deg`, at most 2), so a blind area narrower than
  one step can be missed.
- Next task: C5 (smart seam, `seam_smart.py`). It needs D1 and D2 (detections on the ground),
  which are not built yet, and the Blender seam scenes (G4) for its "done when". It should ask for an angle,
  use `clamp_angle_deg`, and call `update_weights` with the old and the new seams (not
  `update_corner_weights`, which trusts the caller that only one corner changed).
- Notes / blockers: none
