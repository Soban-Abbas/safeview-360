# Module B: Calibration and vehicle profiles (feature F1)

**Purpose:** make the system work for ANY car and ANY 4 cameras. This is our own calibration tool.
It produces a `CalibrationFile`; everything else only reads that file.
**Code:** `calibration/`, `calibration/importers/`, `geometry/`, `vehicle/`, `configs/vehicles/`.
**Depends on:** P0-2. B5 to B9 need test images from module G (G2).

## What calibration means here
1. **Intrinsic** (per camera): lens model, focal length, centre, distortion. From several images of a
   printed checkerboard, using `cv2.fisheye.calibrate` (fisheye lenses) or `cv2.calibrateCamera` (normal wide lenses).
2. **Extrinsic** (per camera): position and angle in the vehicle frame. From ground markers at known
   positions around the car (known meters from the car corners), using `cv2.solvePnP` on undistorted points.
3. **Verification:** reprojection error in pixels, check that ground markers land on the right place in
   the bird's-eye view, check that neighbouring cameras overlap.

## Tasks
| ID | Task | Done when | Status |
|---|---|---|---|
| B1 | `CalibrationFile` schema (see ARCHITECTURE), `load`, `save`, `validate`, schema version | Round-trip test; validation errors are clear | DONE |
| B2 | AVM-SLAM importer: `stitch.json` -> `CalibrationFile`. FIRST resolve the open questions in `docs/DATASET.md` by code (undistort test, camera positions). Document the answers | Test: front camera is in front of the car, left is on the left, etc. | DONE |
| B3 | Undistort helper + `scripts/show_undistort.py` to see the result on a dataset frame | Straight lines look straight (checked by eye, noted in PR) | DONE |
| B4 | `GroundProjector`: pixel to ground (meters) and back, per camera, from a `CalibrationFile` | Round-trip error test; works for fisheye and pinhole | DONE |
| B5 | Intrinsic calibration from checkerboard images (fisheye and pinhole option), with a clear error if too few good images | Test with synthetic checkerboard images | TODO |
| B6 | Extrinsic calibration from ground markers (inputs: marker positions in meters, detected pixel points or clicked points) | Test with synthetic projected points | TODO |
| B7 | Verification report: reprojection error, overlap check between neighbours, pass/fail with advice | Report returned as data (the UI shows it) | TODO |
| B8 | Library API for a guided flow (steps and state, no UI code) + command-line tool `python -m safeview360.calibration.cli` | Used by the installer wizard (module E) | TODO |
| B9 | Test the whole tool on Blender renders (module G) and compare with the known true camera poses; save error numbers for the report | Table of errors in `docs/results/` | TODO |
| F1a | `VehicleProfile` schema, loader, validator, saver; one example profile for the `data1` car in `configs/vehicles/` | Tests; values in meters | DONE |
| F1b | Suggested camera mount positions per profile used as the initial guess for extrinsic calibration | Calibration converges from the guess in the Blender test | TODO |
| F1c | `configs/vehicles/` with 5 to 10 presets (public official dimensions only; write the source in the profile `description`) and a "custom car" builder | Tests; every preset loads; values in meters | TODO |

## Calibration file format (B1)
Code: `calibration/model.py` (`CalibrationFile`). Example with fake values: `configs/calibration_example.json`.
A JSON file; numbers are plain lists (one matrix row per line). `load()` and `save()` both run `validate()`.

| Key | Type | Meaning |
|---|---|---|
| `schema_version` | whole number | File format version. Supported: `1` |
| `description` | text (optional) | Free note for humans, e.g. where the numbers came from |
| `cameras` | object | One entry per camera: `front`, `back`, `left`, `right` (all four required) |
| `cameras.<name>.lens_model` | `"fisheye"` or `"pinhole"` | OpenCV lens model |
| `cameras.<name>.image_size` | `[width, height]` | Pixels; the size K belongs to |
| `cameras.<name>.K` | 3x3 list | Intrinsics in pixels `[[fx,0,cx],[0,fy,cy],[0,0,1]]`; fx, fy > 0, last row exactly `0 0 1`, invertible |
| `cameras.<name>.D` | list | Distortion. Fisheye: exactly 4. Pinhole: 4, 5, 8, 12 or 14 |
| `cameras.<name>.T_vehicle_camera` | 4x4 list | Rigid transform camera -> vehicle frame (meters): `p_vehicle = T @ p_camera`. Rotation orthonormal with det +1, last row `0 0 0 1` (tolerance 1e-3, so 4-decimal values pass) |

Camera frame is the OpenCV one: x right, y down, z forward (viewing direction).
Vehicle frame: see `docs/ARCHITECTURE.md` (X right, Y forward, Z up, origin on the ground at the car centre).

**Worked example (check by hand), front camera of `configs/calibration_example.json`:**
```
T_vehicle_camera = [[1,  0, 0, 0.0],      R = first 3x3, t = last column = (0, 2.3, 0.6)
                    [0,  0, 1, 2.3],
                    [0, -1, 0, 0.6],
                    [0,  0, 0, 1  ]]
```
- The columns of R are the camera axes written in the vehicle frame:
  x_cam -> (1, 0, 0) (right), y_cam -> (0, 0, -1) (down), z_cam -> (0, 1, 0) (forward).
  So the camera looks forward, level with the ground.
- t is the camera position: 2.3 m in front of the car centre, 0.6 m above the ground.
- A point 1 m in front of the lens, `p_cam = (0, 0, 1)`:
  `p_vehicle = R @ p_cam + t = (0, 1, 0) + (0, 2.3, 0.6) = (0, 3.3, 0.6)`.

## Vehicle profile format (F1a)
Code: `vehicle/profile.py` (`VehicleProfile`), checks in `vehicle/validation.py`.
Example: `configs/vehicles/avm_slam_data1.json`. A JSON file; `load()` and `save()` both run `validate()`.
All lengths in meters. Unknown keys, a missing required key or an unsupported `schema_version` give a clear error.

| Key | Type | Meaning |
|---|---|---|
| `schema_version` | whole number | File format version. Supported: `1` |
| `name` | text | Shown to the user (non-empty) |
| `description` | text (optional) | Free note, e.g. where the numbers came from |
| `length_m` | number | Bumper to bumper |
| `width_m` | number | Body side to body side, without mirrors |
| `height_m` | number or `null` (optional) | Unknown = `null` or left out; never invented |
| `wheelbase_m` | number | Front axle centre to rear axle centre |
| `front_overhang_m` | number | Front bumper to front axle centre |
| `rear_overhang_m` | number | Rear axle centre to rear bumper |
| `track_width_m` | number or `null` (optional) | Left wheel centre to right wheel centre; not larger than `width_m` |
| `zones` | object (optional, D3) | Safety-zone limits in meters from the car RECTANGLE: `{"red_m": 0.5, "yellow_m": 1.5}`. Left out = these defaults (`vehicle/zone_distances.py`). If present, both keys are required, no other key, not `null` |

Rules: every number is positive and finite (`true`/`false` are refused, although Python treats `true` as 1);
`front_overhang_m + wheelbase_m + rear_overhang_m = length_m` within 0.005 m (rounded brochure values in mm
can be about 1.5 mm off; the wrong stitch.json rear overhang is 79 mm off and is refused).
`zones`: `red_m` and `yellow_m` are positive finite numbers (not `true`/`false`) and `red_m < yellow_m`.
The block was added in D3 WITHOUT a new schema_version: it is optional, so every older file
(such as `configs/vehicles/avm_slam_data1.json`) still loads and uses the defaults, and
`save()` writes `zones` only when the profile has it (an old file is saved back unchanged).
Read the limits with `profile.zone_distances()` (block or defaults). The same limits are used on
every side of the car and for every object class. Zone rules: docs/modules/D-detection.md.

Position in the vehicle frame (origin = centre of the footprint, the middle of the LENGTH, not of the wheelbase):
front bumper at `y = +length/2`, rear bumper at `y = -length/2`, sides at `x = +-width/2`.
Helpers: `footprint_corners_m()`, `front_axle_y_m()`, `rear_axle_y_m()`.
Worked example (data1): front axle `y = 2.436 - 0.983 = 1.453`, rear axle `y = -2.436 + 0.979 = -1.457`, 2.910 m apart.

Not in schema 1 yet (added later by the task that needs it): suggested camera mounts (F1b). The car corners in `configs/seam_fixed.json` are not yet taken from the profile
(later task; for data1 they are the same car).

## Notes
- Do not claim real-camera calibration was tested unless it was. B9 uses virtual cameras.
- Put the checkerboard size (squares, square length in meters) and marker layout in the calibration CLI help.

## Status and next task
- Owner: Soban
- B1 DONE (2026-12-16): `CalibrationFile` in `calibration/model.py`, checks in `calibration/validation.py`,
  per-camera dataclass in `calibration/camera.py`, example `configs/calibration_example.json`.
- B2 DONE (2026-12-16): `calibration/importers/avm_slam.py` (`import_stitch_json(path)` returns a
  `CalibrationFile`; it inverts the camera-from-vehicle Extrinsics). Answers and evidence in
  `docs/DATASET.md`; checked with `scripts/investigate_stitch.py` (our BEV matches the dataset BEV).
- B3 DONE (2026-12-16): `geometry/undistort.py` (`build_undistort_maps(camera, focal_scale,
  output_size)` once per camera, then `undistort_image(image, maps)` per frame; fisheye and
  pinhole). Output is a distortion-free pinhole image with `K_new` = lens fx, fy times
  `focal_scale`, principal point in the middle. Check by eye: `scripts/show_undistort.py`
  (writes raw | undistorted with a grid, outside the repo). On data1 frame 700 the parking-slot
  lines, pillar edges and car-body edge are straight.
- B4 DONE (2026-12-16): `geometry/ground_projection.py` (`GroundProjector(calibration)`:
  `pixel_to_ground` / `ground_to_pixel` for one point, returning None when there is no answer;
  `pixels_to_ground` / `ground_to_pixels` for arrays, NaN rows). Lens math in `geometry/lens.py`
  (pinhole: OpenCV, plus `geometry/pinhole_model.py` for where its distortion folds back) and
  `geometry/fisheye_model.py` (our own fisheye formula, same as OpenCV, but it also works past
  90 degrees off-axis, up to the lens formula limit, about 116 degrees for data1).
  None/NaN for: pixel above the horizon, pixel outside the image or beyond the lens formula
  limit, ground point behind the camera or beyond the lens formula limit, and (by default)
  outside the image (`allow_outside_image=True` keeps it, for drawing lines). Round trip on
  data1 calibration: error about 1e-12 m. Check by eye: `scripts/show_ground_points.py` draws a 1 m ground grid
  and labelled points on raw frames (outside the repo). On data1 frame 700 the grid lies on
  the floor and follows the parking-slot lines.
- F1a DONE (2026-12-16): `vehicle/profile.py` (`VehicleProfile`: `load`, `save`, `validate`,
  `from_dict`, `to_dict`, plus `footprint_corners_m`, `front_axle_y_m`, `rear_axle_y_m`),
  checks in `vehicle/validation.py`, example `configs/vehicles/avm_slam_data1.json` (param.yaml
  numbers; height and track width unknown = null). Presets and the custom builder moved to F1c.
- Next task: B5 (intrinsic calibration from checkerboard images; needs test images from G2,
  or synthetic checkerboards for the unit tests).
- Notes / blockers: the ground is assumed flat (Z = 0); the car body is not modelled, so
  ground points hidden behind the car body still get a pixel (on the body). The visible
  fisheye image circle is not modelled either: on data1 the lens formula limit lies outside
  it, so pixels in the black corner area still get a ground point (a mask is not in PLAN.md).
  Very far ground points (rays just below the horizon) are returned; callers limit distance.
  skewingH/W, extendRange and Intrinsics fx=100 of stitch.json are still VERIFY but not needed.
