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
| B1 | `CalibrationFile` schema (see ARCHITECTURE), `load`, `save`, `validate`, schema version | Round-trip test; validation errors are clear | TODO |
| B2 | AVM-SLAM importer: `stitch.json` -> `CalibrationFile`. FIRST resolve the open questions in `docs/DATASET.md` by code (undistort test, camera positions). Document the answers | Test: front camera is in front of the car, left is on the left, etc. | TODO |
| B3 | Undistort helper + `scripts/show_undistort.py` to see the result on a dataset frame | Straight lines look straight (checked by eye, noted in PR) | TODO |
| B4 | `GroundProjector`: pixel to ground (meters) and back, per camera, from a `CalibrationFile` | Round-trip error test; works for fisheye and pinhole | TODO |
| B5 | Intrinsic calibration from checkerboard images (fisheye and pinhole option), with a clear error if too few good images | Test with synthetic checkerboard images | TODO |
| B6 | Extrinsic calibration from ground markers (inputs: marker positions in meters, detected pixel points or clicked points) | Test with synthetic projected points | TODO |
| B7 | Verification report: reprojection error, overlap check between neighbours, pass/fail with advice | Report returned as data (the UI shows it) | TODO |
| B8 | Library API for a guided flow (steps and state, no UI code) + command-line tool `python -m safeview360.calibration.cli` | Used by the installer wizard (module E) | TODO |
| B9 | Test the whole tool on Blender renders (module G) and compare with the known true camera poses; save error numbers for the report | Table of errors in `docs/results/` | TODO |
| F1a | `VehicleProfile` schema, loader, `configs/vehicles/` with 5 to 10 presets (public official dimensions only; write the source in a comment) and a "custom" builder | Tests; values in meters | TODO |
| F1b | Suggested camera mount positions per profile used as the initial guess for extrinsic calibration | Calibration converges from the guess in the Blender test | TODO |

## Notes
- Do not claim real-camera calibration was tested unless it was. B9 uses virtual cameras.
- Put the checkerboard size (squares, square length in meters) and marker layout in the calibration CLI help.

## Status and next task
- Owner: unclaimed
- Next task: B1
- Notes / blockers: none
