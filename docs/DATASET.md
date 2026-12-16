# DATASET — AVM-SLAM (real car, 4 fisheye cameras)

Source: AVM-SLAM dataset (GitHub: `yale-cv/avm-slam_dataset`), shared as Google Drive files
(`data1.rar` to `data4.rar`, `stitch.json`, `param.yaml`, `coordinate.png`, `doc_tree.png`).
License: academic use only. Do NOT commit it. Cite it in the report.
Only `data1` is downloaded so far (about 1.5 GB). Put it in `data/avm_slam/` (see `data/README.md`).

## Structure (from `doc_tree.png`)
```
dataN/                                           (example: data1/)
  BEV/Data/Image/<timestamp>.jpg + data.csv      ready-made bird's-eye images (reference only)
  Camera0..Camera3/Data/Image/<timestamp>.jpg + data.csv
  IMU/Data/data.csv     Wheel/Data/data.csv      (not needed by us)
```
- Images are `.jpg` files (checked in `data1`), not video, 1280 x 960 (checked). 10 frames per second (not checked).
  Our reader (`ImageSequenceSource`) accepts `.jpg` and `.png`.
- File names are 13-digit numbers. Unit: likely nanoseconds, not confirmed.
  Evidence (measured on `data1`): the median step between frames is 100,000,050, and 1,426 frames
  cover 146.9 s if the number is in nanoseconds. That is about 10 fps, which matches the 10 fps in `param.yaml`.
  Our code sorts frames by this number and treats the same name in the four cameras as the same moment.
  `timestamp_ns` = number x `name_to_ns_factor` (config, kept at 1, which means the number is used as nanoseconds).
- `data1`: 1,426 images in each of `Camera0..3`; every name is present in all four cameras (checked by A1 code).
  Car drives forward in an underground garage.
  No people were seen in `data1` (checked by the maintainer).
  Correction (task B2): `data1` DOES contain painted parking slots. Example: the reference `BEV`
  image of frame index 700 (file `1658432068514.jpg`) shows slots 683 to 685 on the left and
  598 to 599 on the right, with white lines and slot numbers. An earlier version of this file said
  there were no parking lines.
- Camera ids in `stitch.json`: `camId 0 = left`, `1 = front`, `2 = right`, `3 = back`.
  Folders `Camera0..3` match these ids: `Camera0` = left, `Camera1` = front, `Camera2` = right,
  `Camera3` = back. Confirmed by the maintainer on 2026-12-16 by viewing frames from
  `scripts/check_camera_mapping.py` and comparing with the reference `BEV` images (parking slot 563,
  on the left of the car, is seen in `Camera0`; front and back also match). Used in `configs/avm_slam_data1.json`.

## `stitch.json` contents
- `camParams[]` per camera: `Distortion` (4 numbers), `Extrinsics` (12 numbers, a 3x4 [R|t] row-major, camera-from-vehicle; see answers below),
  `Intrinsics` (fx=fy=100, cx=639.5, cy=479.5), `oriIntrinsics` (fx=fy=327.59, cx=639.5, cy=479.5),
  `VisualStart`/`VisualEnd`, `camId`, `camInfo`.
- `carInfo`: carLength 4.872 m, carWidth 1.96 m, wheelbase 2.91 m, rearOverhang 0.9 m, extendRange 0.2.
  Mismatch: `rearOverhang` is 0.900 m here but 0.979 m in `param.yaml`. `param.yaml` adds up
  (front 0.983 + wheelbase 2.910 + rear 0.979 = 4.872 = car length), so `param.yaml` is more likely
  right. The importer does not use this number.
- `inputCfg`: image 1280 x 960, `isUndistort 0`, `skewingH/W 0.6`.

## `param.yaml` contents
Car length 4872 mm, width 1960 mm, wheelbase 2910 mm, front overhang 983 mm, rear overhang 979 mm;
a virtual BEV camera (1354 x 1632, height 1000 mm, 10 fps); IMU position in the vehicle frame.

## `coordinate.png`
Vehicle frame `Xv` to the right, `Yv` forward, origin `Ov` near the middle of the car.

## Answers to the open questions (task B2)
Checked with `scripts/investigate_stitch.py` (frame index 700 of `data1`) and confirmed by the
maintainer on 2026-12-16. Used by `calibration/importers/avm_slam.py`.
1. **Lens model: OpenCV fisheye**, K = `oriIntrinsics`, D = `Distortion` (k1..k4). CONFIRMED.
   Evidence: undistorted frames have straight floor edges and pillars; the normal (pinhole) model
   gives a useless "ball" image. Our bird's-eye view built with the fisheye model matches the
   reference `BEV` image with a score of 0.90 (pinhole model: 0.08; see point 5).
2. **`Extrinsics` = camera-from-vehicle**, a 3x4 [R|t] row-major, in **meters**:
   `p_camera = R @ p_vehicle + t`. CONFIRMED. Our `T_vehicle_camera` is its inverse (R^T, -R^T t).
   Evidence: camera positions (X, Y, Z m) are left (-1.05, 0.57, 1.14), front (0.00, 2.42, 0.61),
   right (1.03, 0.56, 1.17), back (-0.05, -2.36, 1.10): each on its own side, at mirror or bumper
   height. The other reading puts all four cameras below the ground. All R are valid rotations
   (det 1, error < 1e-15), and the camera y axis points down (OpenCV camera frame).
3. **`VisualStart`/`VisualEnd`**: ground range (meters from the car centre) shown in the reference
   BEV. CONFIRMED. `VisualStart` = half car width/length + 0.15 m = edge of the black car box in the
   BEV (measured 1.132 x 2.589 m); `VisualEnd` = edge of the BEV image (7.13 / 8.59 m at 95 px/m).
   Not used by us.
   `Intrinsics` (fx=100): likely the K of the undistorted (virtual pinhole) image; it gives a
   sensible very wide undistorted view, but this is not proven. VERIFY (not used by us).
   `skewingH/W` (0.6) and `extendRange` (0.2): meaning not found. VERIFY (not used by us).
4. **Vehicle frame = ours**: X right, Y forward, Z up, **origin on the ground at the car centre**.
   CONFIRMED. Evidence: with this origin the front camera is 0.02 m behind the front bumper and the
   back camera 0.08 m in front of the rear bumper; an origin at the rear or front axle is about
   1.4 m off. The BEV match (point 5) uses Z = 0 as the ground. Car centre and wheelbase middle
   differ by only 2 mm, so these two cannot be told apart (it does not matter).
5. **Reference `BEV` images**: virtual camera looking down, 95 px/m (fx 95 / height 1 m),
   forward is up, car centre at (cx, cy) = image centre. Our own BEV built from the four raw frames
   with answers 1, 2 and 4 matches it (score 0.90; the same check against a frame 10 s later gives
   0.03). Useful to compare against our own bird's-eye view (module C).

## What the dataset cannot give us (use Blender, module G)
People or vehicles near the car, objects placed exactly on a seam, parking spaces with known
ground-truth positions (painted slots exist in `data1`, but their positions are not given),
checkerboard images for lens calibration, known ground-truth distances.
