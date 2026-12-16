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
- `camParams[]` per camera: `Distortion` (4 numbers), `Extrinsics` (12 numbers, probably a 3x4 [R|t] row-major),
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

## Open questions (VERIFY with code, do not assume) — owned by task B2
1. `Distortion` model: most likely the OpenCV fisheye model (k1..k4) applied to `oriIntrinsics`. Confirm by undistorting a frame and checking that straight lines look straight.
2. `Extrinsics` direction: camera-from-vehicle or vehicle-from-camera? Units (meters)? Confirm by computing each camera position in the vehicle frame (front camera should be near the front bumper, positive Y).
3. Meaning of `Intrinsics` (fx=100), `VisualStart/End` and `skewingH/W`. Likely the virtual (undistorted/ground) image parameters. Confirm or ignore.
4. Exact origin of the vehicle frame (centre of car, or rear axle?). Confirm using the car dimensions and the reference `BEV` images.
5. The reference `BEV` images are useful to compare against our own bird's-eye view.

## What the dataset cannot give us (use Blender, module G)
People or vehicles near the car, objects placed exactly on a seam, parking spaces with known
ground-truth positions (painted slots exist in `data1`, but their positions are not given),
checkerboard images for lens calibration, known ground-truth distances.
