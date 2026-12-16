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
- Images are JPG files, not video. 10 frames per second, 1280 x 960.
- File names are timestamps. The same timestamp exists in all four cameras, so the cameras are synchronized.
- `data1`: 1,426 frames per camera (about 142 s). Car drives forward in an underground garage.
  No people and no parking lines were seen in `data1` (checked by the maintainer).
- Camera ids in `stitch.json`: `camId 0 = left`, `1 = front`, `2 = right`, `3 = back`.
  Folders `Camera0..3` are believed to match these ids. VERIFY by looking at frames (task A1).

## `stitch.json` contents
- `camParams[]` per camera: `Distortion` (4 numbers), `Extrinsics` (12 numbers, probably a 3x4 [R|t] row-major),
  `Intrinsics` (fx=fy=100, cx=639.5, cy=479.5), `oriIntrinsics` (fx=fy=327.59, cx=639.5, cy=479.5),
  `VisualStart`/`VisualEnd`, `camId`, `camInfo`.
- `carInfo`: carLength 4.872 m, carWidth 1.96 m, wheelbase 2.91 m, rearOverhang 0.9 m, extendRange 0.2.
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
People or vehicles near the car, objects placed exactly on a seam, painted parking spaces,
checkerboard images for lens calibration, known ground-truth distances.
