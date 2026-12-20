# ARCHITECTURE

## Principle: camera-agnostic
The core pipeline knows only three inputs. Nothing else is allowed to be hard-coded.

1. **FrameSource**: gives a synchronized set of 4 frames (`FrameSet`) plus a timestamp.
   Implementations: `ImageSequenceSource` (AVM-SLAM style image folders), `VideoFileSource`
   (4 video files), `LiveCameraSource` (USB cameras, later). Same interface for all.
2. **Calibration file** (our own JSON format, `CalibrationFile`): for each camera, the lens model,
   intrinsics, distortion, and pose in the vehicle frame. Created by our calibration tool, or
   converted from an existing dataset file by an importer (`calibration/importers/`).
3. **Vehicle profile** (JSON, `VehicleProfile`): length, width, height, wheelbase, overhangs
   (F1a); later preferred zone sizes (D3) and suggested camera mount positions (F1b).
   Presets for several car models plus "Custom car" (F1c).

If a new car or new cameras appear, only these files change. Code does not.

## Data flow
```
FrameSource -> FrameSet (4 raw frames, timestamp)
   |-> Detector (per RAW frame) -> detections in image -> GroundProjector -> detections on ground (meters)
   |                                                         |
   |                                                         +-> Zones/Alarm  (green/yellow/red, blind spot)
   |-> Undistort + ground warp (per camera, uses Calibration)
          -> Seam selection (fixed, or smart: uses ground detections)
          -> Blend -> Bird's-eye image (+ car icon, zones, boxes)
UI shows: bird's-eye, single camera full screen, alarm, parking lines, fixed-angle views, parking space.
```
Detection runs on raw frames so an object can raise an alarm even if it is hidden at a seam.

## Coordinate conventions (ours)
- **Vehicle frame:** origin on the ground at the centre of the car footprint (middle of length and width).
  X to the right, Y forward, Z up. Units: meters.
- **Camera frame:** the OpenCV one: x right, y down, z forward (viewing direction).
  `T_vehicle_camera` maps a point from the camera frame into the vehicle frame. Worked example in
  `docs/modules/B-calibration.md`.
- **Bird's-eye image:** a fixed scale `pixels_per_meter` (from config); the car is drawn at the centre.
- Importers convert from dataset conventions to ours. Conventions of a dataset are documented in
  `docs/DATASET.md` and verified by a test (see task B2).

## Folder layout
```
safeview-360/
  AGENTS.md  README.md  pyproject.toml
  docs/                         # all specs (this folder)
  configs/                      # default settings, vehicle presets (json)
  data/                         # ignored by git (datasets, renders)
  scripts/                      # runnable helpers (need real data)
  tools/blender/                # Blender scripts that generate virtual scenes
  src/safeview360/
    core/                       # FrameSet, CameraId, config loading, logging setup
    io/                         # FrameSource + image_sequence, video_files, live_cameras
    calibration/                # model.py (schema), intrinsic.py, extrinsic.py, verify.py, cli.py
      importers/                # avm_slam.py (stitch.json -> our format)
    vehicle/                    # profile.py, validation.py, zone_distances.py, presets
    geometry/                   # ground_projection.py (pixel <-> ground meters)
    birdseye/                   # canvas.py, warp.py, seam_fixed.py, seam_overlap.py, seam_adjust.py,
                                # seam_smart.py, blend.py, render.py, car_icon.py,
                                # scale_bar.py, zone_overlay.py
    detection/                  # detector.py (interface), detector_config.py,
                                # yolo_detector.py (YOLO wrapper), ground_position.py,
                                # zones.py, alarm.py
    parking/                    # guide_lines.py, space_finder.py
    views3d/                    # fixed-angle 3D views
    evaluation/                 # metrics, comparison harness
    ui/                         # app.py, driver_view.py, installer_wizard.py
  tests/                        # mirrors src/
```

## Key interfaces (names are fixed so modules fit together)
- `core.types.FrameSet`: `timestamp_ns: int`, `frames: dict[CameraId, np.ndarray]`.
- `core.types.CameraId`: `FRONT`, `BACK`, `LEFT`, `RIGHT`.
- `io.base.FrameSource`: `frames() -> Iterator[FrameSet]`, `camera_ids`, `frame_size`, `close()`.
- `calibration.model.CalibrationFile`: per camera `lens_model` (`fisheye` or `pinhole`),
  `K` (3x3), `D` (distortion), `image_size`, `T_vehicle_camera` (4x4, camera pose in vehicle frame),
  plus `schema_version` and an optional `description` (text). `load(path)`, `save(path)`,
  `validate()`.
- `vehicle.profile.VehicleProfile`: `name`, `length_m`, `width_m`, `height_m` (optional), `wheelbase_m`,
  `front_overhang_m`, `rear_overhang_m`, `track_width_m` (optional), `description`, `schema_version`;
  `zones` (optional `ZoneDistances`: `red_m`, `yellow_m`; D3);
  `load(path)`, `save(path)`, `validate()`, `footprint_corners_m()`, `zone_distances()` (the
  `zones` block or the defaults). Format in `docs/modules/B-calibration.md`. A later task adds
  `suggested_camera_mounts` (F1b).
- `geometry.ground_projection.GroundProjector`: `pixel_to_ground(camera, xy) -> (x_m, y_m)` and
  `ground_to_pixel(camera, xy_m) -> (u, v)`.
- `detection.detector.Detection`: `camera`, `label`, `confidence`, `box_xyxy`, `ground_xy_m`.
  `box_xyxy` = (left, top, right, bottom) floats in raw-frame pixels, origin top-left, x = column,
  y = row (down), always inside the frame; `camera` and `ground_xy_m` are None until `detect_frame_set` and D2 fill them.
- `detection.detector.Detector`: `detect(frame) -> list[Detection]`, `detect_batch(frames)`;
  `detect_frame_set(detector, frame_set)` gives `dict[CameraId, list[Detection]]`.
- `detection.ground_position.GroundPositioner(calibration, profile, max_ground_distance_m,
  max_fisheye_angle_deg=None)` (the angle refuses the dark fisheye ring, D5):
  `locate(detection) -> GroundDetection`, `locate_all(dict[CameraId, list[Detection]])`.
  `GroundDetection`: `detection` (with `ground_xy_m` filled or None), `distance_m` (to the car
  rectangle, or None), `cut_at_bottom`, `no_position_reason` (None or text).
- `detection.zones.ZoneResult`: `zone` (`GREEN`/`YELLOW`/`RED`/`BLIND`/`UNKNOWN`/`FAULT`),
  `distance_m` (the D2 distance, None without a ground position), `detection` (the D2
  `GroundDetection`), `moved_closer_by_cut`; checks itself. `ZONE_RANK`: RED = BLIND < YELLOW <
  GREEN (UNKNOWN and FAULT unranked).
  `classify(ground_detection, limits, blind_region=None)`, `classify_all(...)` takes the output of
  `locate_all`; `blind_region` = a function (x, y) meters -> bool, from D5.
- `detection.coverage.build_coverage_map(calibration, profile, coverage_config) -> CoverageMap`
  (once per calibration); `CoverageMap.is_blind((x, y)) -> bool` is the D3 `blind_region`;
  `blind_mask(X, Y)` and `camera_count_at(X, Y)` for arrays.

## Technology
Python, OpenCV (fisheye calibration, projection), NumPy, Ultralytics YOLOv8 (small pretrained model),
PyQt6 (UI), a graphics layer (PyOpenGL or similar) for fixed-angle 3D views, pytest, ruff, Blender
(virtual scenes), Git/GitHub.
