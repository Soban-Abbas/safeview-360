# Module D: Detection and alarm (feature F4)

**Purpose:** detect people, bicycles/motorbikes and vehicles on each ORIGINAL camera frame, place them on the
ground in meters, decide the zone (green/yellow/red/blind spot) and sound an alarm.
**Code:** `src/safeview360/detection/`.
**Depends on:** P0-2, A1 (frames), B4 (ground projection). Zone sizes come from `VehicleProfile`.

## Approach
- Pretrained YOLOv8 small model (Ultralytics). No training first. Fine-tune only if results on fisheye frames are poor (D7).
- Use COCO classes: person, bicycle, motorcycle, car, bus, truck.
- Ground position = bottom-centre of the box (where the object touches the ground), converted with `GroundProjector`.
- Distance to the car = distance from the object to the car rectangle (not to the car centre).
- Zones: green (far), yellow (near), red (very near). Red only inside a small distance, set in the vehicle profile.
- Blind spot = a ground region next to the car that no camera sees well (from calibration coverage); alarm if an object is in it.
- Alarm: sound on the laptop; debounce so one noisy frame does not trigger it; clear when the object leaves.

## Tasks
| ID | Task | Done when | Status |
|---|---|---|---|
| D1 | `Detector` wrapper around YOLOv8 (model name in config, weights downloaded at run time, never committed), batch of 4 frames, `Detection` dataclass | Test with a fake detector; script runs on one dataset frame | DONE |
| D2 | Box to ground meters using `GroundProjector`; distance to the car rectangle | Unit tests with a fake calibration and known points | DONE |
| D3 | Zones: classify distance into GREEN/YELLOW/RED/BLIND using profile settings; draw helper for the bird's-eye view | Tests for every boundary | TODO |
| D4 | Alarm logic (state machine, debounce, hold time) and sound playback behind a small interface (so tests use a fake) | State machine tests | TODO |
| D5 | Blind-spot region from calibration coverage | Test with a synthetic calibration | TODO |
| D6 | Evaluation script: alarm accuracy (correct, missed, false), alarm delay, fps, distance error against Blender ground truth | Table for the report | TODO |
| D7 | (Only if needed) fine-tune on our own images; document the data and results | Measured improvement | TODO |

## Ground position (D2)
- Code: `detection/ground_position.py`. `GroundPositioner(calibration, profile, max_ground_distance_m)`;
  `locate(detection)` gives a `GroundDetection`, `locate_all(...)` takes the output of `detect_frame_set`.
- `GroundDetection`: `detection` (the D1 `Detection`, with `ground_xy_m` filled when there is a position),
  `distance_m` (to the car rectangle from `VehicleProfile.footprint_corners_m()`, 0.0 on or inside it),
  `cut_at_bottom`, `no_position_reason`. Every detection is kept, with or without a position.
- Contact point = bottom-centre of the box: `u = (left + right) / 2 - 0.5`, `v = bottom - 0.5`.
  The 0.5 turns box EDGE positions (D1) into pixel CENTRE positions (GroundProjector, OpenCV);
  without it a box that ends at the image bottom would count as "outside the image".
- No ground position (ground_xy_m and distance_m are None), with the reason as text:
  "no camera id on the detection", "camera has no calibration",
  "camera ray does not hit the ground in the valid lens area" (B4 gave None: above the horizon,
  beyond the lens limit, outside the image), "too far" (more than `max_ground_distance_m`
  from the car rectangle, 20 m in `configs/detection.json`).
- `cut_at_bottom` = the box bottom is within 1 pixel of the image bottom. The position is still
  given, because the closest objects are the ones most often cut, but the real contact point may
  be hidden below the image, so the TRUE distance may be SHORTER than `distance_m`.
  **D3 and D4 must treat a flagged detection as possibly closer than its number** (never as a
  reason to relax a zone).

### Limits of the ground position (say these in the report)
- Flat ground: the ground is the plane Z = 0 of the vehicle frame. Ramps, kerbs, speed bumps and
  slopes move the point.
- Bottom-centre is a guess of the contact point. It is right for a person standing upright or a
  car seen from the front, back or side. For a car seen at an angle the bottom edge comes from its
  nearest wheel or bumper, but the middle of that edge is on the ground in front of or beside the
  car: on data1 frame 790 (left camera) the point is about 1 m in front of the parked car's nose.
  The point then usually lies nearer to our car than the object (the safer direction), but this
  is not proven.
- Tall objects and overhangs: a box whose bottom is not on the ground (feet hidden behind
  something, a hanging sign, a truck body or open door sticking out above the ground) gives a
  wrong point. Overhangs make the real nearest part closer than the number.
- Boxes cut by the image border: at the bottom, flagged with `cut_at_bottom` (see above). At the
  left or right border the bottom-centre moves sideways; this is not flagged.
- Fisheye black area: B4 gives None in the outer image corners (test with the fake fisheye; on
  data1 the corner pixels of all 4 cameras give None too). But on data1 there is a thin dark ring
  between the visible lens circle and B4's lens limit where B4 still gives a number (for example
  back camera pixel (60, 900) -> (2.9, -0.1) m; others are hundreds of meters away and are caught by
  the 20 m maximum). A box whose bottom-centre falls in that ring is unlikely, because nothing is
  visible there, but it is not impossible.
- A point on or inside the car rectangle gives distance 0.0 (for example when part of our own car
  is detected, or with a cut box).
- The box must be in pixels of the full raw frame (the calibration's image size). If a dev mode
  detects on a smaller image, the box must be scaled back first.
- Accuracy is not measured yet: distance error against Blender ground truth is D6.

## Notes
- Detection output is an aid, not a guarantee. Report errors honestly.
- `data1` has no people. Test people and vehicles with Blender scenes (module G).
- On the 4 GB laptop use a small input size and one camera at a time.

## Status and next task
- Owner: Soban
- D1 DONE (2026-12-17): `detection/detector.py` (`Detection`, the `Detector` interface with
  `detect(frame)` and `detect_batch(frames)`, and `detect_frame_set` for all cameras of a FrameSet),
  `detection/detector_config.py` with `configs/detection.json` (weights, input size, confidence
  threshold, classes, device) and `detection/yolo_detector.py` (pretrained YOLOv8 small, CPU by
  default). Install and weights: `docs/SETUP.md`, step 5. Tests use `tests/fake_detector.py`; the
  one real-model test is skipped when Ultralytics or the weights are missing, as in CI.
  Check: `scripts/show_detections.py` (boxes on raw frames, outside the repo). data1 frames 700 and
  790, 4 cameras, Soban's laptop CPU, time for one frame of one camera (median of 8):
  640 px 320 ms, 416 px 213 ms, 320 px 120 ms. At 640 px all 9 boxes are on real cars.
- Limits (D1): only 8 frames were looked at, so this is not an accuracy measurement (D6). Cars are
  missed: at 640 px the dark parked car close behind on the left (frame 790, back camera) is not
  found, nor are several far or dark cars. At 320 px more is missed and a car light became a
  "person 0.35". data1 has no people, so finding people is not checked yet (module G). At 640 px
  four cameras one after another take about 1.3 s on this laptop: not live speed.
- D2 DONE (2026-12-18): `detection/ground_position.py` (`GroundPositioner`, `GroundDetection`,
  `contact_pixel`, `distance_to_footprint_m`, `max_ground_distance_m` in `configs/detection.json`).
  See "Ground position (D2)" above for the contact point, the "no position" reasons and the limits.
  Tests with hand-worked numbers on a fake straight-down pinhole camera, each fisheye camera on
  its own side, every "no position" case and the fisheye black corner.
  Check: `scripts/show_ground_detections.py` (D1 + D2 on data1, dots on the C1/C2/C3 bird's-eye,
  images outside the repo). Frames 700 and 790, 640 px: 9 boxes, all with a ground position, none
  cut at the bottom. The dots of the near parked cars land on those cars in the bird's-eye
  (frame 700 left camera: the near end of the white car, X -3.60 m; frame 790 right camera: the
  near corner of the dark car; frame 790 back camera: the nose of the white car), except the
  frame 790 left-camera dot, which is about 1 m in front of the same white car (car seen at an
  angle, see the limits). Far cars (9 to 16 m) are off the canvas and only printed.
- Next task: D3 (zones from `distance_m`; treat `cut_at_bottom` as possibly closer)
- Notes / blockers: none. Left for later (PR #21 review): a visible-area (lens circle) mask per
  camera to also refuse the thin dark fisheye ring, in D5, which needs that mask anyway; move
  `CUT_AT_BOTTOM_TOLERANCE_PX` (1 pixel) to `configs/detection.json` only if D6 shows it matters.
