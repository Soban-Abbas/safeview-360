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
| D2 | Box to ground meters using `GroundProjector`; distance to the car rectangle | Unit tests with a fake calibration and known points | TODO |
| D3 | Zones: classify distance into GREEN/YELLOW/RED/BLIND using profile settings; draw helper for the bird's-eye view | Tests for every boundary | TODO |
| D4 | Alarm logic (state machine, debounce, hold time) and sound playback behind a small interface (so tests use a fake) | State machine tests | TODO |
| D5 | Blind-spot region from calibration coverage | Test with a synthetic calibration | TODO |
| D6 | Evaluation script: alarm accuracy (correct, missed, false), alarm delay, fps, distance error against Blender ground truth | Table for the report | TODO |
| D7 | (Only if needed) fine-tune on our own images; document the data and results | Measured improvement | TODO |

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
- Next task: D2 (use the bottom-centre of `box_xyxy`, fill `ground_xy_m`)
- Notes / blockers: none
