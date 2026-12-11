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
| D1 | `Detector` wrapper around YOLOv8 (model name in config, weights downloaded at run time, never committed), batch of 4 frames, `Detection` dataclass | Test with a fake detector; script runs on one dataset frame | TODO |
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
- Owner: unclaimed
- Next task: D1
- Notes / blockers: none
