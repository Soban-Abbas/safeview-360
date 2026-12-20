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
- Alarm: debounce so one noisy frame does not trigger it; clear when the object leaves (D4). The sound on the laptop is played by the UI (E2).

## Tasks
| ID | Task | Done when | Status |
|---|---|---|---|
| D1 | `Detector` wrapper around YOLOv8 (model name in config, weights downloaded at run time, never committed), batch of 4 frames, `Detection` dataclass | Test with a fake detector; script runs on one dataset frame | DONE |
| D2 | Box to ground meters using `GroundProjector`; distance to the car rectangle | Unit tests with a fake calibration and known points | DONE |
| D3 | Zones: classify distance into GREEN/YELLOW/RED/BLIND using profile settings; draw helper for the bird's-eye view | Tests for every boundary | DONE |
| D4 | Alarm logic (state machine, debounce, hold time); sound moved to E2 | State machine tests | DONE |
| D5 | Blind-spot region from calibration coverage | Test with a synthetic calibration | DONE |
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
  **Changed in D5:** `GroundPositioner(..., max_fisheye_angle_deg=...)` refuses a fisheye contact
  pixel farther than that angle from the lens axis (95 degrees in `configs/coverage.json`) with
  the reason "camera ray does not hit the ground in the valid lens area" (the same text as before,
  so the D3 / D4 rules for "no ground hit" apply: cut -> RED, otherwise UNKNOWN). The pixel
  (60, 900) above is at 107 degrees and is now refused. `None` (the default) keeps the old
  behaviour; `scripts/run_demo.py` and the check scripts `show_ground_detections.py`,
  `show_zones.py` and `show_alarm_timeline.py` pass the config value (`--coverage-config`), so
  every tool places boxes the same way. The 9 data1 boxes of frames 700 and 790 keep their
  positions (largest contact angle 87.6 degrees). Pinhole cameras are not changed.
  On frames 650 to 800 (step 3) one box changed: frame 665, left camera, a weak "car 0.36" at the
  image's left edge (box x 0 to 26 px), 95.6 degrees off-axis. Before, it was placed at
  X +1.18, Y -8.44 m (on the RIGHT side behind the car, which the left camera cannot see:
  a wrong point, GREEN at 6.0 m); now it is UNKNOWN. No alarm level changed.
- A point on or inside the car rectangle gives distance 0.0 (for example when part of our own car
  is detected, or with a cut box).
- The box must be in pixels of the full raw frame (the calibration's image size). If a dev mode
  detects on a smaller image, the box must be scaled back first.
- Accuracy is not measured yet: distance error against Blender ground truth is D6.

## Safety zones (D3)
- Code: `detection/zones.py` (`Zone`, `ZoneResult`, `ZONE_RANK`, `zone_for_distance`,
  `zone_without_position`, `classify`, `classify_all`), limits in `vehicle/zone_distances.py` (`ZoneDistances`), drawing in
  `birdseye/zone_overlay.py`.
- Limits come from the vehicle profile (`profile.zone_distances()`): its optional `zones` block, or
  the defaults **red 0.5 m, yellow 1.5 m**, measured from the car RECTANGLE (the D2 `distance_m`),
  not from the car centre. The same limits on every side and for every object class.
  Format: "Vehicle profile format" in docs/modules/B-calibration.md.
- Rules, in this order:
  1. No ground position (D2 `no_position_reason` set), `distance_m` None. Never GREEN:
     "we do not know where it is" is not "it is far away".
     - "no camera id on the detection" or "camera has no calibration" -> **FAULT**: a setup or
       program error, not something seen on the ground. Shown as "system fault: check the
       calibration", never as a position.
     - "camera ray does not hit the ground in the valid lens area" AND `cut_at_bottom` ->
       **RED** (`moved_closer_by_cut` = True). On a fisheye the bottom corners of the image are
       outside the valid lens area but show ground right beside the car corners; a box that
       fills the bottom of the image is as close as this camera can see.
     - no ground hit (not cut), or "too far" (cut or not) -> **UNKNOWN**.
  2. `distance_m <= red_m` -> **RED** (also on or under the car, distance 0).
  3. The ground point is inside the blind region -> **BLIND** (see below).
  4. `distance_m <= yellow_m` -> **YELLOW**, otherwise **GREEN** (up to D2's 20 m maximum).
  5. `cut_at_bottom` (the true distance may be shorter): the zone moves ONE step closer,
     GREEN -> YELLOW and YELLOW -> RED (`moved_closer_by_cut` = True). RED and BLIND stay.
     A cut box can never get a farther zone than an uncut box at the same distance.
  A distance exactly ON a limit goes to the closer zone (0.5 m = RED, 1.5 m = YELLOW): the
  distance is approximate, so a tie is decided on the safe side.
- `ZoneResult` checks itself (ValueError): `distance_m` equals the D2 distance; GREEN, YELLOW
  and BLIND need a ground position; UNKNOWN and FAULT have none; a zone without a position must
  be the one `zone_without_position` gives; `moved_closer_by_cut` only for a cut box that ended
  YELLOW or RED.
- `ZONE_RANK` is the one shared danger order: RED = BLIND (0) < YELLOW (1) < GREEN (2). UNKNOWN
  and FAULT are not in it (they say nothing about distance); D4 handles them on their own.
- Blind zone: ground next to the car that NO camera sees well (from the calibration coverage).
  An object there may not be seen at all, or only badly, so it counts as dangerous.
  D3 only gives the hook: `classify(..., blind_region)` takes a function "is this ground point
  blind?"; D5 builds that function from the calibration. Until D5 there is no blind region
  (`None`) and nothing is BLIND. D5 gives `CoverageMap.is_blind` (see "Coverage and blind
  region (D5)" below). The function must return a bool (TypeError otherwise, so a
  forgotten `return` is not read as "not blind"); its own errors are passed on (fail loudly).
  The area under the car is NOT the blind zone: a point there has
  distance 0 and is RED. RED is checked before BLIND, so a very near object stays RED.
- What D4 (alarm) must do with each zone:
  - RED and BLIND: alarm (with D4's debounce and hold time).
  - YELLOW: warning only, no alarm sound.
  - GREEN: nothing.
  - UNKNOWN never STARTS an alarm (there is no distance to judge). The project has no object
    tracking, so D4 cannot know whether an UNKNOWN box is the object that was RED. Rule, per
    camera: while the alarm is on, if a camera that gave a RED or BLIND detection since the
    alarm started now gives an UNKNOWN detection with reason "no ground hit", the hold timer
    restarts on that frame (the object may have moved into the part of the image D2 cannot
    place). UNKNOWN "too far" never restarts it. Otherwise the alarm clears when the hold time
    ends with no RED or BLIND detection. Shown to the driver as "seen, distance unknown".
    Because the rule is per camera, a different object on the same camera can also keep the
    alarm on: the safe side.
  - FAULT: never starts, keeps or clears an alarm; shown as "system fault: check the
    calibration" for as long as it happens.
- Drawing: `build_zone_rings(canvas, profile)` once per run, `draw_zone_rings(image, rings)` per
  frame: the red and yellow limits as lines (a rounded rectangle around the car, the pixels
  just inside each limit). `draw_zone_detections(image, canvas, results)`: one dot per detection
  with a position, in its zone colour (magenta = BLIND), a circle = cut at the bottom. Detections
  without a ground point (UNKNOWN, FAULT, and RED for a cut box without a ground hit) are not
  drawn; the caller lists them in text.

### Limits of the zones (say these in the report)
- A zone is only as good as the D2 distance (flat ground, bottom-centre guess, see above). The
  distance error is measured in D6; the 0.5 / 1.5 m defaults are not tuned on real data.
- The cut rule is one zone step, not a measured margin: a cut box at 10 m becomes YELLOW, even
  though it is probably not that close.
- The blind region (D5) is empty on data1 with the agreed settings (see D5 limits).
- Dark fisheye ring (D2 limit): between the visible lens circle and B4's lens limit there is a
  thin dark ring where B4 still gives a number, and it can be wrong. Fixed in D5: the demo and
  the check scripts give the `GroundPositioner` `max_fisheye_angle_deg` (see D2 above).
- A box without a ground hit that is NOT cut stays UNKNOWN and never starts an alarm, even if
  it is near (for example its bottom-centre in the outer corner of a fisheye image but the box
  not reaching the image bottom).

## Alarm (D4)
- Code: `detection/alarm.py` (`AlarmLevel`, `AlarmState`, `AlarmStateMachine`, `all_zone_results`,
  `most_dangerous`), `detection/alarm_track.py` (`LevelTrack`: debounce and hold of one level),
  settings in `detection/alarm_config.py` with `configs/alarm.json`.
- Input per frame: all D3 `ZoneResult`s of the frame and the `FrameSet.timestamp_ns` (frame time,
  never the computer clock). The time must go up (a repeated or backwards time is a ValueError).
  Feed ONLY frames where the detector ran: an empty list means "the detector ran and saw
  nothing", so it breaks a confirmation row. Frames skipped by "every Nth frame" are not fed.
  Output: an `AlarmState`: `level` (OFF, WARNING, ALARM; `alarm_on` = ALARM), `reason` (the
  detection behind the level: camera, class, zone, distance), `reason_timestamp_ns`, `holding`,
  `hold_restarted_by`, `faults` and `fault_cameras`. No sound and no UI here (E2 uses the state).
- Settings (`configs/alarm.json`, every key required, unknown keys refused, times finite and > 0):
  `confirm_frames` 2, `hold_s` 1.0, `max_gap_s` 1.0, `yellow_warning` true.
- Levels: ALARM = RED or BLIND, WARNING = YELLOW (if `yellow_warning`), OFF otherwise; the worst
  level wins. Each level has its own track with the same settings. A RED/BLIND frame also counts
  for the WARNING row, so an object moving closer (YELLOW, then RED) shows WARNING after 2 frames
  and ALARM one frame later, instead of starting from zero.
- Debounce: a level turns on after `confirm_frames` detector frames IN A ROW that show it. With
  the detector on every Nth frame the delay is N x confirm frames (data1, step 3: about 0.3 s).
- Hold: the level stays on while (frame time - last time seen) < `hold_s`; it turns off at the
  first frame where that is >= `hold_s` (last RED at 3.90 s, hold 1.0 s: still on at 4.80 s,
  off at 5.10 s). Measured in time, so irregular steps are fine.
- Long gap (data1: 1.834 s between frames 550 and 551): a gap of MORE than `max_gap_s` restarts
  an unfinished confirmation (frames before it are too old). An alarm that is on is not turned off
  by the gap itself: if the next frame sees RED it stays on, otherwise the hold has run out in
  frame time and it turns off at that frame.
- The same is true without a long gap: the hold is only checked at the frames that are fed. If
  one step is at least `hold_s` long and the frame after it sees RED again, the alarm simply
  stays on, without a new 2-frame confirmation (RED at 0 and 100 ms, nothing at 700 ms, RED at
  1300 ms: still on). This is the safe side and is kept on purpose.
- UNKNOWN rule (per camera, no tracking): UNKNOWN never turns a level on. While the ALARM is on,
  an UNKNOWN "no ground hit" on a camera that gave RED/BLIND since the confirming row started
  (the confirming frames count) restarts the hold. Only if the hold has not run out at that frame:
  after a long gap an UNKNOWN cannot bring back an alarm that already ended. "Too far" never.
- FAULT: in `faults` for exactly the frames where it happens (no debounce, no hold); it never
  starts, keeps or clears a level. Shown as "system fault: check the calibration".
- Reason: the most dangerous detection of the frame (`ZONE_RANK`, then the shortest distance; a
  RED without a distance counts as 0 m); while only the hold keeps the level on, the last one seen.
  A WARNING reason can be RED: the first RED frame after a YELLOW gives WARNING (the ALARM row
  is at 1), and its worst detection is that RED (data1 frame 755 with the test zones).
  `AlarmState` refuses contradictions (OFF with a reason, ALARM without one or with a YELLOW
  reason, a hold restart without ALARM, a non-FAULT in `faults`).

### Limits of the alarm (say these in the report)
- No tracking: the reason is "the worst detection", not "the same object"; a different object on
  the same camera can keep the alarm on through the UNKNOWN rule (the safe side).
- No upper limit on the UNKNOWN restart: as long as the camera that gave RED keeps giving an
  UNKNOWN "no ground hit" detection, the hold restarts every frame, so the alarm can stay on
  without end (checked: a keeper every 100 ms keeps it on for 60 s and more). A static false
  detection whose ray misses the ground can therefore keep the alarm on until it goes away, even
  if the real object left long ago. A cap (for example a longest time without a real RED/BLIND)
  would be a new decision and a new setting in `configs/alarm.json`; not added in D4.
- `confirm_frames` and `hold_s` are agreed values, not tuned; the alarm delay is measured in D6.
- WARNING shares the settings of ALARM; it cannot have its own numbers yet.

## Coverage and blind region (D5)
- Code: `detection/coverage.py` (`CoverageMap`, `build_coverage_map`, `camera_counts`,
  `seen_well_masks`, `distances_to_rectangle_m`), settings in `detection/coverage_config.py`
  with `configs/coverage.json`, lens checks in `geometry/lens_area.py`, drawing in
  `birdseye/blind_overlay.py`.
- Built ONCE per calibration and car: a grid of cells of `cell_size_m` (0.05 m) reaching
  `region_distance_m` + one cell around the car rectangle. The C1 warp maps of that grid give,
  for every cell centre, the raw pixel of each camera that sees it (`valid`, from B4).
- A camera sees a cell WELL when: B4 sees the cell centre, AND (fisheye) its raw pixel is at
  most `max_fisheye_angle_deg` (95) from the lens axis (the visible lens circle), AND the pixel
  is at least `image_border_margin_px` (10) inside every image edge. Exactly on a limit counts
  as seen.
- A ground point is BLIND when it is outside the car rectangle (distance > 0), at most
  `region_distance_m` (2.0 m, the limit itself included) from it, and its cell is seen well by
  NO camera. Farther points and points under or on the car are never BLIND (under the car is
  RED, D3). The cell centre decides for the whole cell.
- Plugged into D3: `classify_all(located, limits, coverage.is_blind)`. RED is still checked
  first, BLIND counts as RED in D4 (unchanged).
- Settings (`configs/coverage.json`, every key required, unknown keys refused):
  `max_fisheye_angle_deg` (0 to 180, also used by D2), `image_border_margin_px` (>= 0),
  `region_distance_m` (0 to 20), `cell_size_m` (0 to `region_distance_m`).
- Demo: `scripts/run_demo.py` always uses the blind region for the zones; `--show-blind` also
  tints it magenta on the bird's-eye view. `scripts/show_zones.py` and
  `scripts/show_alarm_timeline.py` use the blind region too (`--coverage-config`).
- Check: `scripts/show_coverage.py` tints the bird's-eye by camera count (red 0, yellow 1,
  green 2+) and the blind region magenta, and prints the areas (images outside the repo).

### Limits of the blind region (say these in the report)
- The car body is not modelled (flat ground, as C1): ground hidden behind the bumper or a door
  mirror still counts as seen. Real blind spots near a car come mostly from the body, so this
  region can be smaller than the real one.
- Tall objects are not modelled either: ground behind a pillar or a parked car counts as seen.
- On data1 the blind region is EMPTY with the agreed settings (95 degrees, 10 px, 2 m): every
  cell within 2 m of the car is seen well by at least one camera (13.4 m2 by one camera,
  26.5 m2 by two or more). Even 85 degrees left it empty. So BLIND is not seen on data1; it is
  checked by the unit tests and by a strict test setting (60 degrees, not committed: 6.7 m2
  blind, wedges at the 4 car corners on frame 700).
- A detection only has a ground point if some camera saw it, so in practice BLIND means "seen
  only at the lens edge or the image border", not "not seen at all".
- One lens-circle angle for all cameras (no per-camera value yet). The image sharpness (pixels
  per meter of ground) is not part of "seen well".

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
- D3 DONE (2026-12-18): `detection/zones.py`, `vehicle/zone_distances.py` (optional `zones`
  block in the vehicle profile, schema_version stays 1), `birdseye/zone_overlay.py`. See
  "Safety zones (D3)" above for the rules, the blind-zone hook and what D4 must do with UNKNOWN.
  Tests: every limit just inside, exactly on and just outside (defaults and a profile block),
  the zone order, the cut rule, UNKNOWN / FAULT / RED for each "no position" reason, refused
  contradicting ZoneResults, the blind hook with a fake region (and non-bool answers), old
  profile files. PR #22 review fixes: cut + no ground hit = RED, FAULT zone, ZoneResult
  checks, `ZONE_RANK`, strict blind answer, profile `zones` type check, `--out=PATH`.
  Check: `scripts/show_zones.py` (D1 + D2 + D3 on data1, zone lines and coloured dots on the
  C1/C2/C3 bird's-eye, images outside the repo). Frames 700 and 790, 640 px: 9 boxes, all GREEN
  with the default limits (the nearest is the parked car behind-left in frame 790 at 1.70 m, just
  past yellow 1.5 m); none cut, none UNKNOWN. With a test profile (red 2.0, yellow 3.0 m, not
  committed) the same frame 790 gives RED (1.70 m), YELLOW (2.58 m) and GREEN dots in the right
  colours. data1 has no people, so near people are checked with Blender scenes (module G).
- D4 DONE (2026-12-18): `detection/alarm.py`, `detection/alarm_track.py`,
  `detection/alarm_config.py`, `configs/alarm.json`. See "Alarm (D4)" above. Tests with
  hand-worked times: one RED frame (flicker), confirmation, hold, same-camera UNKNOWN restart,
  "too far" and other-camera UNKNOWN (no restart), UNKNOWN alone, FAULT, BLIND = RED, YELLOW
  warning, irregular steps, a 1.834 s gap, bad times and settings. The sound moved to E2.
  Check: `scripts/show_alarm_timeline.py` (D1 + D2 + D3 + D4 on data1, one line per frame,
  bird's-eye image at each level change, outside the repo). Frames 650 to 800, every 3rd frame,
  640 px, Soban's laptop: default zones: 51 frames all OFF (one single YELLOW frame at 758 did not
  give a warning: debounce), 71 s (1.3 s per frame of 4 cameras). With a test profile (red 2.0,
  yellow 3.0 m, not committed): WARNING at 674, ALARM at 683 (left car 1.71 m), held to 698,
  WARNING at 701, OFF at 740, WARNING at 755, ALARM 758 to 800; 63 s. Frames 545 to 556 (the
  1.834 s gap): no error, all OFF (nothing near), so the gap rules are checked by the unit tests.
- PR #23 review fixes: the endless-hold limit and the "hold only checked at fed frames" note
  above, "feed only detector frames", inputs checked before the frame time is saved,
  `AlarmState` self-check, `hold_s` / `max_gap_s` at most 3600 s.
- D5 DONE (2026-12-20): `detection/coverage.py`, `detection/coverage_config.py`,
  `configs/coverage.json`, `geometry/lens_area.py`, `birdseye/blind_overlay.py`; D2 lens circle
  (`max_fisheye_angle_deg`); demo `--show-blind`. See "Coverage and blind region (D5)" above.
  Tests with a fake straight-down pinhole and fisheye: a point the camera sees is not blind, a
  point no camera sees is blind, the 10 px margin, the lens circle, under the car, the 2 m
  limit, the D3 hook gives BLIND and leaves every other zone unchanged; D2: a dark-ring pixel
  is refused (cut stays cut), inside the circle and pinhole unchanged.
  Check: `scripts/show_coverage.py` on data1 frame 700: blind 0.00 m2 within 2 m, sides seen
  by one camera, front and back by two or more.
  Re-run of the D2, D3 and D4 check scripts with the lens circle and the blind region: frames
  700 and 790 give the same 9 positions and zones as above; the D4 timelines (frames 650 to 800,
  default and test zones; frames 545 to 556) give the same levels on the same frames. Only
  frame 665 changed: one wrong far point became UNKNOWN (see D2 above).
- Next task: D6 (evaluation script, needs the Blender ground truth from module G)
- Notes / blockers: none. Left for later: move
  `CUT_AT_BOTTOM_TOLERANCE_PX` (1 pixel) to `configs/detection.json` only if D6 shows it matters.
