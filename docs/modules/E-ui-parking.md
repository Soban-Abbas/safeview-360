# Module E: UI and parking (features F5, F6, F7, F8 and the installer/driver screens)

**Purpose:** the desktop application that the installer and the driver use.
**Code:** `src/safeview360/ui/`, `parking/`, `views3d/`.
**Depends on:** P0-2. E2 needs C2 and D3. E5 needs B8, F1a and F1c (presets, custom car). E6 needs B4 and F1a.

## Screens
- **Installer wizard:** choose a car preset or "Custom car" (length, width), confirm camera mount positions,
  run the guided calibration (module B) and see the verification report.
- **Driver view:** bird's-eye view with car icon, detection boxes, zones, alarm indicator, buttons for single-camera
  full screen, reverse/forward, fixed-angle views, and parking space highlight.

## Tasks
| ID | Task | Done when | Status |
|---|---|---|---|
| DEMO1 | End-to-end demo script (not the real UI): one OpenCV window with the stitched bird's-eye (C2, C3), zone rings and dots (D3), the D4 alarm bar, and the 4 raw cameras with D1 boxes; plays `data1`, detector on every Nth frame, optional mp4 outside the repo | Runs on `data1` 650 to 800 with default and test zones; layout tests | DONE |
| E1 | PyQt6 app shell: main window, a worker thread that reads frames so the window never freezes, start/stop | Window shows the 4 camera feeds from a `FrameSource` | TODO |
| E2 | Driver view: bird's-eye image, boxes and zones drawn on it, alarm indicator (level, reason, system fault) from the D4 `AlarmState`, and the alarm sound behind a small interface (so tests use a fake) | Runs on `data1` with detection; sound test with a fake | TODO |
| E3 | Click a camera to show it full screen; back button | Works | TODO |
| E4 | F5 Auto switch: REVERSE button or key shows the enlarged back camera, FORWARD returns to the normal view (no real gear signal) | Works; test of the state logic | TODO |
| E5 | Installer wizard (car preset or custom, calibration steps, report) using the library API from B8 | Full flow on Blender data | TODO |
| E6 | F6 Parking guide lines in the reverse view, drawn on the ground from car width, rear overhang and distance marks (0.5, 1, 2 m), projected into the back camera with `GroundProjector` | Lines match known distances in a Blender scene | TODO |
| E7 | F7 Fixed-angle views (top, behind, left, right): map the four images on a bowl-shaped surface, a few preset virtual cameras, choose by button. Only when parked or in parking mode | Four views render | TODO |
| E8 | F8 (MAY) Parking space suggestion in the bird's-eye view: find painted lines, measure gap in meters, check nothing is inside, compare with car length and width plus margin, highlight green or red | Correct verdict for known gaps in Blender | TODO |

## End-to-end demo (DEMO1)
- Not the real UI (that is E1/E2 in PyQt). One OpenCV window: alarm bar on top (D4 level in
  colour, reason, frame number, time from the frame timestamps, "detections from frame N",
  system fault), the stitched bird's-eye view (C2 fixed seam, C3 car icon and scale bar, D3 zone
  lines and dots), and the 4 raw cameras in one column on the right with the D1 boxes in their
  zone colour.
- Code: `scripts/run_demo.py` (loop, video), `scripts/demo_window.py` (window, keys), drawing in `ui/demo_layout.py`
  (`demo_layout`, `draw_alarm_bar`, `camera_tile`, `compose_demo_frame`, and `describe_state` /
  `describe_result`, moved here from `scripts/show_alarm_timeline.py`, which now imports them).
- Run it (one command, from the repo root, after `pip install -e ".[detection]"`):

      python scripts/run_demo.py --root data/avm_slam/data1 --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json --start 650 --end 800 --step 3

  Keys: space = pause/play, right arrow or d = next frame, q or Esc = quit.
  Options: `--step N` (detector on every Nth frame; the frames between reuse the last
  detections and alarm state, which is fed ONLY on detector frames), `--imgsz 416` (detector
  input size, default from `configs/detection.json`), `--vehicle PATH` (another profile, for
  example a test profile with bigger zones so the alarm is seen on data1; never committed),
  `--video PATH.mp4` (every shown frame, speed from the data: about 10 fps on data1; refused
  inside the repo), `--no-window` (video only), `--fps`, `--view-height` (default 620 px:
  the picture is 718 x 676 px for data1, so it fits the about 700 px free between the title
  bar and the taskbar of a 1366 x 768 Windows laptop; the window can also be shrunk by hand).
- Speed: all bird's-eye tables and stitch weights are built once at the start. On Soban's
  laptop the detector takes about 1.3 to 1.4 s per frame of 4 cameras (640 px), so the window
  plays much slower than real time; the saved video plays at the real speed.

## Notes
- UI code stays thin. Logic lives in the other modules and is tested there.
- Keep every screen usable on a 1366 x 768 laptop screen.

## Status and next task
- Owner: Soban
- DEMO1 DONE (2026-12-19): `scripts/run_demo.py` and `ui/demo_layout.py`, see "End-to-end demo
  (DEMO1)" above. Tests: layout sizes, alarm bar text and colour per level, the reuse label,
  fault text, tile boxes, composition, option checks, keys, and a fake 4-frame run with a video.
  Check on data1 frames 650 to 800, every 3rd frame, 640 px, `--no-window --video`, Soban's
  laptop: default zones 151 frames (51 with the detector) in 110 s, all OFF; test profile (red
  2.0, yellow 3.0 m, not committed) 122 s, WARNING 674, ALARM 683, WARNING 701, OFF 740,
  WARNING 755, ALARM 758 to 800: the same as the D4 timeline. Limit seen: the ALARM
  reason from 758 is a "bus" box on the left camera that is a pillar (a D1 false label, checked
  in the PR #24 review); a parked car at 1.9 m on the same side is RED too.
- PR #24 review fixes: closing the window while paused quits (it used to spin at 100% CPU),
  `--end` past the data is refused, setup errors are one short line and the model loads last,
  default picture 718 x 676 px and a resizable window, the system fault comes first on the bar
  in a red box, window and keys moved to `scripts/demo_window.py`. Re-run after the fixes:
  default zones 110 s all OFF, test profile 109 s with the same levels as above.
- Next task: E1
- Notes / blockers: none
