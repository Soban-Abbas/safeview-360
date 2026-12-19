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
| DEMO1 | End-to-end demo script (not the real UI): one OpenCV window with the stitched bird's-eye (C2, C3), zone rings and dots (D3), the D4 alarm bar, and the 4 raw cameras with D1 boxes; plays `data1`, detector on every Nth frame, optional mp4 outside the repo | Runs on `data1` 650 to 800 with default and test zones; layout tests | IN PROGRESS |
| E1 | PyQt6 app shell: main window, a worker thread that reads frames so the window never freezes, start/stop | Window shows the 4 camera feeds from a `FrameSource` | TODO |
| E2 | Driver view: bird's-eye image, boxes and zones drawn on it, alarm indicator (level, reason, system fault) from the D4 `AlarmState`, and the alarm sound behind a small interface (so tests use a fake) | Runs on `data1` with detection; sound test with a fake | TODO |
| E3 | Click a camera to show it full screen; back button | Works | TODO |
| E4 | F5 Auto switch: REVERSE button or key shows the enlarged back camera, FORWARD returns to the normal view (no real gear signal) | Works; test of the state logic | TODO |
| E5 | Installer wizard (car preset or custom, calibration steps, report) using the library API from B8 | Full flow on Blender data | TODO |
| E6 | F6 Parking guide lines in the reverse view, drawn on the ground from car width, rear overhang and distance marks (0.5, 1, 2 m), projected into the back camera with `GroundProjector` | Lines match known distances in a Blender scene | TODO |
| E7 | F7 Fixed-angle views (top, behind, left, right): map the four images on a bowl-shaped surface, a few preset virtual cameras, choose by button. Only when parked or in parking mode | Four views render | TODO |
| E8 | F8 (MAY) Parking space suggestion in the bird's-eye view: find painted lines, measure gap in meters, check nothing is inside, compare with car length and width plus margin, highlight green or red | Correct verdict for known gaps in Blender | TODO |

## Notes
- UI code stays thin. Logic lives in the other modules and is tested there.
- Keep every screen usable on a 1366 x 768 laptop screen.

## Status and next task
- Owner: Soban
- DEMO1 IN PROGRESS (2026-12-19): end-to-end demo script.
- Next task: E1
- Notes / blockers: none
