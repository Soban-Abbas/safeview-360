# Module A: Input and data

**Purpose:** give the rest of the system synchronized 4-camera frames from any source.
**Code:** `src/safeview360/io/`, `src/safeview360/core/` (shared types).
**Depends on:** P0-2.

## Tasks
| ID | Task | Done when | Status |
|---|---|---|---|
| A1 | `FrameSource` base class and `ImageSequenceSource` for the AVM-SLAM folder layout. Map Camera0..3 to LEFT/FRONT/RIGHT/BACK using a mapping given in a config (not hard-coded). Verify the mapping by viewing frames and write the result in `docs/DATASET.md`. | Iterating gives `FrameSet`s in time order; unit test with fake images | DONE |
| A2 | Sync check utility: confirm all four folders have the same timestamps; report gaps | Script prints a short report; test with fake data | DONE |
| A3 | `VideoFileSource`: 4 video files (any format OpenCV reads) with an optional per-camera time offset | Test with 4 tiny generated videos | TODO |
| A4 | `LiveCameraSource` for 4 USB cameras by device index (design and interface only; test with a fake camera). Not needed for the demo | Interface done, documented | TODO |
| A5 | Dev mode: resize factor, every-Nth-frame, start/end frame, single-camera mode (for the 4 GB laptop) | Options on all sources; tested | TODO |
| A6 | `scripts/view_cameras.py`: show the 4 cameras in a 2x2 grid with timestamps | Runs on `data1` | DONE |

## Notes
- Frames are BGR `numpy` arrays (OpenCV convention).
- Never load all frames into memory. Read one `FrameSet` at a time.

## Status and next task
- Owner: Soban
- A1 DONE (PR #8): `FrameSource`, `ImageSequenceSource`, config `configs/avm_slam_data1.json`,
  `scripts/check_camera_mapping.py`. Camera mapping confirmed by Soban on 2026-12-16 (see `docs/DATASET.md`).
- A2 DONE (PR #9): `io/sync_check.py` (per-camera counts, first/last name, missing names, median step,
  biggest gaps, in-sync result; file names only) and `scripts/check_sync.py`.
  Folder scan shared with `ImageSequenceSource` via `index_camera_folders`.
  Result on `data1`: all 4 cameras in sync (1,426 frames each, 0 missing), median step 0.100 s,
  biggest gap 1.834 s between frame 550 and 551 (seconds assume file names are ns).
- A6 DONE (PR #10): `ui/camera_grid.py` (`build_camera_grid`: FrameSet -> one 2x2 image with camera
  labels and an info bar; `format_frame_info`: frame index, file-name number, seconds since start)
  and `scripts/view_cameras.py` (space pause, q/Esc quit, a/d or arrows one frame when paused,
  `--root --config --scale --start --fps --step`). Added `ImageSequenceSource.frame_set_at(i)` so the
  viewer can step back while holding one FrameSet in memory.
  Checked on `data1` without a window: one frame read and drawn in about 0.11 s at `--scale 0.25`
  (640x526 image); key handling tested with simulated key presses; `--fps` is an upper limit
  (about 7-8 fps on Soban's laptop instead of 10).
  Real window checked by Soban on 2026-12-16 on `data1`: playback with FRONT/BACK/LEFT/RIGHT
  tiles, space pause/play, a/d and Left/Right step one frame when paused, q quits.
  Step keys do nothing while playing (by design). Closing with the X button was not reported.
- Later (from the PR #10 review): move `NS_PER_SECOND` from `io/sync_check.py` to `core/`.
- Module A Phase 1 tasks (A1, A2, A6) are done. Next task: B1 in `docs/modules/`, following the
  Phase 1 order in `docs/PLAN.md`. A3, A4, A5 stay TODO for later phases.
- Notes / blockers: the 13-digit file-name number is likely nanoseconds, not confirmed (see `docs/DATASET.md`);
  `name_to_ns_factor` in the config (default 1) turns it into `timestamp_ns`.
