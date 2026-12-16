# Module A: Input and data

**Purpose:** give the rest of the system synchronized 4-camera frames from any source.
**Code:** `src/safeview360/io/`, `src/safeview360/core/` (shared types).
**Depends on:** P0-2.

## Tasks
| ID | Task | Done when | Status |
|---|---|---|---|
| A1 | `FrameSource` base class and `ImageSequenceSource` for the AVM-SLAM folder layout. Map Camera0..3 to LEFT/FRONT/RIGHT/BACK using a mapping given in a config (not hard-coded). Verify the mapping by viewing frames and write the result in `docs/DATASET.md`. | Iterating gives `FrameSet`s in time order; unit test with fake images | DONE |
| A2 | Sync check utility: confirm all four folders have the same timestamps; report gaps | Script prints a short report; test with fake data | TODO |
| A3 | `VideoFileSource`: 4 video files (any format OpenCV reads) with an optional per-camera time offset | Test with 4 tiny generated videos | TODO |
| A4 | `LiveCameraSource` for 4 USB cameras by device index (design and interface only; test with a fake camera). Not needed for the demo | Interface done, documented | TODO |
| A5 | Dev mode: resize factor, every-Nth-frame, start/end frame, single-camera mode (for the 4 GB laptop) | Options on all sources; tested | TODO |
| A6 | `scripts/view_cameras.py`: show the 4 cameras in a 2x2 grid with timestamps | Runs on `data1` | TODO |

## Notes
- Frames are BGR `numpy` arrays (OpenCV convention).
- Never load all frames into memory. Read one `FrameSet` at a time.

## Status and next task
- Owner: Soban
- A1 DONE (PR #8): `FrameSource`, `ImageSequenceSource`, config `configs/avm_slam_data1.json`,
  `scripts/check_camera_mapping.py`. Camera mapping confirmed by Soban on 2026-12-16 (see `docs/DATASET.md`).
- Next task: A2 (sync check utility). Note: A1 already reports names missing in some camera
  (`ImageSequenceSource.missing_names`); A2 can reuse `io/frame_index.py`.
  In `data1` the biggest step between frames is 1.83 s (a real gap), so A2 should report it.
- Notes / blockers: the 13-digit file-name number is likely nanoseconds, not confirmed (see `docs/DATASET.md`);
  `name_to_ns_factor` in the config (default 1) turns it into `timestamp_ns`.
