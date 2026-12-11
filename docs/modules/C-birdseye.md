# Module C: Bird's-eye view and smart seam (features F2, F3)

**Purpose:** join the 4 undistorted camera images into one top view and keep tall objects from being cut at seams.
**Code:** `src/safeview360/birdseye/`.
**Depends on:** B1, B2, B4 (calibration and ground projection), A1. C5 also needs D1 and D2 (detections on the ground).

## Background
The ground warp assumes everything lies on the ground. Tall objects are stretched in different directions by
neighbouring cameras, so near a seam they appear twice, cut, or vanish. In the overlap between two cameras the
software picks a seam: one camera is shown on one side, the other on the other side. Smart seam rotates that line inside
the overlap so a tall object falls fully on one side.

## Tasks
| ID | Task | Done when | Status |
|---|---|---|---|
| C1 | Per-camera ground warp into a common bird's-eye canvas (scale from config). Pixels outside a camera's view stay empty | Image of each camera placed correctly; test with synthetic calibration | TODO |
| C2 | Fixed-seam stitch: a fixed seam angle per corner and a short blend | Full bird's-eye image from `data1`; compare by eye with the dataset `BEV` image | TODO |
| C3 | Car icon at the right size from `VehicleProfile`, scale bar, and pixel/meter helpers | Car size matches the profile | TODO |
| C4 | Make the seam a parameter (angle inside the overlap per corner) and export the overlap region per corner | Test: changing the angle moves the seam | TODO |
| C5 | Smart seam: take objects on the ground, choose the angle that keeps each object fully on one camera's side, with limits, smoothing and a small delay to avoid flicker | Works on a Blender scene with an object placed on a seam | TODO |
| C6 | Comparison harness: run the SAME recorded frames through fixed and smart seam; write images and a metric "object visible near seam: yes/no" | Table for the report | TODO |

## Notes
- Smart seam must never depend on the stitched image for detection: detections come from raw frames (module D).
- Keep the seam algorithm in its own file (`seam_smart.py`) so it can be replaced.

## Status and next task
- Owner: unclaimed
- Next task: C1 (after B1, B2, B4 are DONE)
- Notes / blockers: none
