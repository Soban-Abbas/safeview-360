# DECISIONS LOG

One line per decision, newest at the bottom. Format: `date | decision | reason | who`.
Rule: if a decision changes, add a NEW line (do not delete the old one) in the same pull request.
Agents: when the team decides something that changes the plan, add it here.

| Date | Decision | Reason | Who |
|---|---|---|---|
| 2026-11-26 | Proposal submitted and signed by the supervisor | FYP requirement | team |
| 2026-12-02 | Do not buy cameras or any hardware | No budget | Soban |
| 2026-12 | Use recorded 4-camera data as the input stream instead of live cameras | Supervisor agreed any video can be used (verbal, get it in writing) | Soban |
| 2026-12 | Real data: AVM-SLAM `data1`; virtual data: Blender scenes | Dataset has no people, parking lines or objects on seams; Blender gives ground truth | Soban |
| 2026-12 | System must be camera-agnostic: frame sources, our own calibration file, vehicle profiles | Must work for any car and cameras, not only this dataset | Soban |
| 2026-12 | Build our own calibration tool (checkerboard and ground markers); test it on Blender renders; do not claim real-camera calibration | Honest claims; cannot record real data | Soban |
| 2026-12 | Car profiles: 5 to 10 presets plus "Custom car"; calibration refines camera positions | A full all-cars database is not needed | Soban |
| 2026-12 | Detection: pretrained YOLOv8 small, no training first | Enough for people and vehicles; fine-tune only if poor | Soban |
| 2026-12 | Work split by MODULE (A, B, C, D, E, G), owner written in the module file | Any member can take a module | Soban |
| 2026-12 | Code is written by AI agents (OpenCode); the maintainer reviews every PR with Claude | Team plan | Soban |
| 2026-12-11 | New public repo `safeview-360`; `main` protected; one branch and PR per task; merge commits; only the maintainer approves (CODEOWNERS) | Full commit and review history for the presentation | Soban |
| 2026-12-11 | Dev mode for the 4 GB laptop; heavy runs and the final demo on the 16 GB laptop | Hardware limits | Soban |
| 2026-12-16 | Only Soban is coding for now; Soban owns all modules | Team situation | Soban |
| 2026-12-16 | Configs are JSON only (`core/config.py`); YAML can be added later if needed | Avoids an extra dependency | Soban |
| 2026-12-16 | Calibration file: JSON, schema_version 1; camera frame is OpenCV (x right, y down, z forward); `T_vehicle_camera` maps camera points into the vehicle frame | One fixed convention for importers (B2) and projection (B4) | Soban (B1) |
| 2026-12-16 | Camera convention confirmed by the dataset: AVM-SLAM `Extrinsics` are camera-from-vehicle in meters, lens is OpenCV fisheye, dataset vehicle frame = ours (origin on the ground at the car centre); the importer inverts to `T_vehicle_camera` | Checked by `scripts/investigate_stitch.py` (our BEV matches the reference BEV, score 0.90) | Soban (B2) |
| 2026-12-16 | `data1` contains painted parking slots, so F6 (guide lines) and F8 (parking space) can also be tested on real data | Seen in the reference BEV (around frame 700); corrects the earlier note in docs/DATASET.md | Soban (B2) |
| 2026-12-16 | Undistort lives in `geometry/undistort.py`; its output is a pinhole image with `K_new` = lens focal x `focal_scale` and centred principal point; maps are built once per camera | Same helper for every lens and car; module C reuses the maps | Soban (B3) |
| 2026-12-16 | GroundProjector returns None (one point) or NaN rows (arrays) when there is no honest answer: above the horizon, behind the camera, beyond the lens formula limit (fisheye and pinhole: where the distortion stops growing fast), outside the image (unless `allow_outside_image`) | Never give a wrong number; callers check one thing | Soban (B4) |
| 2026-12-16 | Fisheye pixel <-> ray uses our own formula (same as OpenCV fisheye) instead of `cv2.fisheye.projectPoints/undistortPoints`; valid up to where the lens formula stops growing fast (slope 0.1) | OpenCV's point functions break at 90 degrees; the ground along the car side is seen at 90 to 116 degrees | Soban (B4) |
| 2026-12-16 | Bird's-eye warp goes straight from the raw image: canvas pixel -> ground point -> raw pixel with `GroundProjector`, one lookup table per camera and one `cv2.remap` per frame; the undistort helper is not used for the warp | One resampling (sharper); a straight-line image cannot show the ground the fisheye sees at 90 degrees or more beside the car | Soban (C1) |
| 2026-12-16 | Bird's-eye canvas config `configs/birdseye.json`: `pixels_per_meter`, `x_range_m`, `y_range_m` in the vehicle frame; image is forward up, top-left pixel = ground corner (x_min, y_max), pixel centres at +0.5 pixel | One fixed convention for C2 to C6 and the UI | Soban (C1) |
| 2026-12-16 | Fixed seams start at the car corners (point per corner in `configs/seam_fixed.json`) and go outward at an angle per corner; C4/C5 rotate the seam around that corner | Usual surround-view layout; the seam never crosses the car side | Soban (C2) |
| 2026-12-16 | Seam settings live in their own config `configs/seam_fixed.json` (corners, angles, `blend_width_m`); the canvas config stays unchanged | Canvas and seams change for different reasons; C1 loader untouched | Soban (C2) |
| 2026-12-16 | Stitch = one owner camera per pixel plus a linear blend only in a narrow band centred on each seam; weights use the valid masks and fall back to the nearest valid camera, built once per run | Simple, testable, no black holes where any camera sees | Soban (C2) |
| 2026-12-16 | F1a (`VehicleProfile`) moves into Phase 1, before C3; C3 lists F1a as a dependency | C3 draws the car from `VehicleProfile`; the start protocol picks tasks by their listed dependencies | Soban (C2 review) |
| 2026-12-16 | F1a split: F1a = `VehicleProfile` schema, loader, validator, saver and one `data1` example; the 5 to 10 presets and the "custom car" builder move to a new task F1c (Phase 3, before E5) | Keep the PR small; C3 needs only the schema | Soban (F1a) |
| 2026-12-16 | Vehicle profile: JSON, schema_version 1, meters, vehicle frame origin = footprint centre; `height_m` and `track_width_m` optional (null = unknown, never invented); front overhang + wheelbase + rear overhang = length within 0.005 m | Car-agnostic; the dataset gives no height; a sum check catches wrong numbers like the stitch.json rear overhang | Soban (F1a) |
| 2026-12-16 | `zones` and `suggested_camera_mounts` are not in profile schema 1; D3 and F1b add them when needed; the seam corners in `configs/seam_fixed.json` are linked to the profile in a later task | Only add fields when a task uses them | Soban (F1a) |
| 2026-12-16 | `data1` car profile uses `param.yaml` (rear overhang 0.979 m), not `stitch.json` (0.900 m) | `param.yaml` adds up to the length | Soban (F1a) |
| 2026-12-17 | Car icon on the bird's-eye covers EXACTLY the profile footprint (canvas pixels whose centre is inside `footprint_corners_m()`), no extra margin; generic shapes drawn in code, sized as parts of the profile length and width | Size must follow any car and scale; no copyrighted car picture; the stretched car body outside the footprint is a documented limit, not hidden by a bigger icon | Soban (C3) |
| 2026-12-17 | Canvas pixel/meter helpers use edge-based pixel positions: `ground_to_pixel` gives (u, v) from the top-left image edge, pixel centre = integer + 0.5 (same as `pixel_centres_to_ground`) | One convention for every overlay (icon, scale bar, later zones and guide lines) | Soban (C3) |
| 2026-12-17 | Car icon wheel hints are always drawn at the body sides at the profile's axle positions; `track_width_m` is not used by the icon | Only the strip outside the body shows; wheels at the true track width are hidden under the body; the icon is only a picture, not a measurement | Soban (C3 review) |
| 2026-12-17 | C4 only makes the seam angle a parameter and reports the overlap and allowed angles; choosing the angle stays in C5 | Follows the module C spec; the seam can be tested without detections | Soban (C4) |
| 2026-12-17 | A seam may only have an angle where both neighbouring cameras see the whole seam line (up to `seam_length_m`) and every angle between it and the fixed angle is allowed too; settings in their own file `configs/seam_overlap.json`; without overlap only the fixed angle is left | The seam never jumps over a blind area; the fixed seam stays the fallback; `configs/seam_fixed.json` is unchanged | Soban (C4) |
| 2026-12-17 | When one seam turns, only the weights around that corner are rebuilt, with the same functions as the fixed stitch | About 4 times faster than a full rebuild, and the same angle gives the same picture (fair fixed vs smart comparison) | Soban (C4) |
