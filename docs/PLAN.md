# PLAN

Priority labels follow the proposal: **SHALL** (committed), **SHOULD** (after the core works),
**MAY** (only if time remains). The system is a driver aid; it does not replace mirrors.

## Proposal features
| ID | Feature | Priority | Module |
|---|---|---|---|
| F1 | Guided setup and calibration (own tool, any car) | SHALL | B |
| F2 | 360° bird's-eye view | SHALL | C |
| F3 | Smart seam adjustment | SHALL | C |
| F4 | Object detection and danger-zone alarm | SHALL | D |
| F5 | Auto camera switch (reverse / forward by button or key) | SHALL | E |
| F6 | Parking guide lines | SHOULD | E |
| F7 | Fixed-angle views | SHOULD | E |
| F8 | Parking space suggestion | MAY | E |

## Data strategy (decided)
- Real data: AVM-SLAM `data1` for stitching, seam behaviour and guide lines.
- Virtual data (Blender, module G): calibration tests, people/vehicles for detection and alarm,
  objects on seams, painted parking spaces, known ground-truth distances, two different car sizes.
- Inputs are never hard-wired: see `docs/ARCHITECTURE.md`.

## Order of work
1. **Phase 0, foundation:** P0-1 project scaffold; P0-2 core types and config. Everyone waits for these.
2. **Phase 1, minimum working demo:** A1, A2, A6 -> B1, B2, B4 -> C1, C2, F1a, C3 -> D1, D2, D3, D4 -> DEMO1 -> E1, E2.
   DEMO1 = end-to-end demo script in one OpenCV window (module E spec), before the PyQt app.
   Result: live bird's-eye view from the dataset, detection with alarm, in a window.
3. **Phase 2:** G1 to G3 (Blender scenes) -> B5 to B9 (own calibration tool, tested on virtual data) -> C4 to C6 (smart seam and comparison).
4. **Phase 3:** F1c (car presets, custom car), E3 to E7 (UI features, guide lines, fixed-angle views), D5 to D6.
5. **Phase 4 (MAY):** E8 parking space; D7 fine-tuning if detection is poor; vehicle preset list growth.
6. **Always:** tests, evaluation tables, documentation, poster.

Modules A, B and D1 to D3 can start in parallel after P0.

## Phase 0 tasks (done by whoever starts first; tell the maintainer)
- **P0-1** Scaffold: `pyproject.toml` (Python >= 3.10, src layout, extras `dev` with pytest and ruff),
  empty packages with `__init__.py` as in ARCHITECTURE, `tests/` skeleton, a GitHub Actions workflow
  running `ruff check .` and `pytest`, update README quick start. Status: DONE (merged in PR #3)
- **P0-2** `core/`: `CameraId`, `FrameSet`, config loader (JSON), logging setup, with tests. Status: DONE (merged in PR #7)

## Evaluation (from proposal Appendix A)
| Test | Measure | Data |
|---|---|---|
| Seam visibility | how often a tall object stays visible near seams: fixed vs smart seam | Blender objects on seams + dataset |
| Alarm accuracy | correct alarms, misses, false alarms | Blender |
| Alarm delay and speed | time from entering a zone to alarm; fps | timestamps on the 16 GB laptop |
| Distance accuracy | error of zone distances at 0.5, 1, 2 m | Blender ground truth |
| Parking space check | correct green/red for known gaps | Blender |
| Setup and cost | setup time; hardware cost | stopwatch; cost table (cameras not bought: report this honestly) |

## Honest claims for the report and viva
- Calibration tool tested on virtual cameras (Blender), not on real cameras. Stitching tested on a real dataset.
- Not claimed: night, fog, heavy rain, exact centimetre distances, any car without limits.
- Limits: 4 cameras with overlapping views, mostly flat ground.

## Weekly routine
Each member: pick the first TODO task in their module, one PR per task, update "Status and next task".
Maintainer: review PRs (with Claude), comment exact problems, re-review after fixes, merge.
