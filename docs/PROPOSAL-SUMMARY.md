# PROPOSAL SUMMARY (signed by supervisor, dated 26-11-2026)

Short version of the official FYP proposal so that every agent and member knows the original promises.
If this file and the proposal disagree, the proposal wins; tell the maintainer.

- Title: SafeView-360. Department of Software Engineering, Faculty of Computing and IT, IIUI.
- Members: M. Soban Abbas, M. Huzaifa, M. Abdullah Hassan. Supervisor: Mr. Shakir Rasheed Khan Khattak.
- Category: own idea, product-oriented prototype (software plus low-cost hardware).
- SDGs (indirect link only): SDG 3 target 3.6 and SDG 11 target 11.2. We do NOT claim the prototype saves lives.

## Idea
A low-cost, retrofit 360° surround-view driver-assistance system for cars without one.
Four wide-angle cameras feed a laptop. Software builds a live bird's-eye view, detects people and vehicles,
and sounds an alarm in a danger zone. It also supports parking.
Special focus: tall objects (people, poles) are cut or disappear near the seams where two camera images join.
The system moves the seam to keep them visible, and runs detection on the ORIGINAL camera frames so an alarm
works even if the object is hidden at a seam in the stitched view.

## Objectives
1. Live 360° top view from four cameras on one laptop, with guided one-time setup and calibration.
2. Reduce cutting/disappearing of tall objects near seams (smart seam).
3. Detect people, bicycles/motorbikes and vehicles on each original frame; alarm when an object enters the red zone or a blind spot.
4. Low-speed parking support: auto camera switching, guide lines, a few fixed-angle views, optional empty parking space suggestion.
5. Evaluate against a fixed-seam baseline: object visibility near seams, alert accuracy, false alarms, alert delay, frame rate, distance error.
6. Keep hardware low-cost (four cameras and a laptop) and report the total cost.

## Features and priority
F1 guided setup and calibration (SHALL), F2 bird's-eye view (SHALL), F3 smart seam (SHALL),
F4 detection and danger-zone alarm (SHALL), F5 auto camera switch by button/key (SHALL),
F6 parking guide lines (SHOULD), F7 fixed-angle views (SHOULD), F8 parking space suggestion (MAY).

## Scope: not included
- Recording while parked (sentry mode), car battery power management.
- Steering-linked parking lines, ultrasonic distance sensors.
- Reading real gear/indicator signals from a car (reverse and forward are a button or key).
- Free-rotation 3D view, embedded board instead of laptop, any safety certification.
- Guaranteed night, fog or heavy-rain performance; exact centimetre distances (distances are approximate, report measured error).

## Approach in the proposal
OpenCV fisheye calibration (checkerboard plus floor pattern), ground-plane projection (homography), smart seam rotated
inside the overlap with smoothing, YOLOv8 small pretrained model (fine-tune only if needed), PyQt desktop UI, OpenGL for
fixed-angle views (bowl-shaped surface). Quality attributes: performance and accuracy are measured, not assumed;
setup should be possible for a non-expert; modular code in Git with a README and automated tests.

## Test plan (Appendix A)
Seam visibility (fixed vs smart, same recorded frames); alarm accuracy; alarm delay and fps; distance accuracy
(0.5 m, 1 m, 2 m); parking space check (if built); setup time and total cost.

## Honest claims
Not a new invention: the contribution is a low-cost working implementation, detection on original frames, a guided setup,
and measured results against a fixed-seam baseline. A driver aid, not a replacement for mirrors.

## What changed since the proposal (see docs/DECISIONS.md)
- No cameras or hardware are bought. Input is recorded data (a real 4-camera dataset) plus virtual Blender scenes.
- The calibration tool is still built (F1) and must work for any car and cameras; it is tested on virtual cameras.
- Supervisor said any video may be used as the stream (told by Soban; get written confirmation and keep it in the report).
- Tests happen mainly on dataset and virtual scenes instead of a model car with a floor grid.
