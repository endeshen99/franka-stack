# Wrist-camera scan -> primitives -> asset (built 2026-12-09)

What: put an object on the table, sweep the wrist camera round it, get a point cloud in the base frame, a first
primitive fit, scores an agent can refine against, and a scene asset at the measured pose.  Also a pose-only mode
(shape known, one view) for a controller's per-episode object pose.  Design discussion: the "scanning stack" thread
of 2026-12-09; the agent loop is in `real2sim/SCAN_AGENT.md`.

## Pieces

- `robot_server.py` op `rgbd(camera, noise)`: one RGB-D frame at native size with K and T_cam_base (sim: rendered;
  real: the SDK depth, the pose from the calibration, wrist = EE pose at capture through T_ee_cam).
- `scripts/scan_object.py capture`: shoulder view, then a ring of wrist viewpoints (default 5 at 32 cm from the
  centre, 55 deg elevation, plus one from above), straight-line moves through servo_pose at 1 cm / 2 deg a step,
  unreachable viewpoints skipped and listed.  Station only against the real arm (`--robot-run`).
- `real2sim/scan_pipeline.py`: depth-edge filter, per-camera minimum depth (the wrist camera sees its own fingers
  at 7-10 cm), table plane refined from the scan (offset and tilt against the touched plane: a calibration
  reading), object threshold at 4 sigma of the measured table noise (noise that clears a fixed threshold percolates
  into the object), density filter, grounded cluster nearest the centre, view consistency (median distance of each
  view's points to the others': the hand-eye check), summary with a radius profile, box / cylinder / sphere fit with
  Nelder-Mead refinement by mean point distance, height as the median of the top band, per-part colour, render
  scores (silhouette IoU, depth error per view), MJCF emit, drop/tilt check, pose-only.
- `tests/test_scan_object.py`: a clean 38 mm cube at 20 deg yaw and a 30 x 90 mm cylinder, emitted by the pipeline
  itself, placed in the twin and scanned with the depth-noise model.

## Sim results (depth noise on, sigma 2.2 mm at 0.3-0.4 m)

| object | truth | recovered |
|---|---|---|
| cube, half-size | 19.0 mm, yaw 20 deg | 19.3 / 19.2 / 18.8 mm, yaw 19.9 deg, centre within 1 mm |
| cube, pose-only from the shoulder view | centre, yaw 20 | within 7 mm, 17.5 deg |
| view consistency | exact poses | 0.4-0.6 mm |
| silhouette IoU, wrist views | | 0.85-0.91 (shoulder 0.64: 27 px of cube) |

The scene's own `red_cube` asset (a phone scan scaled per axis) is lumpy: its top surface varies by 7 mm and the
fit comes out 15-19 mm; it is not a reference object.

## First station session (the real acceptance test)

1. Cube on its tape mark, nothing else within 15 cm.  Server with the ZED Mini wrist camera; the scan needs no
   policy.  `scan_object.py capture --name cube_real --centre 0.4717 -0.084 --robot-run`, then fuse / fit / score.
2. Read, in this order: the view consistency (hand-eye quality: expect several mm, not several cm), the table
   offset and tilt against the touched plane (depth calibration), the cube size against 38 mm (set the tolerance
   from this first result), the pose against the mark.
3. If the consistency is poor, the wrist hand-eye is the thing to redo, not the shape.
4. Then the next objects (mug, dripper): hand-measure first (`real2sim/measure.md`), scan, let the agent refine
   per `real2sim/SCAN_AGENT.md`, emit with the measured mass.

## Known limits

- The real object mask for the silhouette score is the fused cloud's own pixels, so the IoU measures consistency
  with the capture, not independent truth; a segmentation model (PhysTwin's Grounding-SAM-2 step) is the upgrade
  when clutter arrives.
- Thin objects under ~1 cm fall below the noise-derived threshold.
- The principal point is taken as central in the render scores (the ZEDs are within a few px).
- Ring viewpoint 0 (between the object and the base) is usually unreachable at 32 cm; the far side is covered by
  the others and the top view.
