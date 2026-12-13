# Scanning from a single wrist camera with known poses (plan, 2026-12-12)

Why: the existing scan pipeline (`notes/scan_pipeline.md`) consumes RGB-D from the wrist ZED Mini.  Most robots
and most datasets have one wrist RGB camera and no depth; what they do have is the camera pose per frame from the
arm's kinematics and the hand-eye calibration.  A known-pose multi-view depth stage in front of the existing
fuse -> fit -> emit stages makes the scan work for any arm with one camera, which the embodiment-independent plan
needs.  The recorded teleop episodes store RGB only (ZED 2i left eye as "shoulder", wrist at 640x480) and no depth,
so they cannot go through the pipeline as it is.

Decisions (Ende, 2026-12-12): record the dripper, mug and kettle fresh and slowly, saving both eyes and depth (the
old cube episodes are poor material: low texture, not recorded for this); fidelity target is primitives for physics
(the student reads point clouds from the twin, a visual reconstruction buys nothing yet); GPU is nt-box with a small
model first, Lambda only if a splat route becomes necessary.  This does not block the grasp work.

## Build order

1. **Extractor** (no new dependencies): wrist frames + flange pose per frame (joint state through the kinematics) +
   hand-eye transform -> the view format `real2sim/scan_pipeline.load_views` reads, minus depth.  Segment selection:
   gripper empty, scene static (approach phase), enough wrist travel and angle spread.  Timing alignment of image
   and joint reading matters as much as pose accuracy while the arm moves: record slow approaches or pause per view.
2. **Stereo first**: run a learned stereo matcher (FoundationStereo, Wen 2025) on the ZED Mini's two images; likely
   better than the built-in depth on low-texture and shiny objects, and the reference the monocular route is
   validated against.  Needs the recorder to save both eyes.
3. **Known-pose multi-view depth**: candidates MapAnything (Keetha 2025; images + optional intrinsics, poses, depth;
   metric output), Depth Anything 3 (Lin 2025; any number of views, with or without poses), MVSAnywhere (Izquierdo
   2025; classic MVS design, zero-shot) as the fallback.  To check before depending on one: licence (several ship
   non-commercial weights), memory on the 8 GB RTX 5060 (cap views per scan or use a small variant), Python 3.14
   support (expect a separate older-Python environment), whether given poses are refined or taken as exact.
   Repositories and licences (checked 2026-12-12 by reading READMEs and licence headers, nothing installed):
   | Model | Repository | Licence | Notes |
   | --- | --- | --- | --- |
   | MapAnything | `facebookresearch/map-anything` | Apache 2.0 code; use the Apache checkpoint `facebook/map-anything-apache` (a flag selects it) | **first choice**: README has images + intrinsics + poses as a worked example; poses are camera-to-world in OpenCV axes (x right, y down, z forward); has a memory-saving mode with a views-per-pass setting; commit 2026-12-11 |
   | Depth Anything 3 | `ByteDance-Seed/Depth-Anything-3` | Apache 2.0 code; largest models CC BY-NC, pick an Apache size | second choice; pose-conditioned depth listed; Python >= 3.10 |
   | MVSAnywhere | `nianticlabs/mvsanywhere` | non-commercial | fallback; extrinsics are world-to-camera, the opposite of MapAnything: separate conversion code |
   | FoundationStereo | `NVlabs/FoundationStereo` | NVIDIA licence, read before relying on it | for the stereo pair only; tested on 3090-class cards, 8 GB uncertain |
   The most likely first bug is the pose convention: the hand-eye output (base <- flange <- camera) must be converted
   to camera-to-world in OpenCV axes for MapAnything.  None of the READMEs mention Python 3.14: separate environment.
4. Validation on this station: the same recordings through ZED depth, learned stereo and the monocular route;
   compare primitives and poses against the sim-cube bar (half-size within ~1 mm, yaw within ~1 deg).

## Recorder change to make now

Save depth (and both eyes) at capture time in `recorder.py`; the server's `rgbd` op already serves it.  Every
future teleop episode is then also a scan, with no reconstruction step.

## First results (2026-12-12, MapAnything apache, nt-box RTX 5060 8 GB, `~/.venv_scan`)

Mechanics work: 25 views at 640x360 in 7 s, 1280x720 in 2.5 s for 6 views, well inside 8 GB.  Code:
`real2sim/episode_views.py` (LeRobot episode -> views; the camera pose is the recorded TCP pose x the hand-eye
transform; `observation.eef_9d` is the flange, 10 cm off, a first-run bug) and `real2sim/mono_depth.py` (predict,
compare against reference depth, plane check against the table).

Accuracy is not there yet.  The model uses the given poses (without them the scale is 27x off) but only as soft input:
its output world frame is its first view, its camera baselines come out 20-70 % short while its depth comes out
25-50 % long (sim sweep with true depth), so no single rescale fixes both.  On three recorded cube episodes (wrist
camera pointing down, 75 cm of travel but only 3-7 deg of rotation, plain table) the predicted table lies 8-22 cm below
the real one, worse the lower the camera; under 15 % of points fall within 2 cm of the plane.  The sim sweep also had
no object in view (the bench scene attaches the cube under another name; `place --object cube` failed).

Next options, in the order to try: (1) Depth Anything 3 with poses (second choice in the table above), to see whether
it holds given poses fixed; (2) classical plane-sweep / patch-match stereo with the poses fixed (COLMAP with known
poses), which cannot drift in scale; (3) fresh slow recordings with rotation (orbit the object, not only translate).
