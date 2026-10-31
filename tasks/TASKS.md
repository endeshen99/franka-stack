# Tasks

Conventions: robot base frame = world origin; +x away from the base
connectors (logo side), +z up. Poses in meters. One "evaluation" = N
trials with independent resets; success rate = successes / N.

Cell layout (robot.py, measured 2026-10-30): the usable tabletop is the rectangle
x -0.20..0.38, y -0.10..0.60 (TABLE_X x TABLE_Y) at z = TABLE_Z (0 until measured);
the sim table is built to the same extents, so "fell off the table" means the same
in both worlds. Tasks lay their objects out in the WORKSPACE frame = base frame
yawed by WORKSPACE_YAW = 77.5 deg about z ("forward" along the yaw, "lateral" to
its left), at the nominal reach WORKSPACE_REACH = 0.405 m; HOME_Q turns joint 1 by
the same yaw so the arm faces the box at home. Chosen by scripts/workspace_layout.py:
the full randomised cube+target box (and cup_on_scale's box) keeps >= 8.2 cm from
every table edge (>= 3 cm required). Base-frame positions below are
workspace_to_base(forward, lateral). The ChArUco board sits at (0.15, 0.38), 8.9 cm
from the box centre (0.063, 0.401).

## cup_on_scale (v0, placeholder cylinder)

Goal: pick up the cup and place it upright on the scale.

Objects:
- cup: cylinder r=0.03 m, h=0.09 m, m=0.25 kg (placeholder for scanned cup)
- scale: fixed box 0.10 x 0.10 x 0.02 m, top at table height + 0.02

Reset distribution (workspace frame; reach d = WORKSPACE_REACH = 0.405):
- cup center: forward ~ U(d - 0.05, d + 0.10), lateral ~ U(-0.15, -0.05), upright, yaw ~ U(-pi, pi)
  (base frame: a box around (0.19, 0.37))
- scale center: fixed at (d, +0.15) = base (-0.059, 0.428); later randomized
- robot: HOME_Q, gripper open

Success predicate (checked 1 s after the skill returns, robot stopped):
- cup upright: tilt from vertical < 10 deg
- cup base center within 0.03 m (xy) of scale top center
- cup resting on scale (z within 5 mm of scale top), not in gripper
- gripper width > 0.06 m (released)
- no object fell off the table

Trajectory criteria (checked throughout the trial, ~60 Hz of sim time, via Task.observe()
and the release() hook; the first violation is the trial's failure reason):
- (a) while the cup is not grasped its downward speed must never exceed 0.3 m/s;
  otherwise "dropped_from_<h>m", h = cup base height above the scale top at the
  moment it became free
- (b) at the moment release() is called with the cup in hand, the cup base must be
  within 0.015 m of the scale top; otherwise "released_<h>m_above_scale"

Failure if: skill raises, exceeds 60 s sim time, a trajectory criterion is violated,
or predicate false.

Evaluation: N = 20 trials. Practice target: >= 18/20. Report mean and
per-failure-mode counts.

Privileged info available in sim: exact object poses via get_object_pose().
On the real robot this is replaced by perception; the skill code must not
change.

## cube_on_target (v0, scanned cube)

Goal: pick up the red cube and place it upright on the target marker.

Objects:
- cube: sim/assets/red_cube/red_cube.xml (Scaniverse scan, edge 0.029 m, m=0.016 kg
  ESTIMATED; body origin at the base centre, get_object_pose returns the centre)
- target: flat marker 0.10 x 0.10 x 0.002 m (sim/assets/target_marker/target_marker.xml),
  top at table_z + 0.002, at a typed pose (default: workspace (d, +0.15) = base (-0.059, 0.428))

Parameters (constructor / typed on the real robot): table_z (default TABLE_Z), target_xy
(base frame, default workspace (d, +0.15)), cube nominal (base frame, default workspace
(d, -0.10) = (0.185, 0.374)), reset_range 0.08.

Reset distribution:
- cube centre: nominal + U(-0.08, 0.08) along and across the workspace forward axis
  (the square is axis-aligned with the workspace frame), upright on the table, yaw ~ U(-pi, pi)
- target: fixed at the typed pose
- robot: HOME_Q, gripper open

Success predicate (checked 1 s after the skill returns, robot stopped):
- cube upright: the body axis closest to vertical within 10 deg of it
- cube centre within 0.02 m (xy) of the marker centre
- cube resting on the marker (base z within 5 mm of the marker top), not in gripper
- gripper width > 0.06 m (released)
- no object fell off the table

Trajectory criteria (as for cup_on_scale): (a) the free cube must never move down
faster than 0.3 m/s ("dropped_from_<h>m"); (b) release() with the cube in hand only
with the cube base within 0.01 m of the marker top ("released_<h>m_above_target").

Failure if: skill raises, exceeds 60 s sim time, a trajectory criterion is violated,
or predicate false. Evaluation: N = 20 trials, practice target >= 18/20.

Skills: agent/skills/cube_on_target_sonnet_honest.py (privileged, --honest-grasp; 20/20 at the
77.5 deg layout), cube_on_target_implementor_jitter.py (cameras, practised under --camera-jitter 0.01,1 at
the OLD layout; re-run after the calibrated cameras are applied to the sim), cube_on_target_sonnet_zeroshot.py
(written from the prompt alone, never run in sim; re-scored 12/20 at the new layout, releases ~1 cm high).
