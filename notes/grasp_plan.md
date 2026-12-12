# Cube pick-and-place with a floating gripper: the Push-T recipe on a second task

Goal (2026-12-12): the same method as Push-T (notes/pusht_plan.md), one task further: object point cloud from a tracked
pose in, a chunk of tool poses out, scripted teacher, DAgger, no arm in the loop.  What changes is the action
(tool xyz + orientation + gripper width instead of xy + a height bit), what is new is the grasp: discrete events
(close, lift, release), occlusion of the object by the fingers, and a force decision (how hard to squeeze) that
the point cloud cannot show.  The design keeps the policy embodiment-free (tool pose and grasp force in the
object frame; a per-robot executor underneath) so a new arm needs a new executor, not a new policy.

Reviewed and accepted (2026-12-12): track through the grasp (a "held" tracker mode carrying the object by gripper
kinematics), no pad force in the observation (the stock Franka Hand sets a grasp force and reports none; width
and width change are the feedback), randomised cube mass and friction with slip and crush scored separately,
measure real tracked-pose accuracy on the cube early, a full day for the teacher port.  Deferred: embodiment
descriptor and finger-geometry randomisation until the single-hand baseline works, then the two-hand twin test.

## Stage 1: twin + teacher (done, Mac)

- `grasp/sim.py`: 6-DoF floating gripper (slides x y z, hinges yaw pitch roll; zero tilt = top-down), two finger
  pads on coupled slides with force-limited position actuators (`grip(width, force)` closes until blocked at
  that force, like the hand's grasp command), a 38 mm cube with mass 20-200 g and friction 0.3-1.0 per episode,
  a target outline.  Tool pose, width, pad forces (sim-only), cube pose, stage checks, crush limit 40 N.
- `grasp/teacher.py`: pre-grasp -> descend -> close (12 N, +10 N after a slip, max 35 N) -> test lift 3 cm ->
  carry at 15 cm/s -> lower until the cube touches the table -> relax to 1 N -> open -> retreat.  Stage ladder:
  reached, touched, grasped, lifted, carried, placed, released.  **50/50** on seeds 0-49, 0.24 s wall per episode.

Twin lessons (each cost an hour): MuJoCo joint ranges are in degrees unless `<compiler angle="radian">` (the yaw
hinge was limited to +-3.2 deg and fought the actuator); commands must be ramped every physics step, a jump once
per 60 Hz control step makes a held object creep out of the pads under rotation; physics at 1 ms with contact
solref 0.002; condim 6 with torsional friction 0.1 so a heavy cube does not roll about the grasp axis; releasing
a 12 N squeeze on a heavy cube pressed to the table blows the solver up, relax first; carry at <= 15 cm/s.

## Next

Tracker with the held mode; collector in the Push-T format with the wider action; student with the Push-T U-Net
recipe (action: xyz, 6D rotation, width); 100-trial evaluation with the stage ladder; DAgger rounds on nt-box.
