# Tasks

Conventions: robot base frame = world origin; +x away from the base
connectors (logo side), +z up. Poses in meters. One "evaluation" = N
trials with independent resets; success rate = successes / N.

## cup_on_scale (v0, placeholder cylinder)

Goal: pick up the cup and place it upright on the scale.

Objects:
- cup: cylinder r=0.03 m, h=0.09 m, m=0.25 kg (placeholder for scanned cup)
- scale: fixed box 0.10 x 0.10 x 0.02 m, top at table height + 0.02

Reset distribution:
- cup center: x ~ U(0.40, 0.55), y ~ U(-0.15, -0.05), upright, yaw ~ U(-pi, pi)
- scale center: fixed at (0.45, 0.15); later randomized
- robot: HOME_Q, gripper open

Success predicate (checked 1 s after the skill returns, robot stopped):
- cup upright: tilt from vertical < 10 deg
- cup base center within 0.03 m (xy) of scale top center
- cup resting on scale (z within 5 mm of scale top), not in gripper
- gripper width > 0.06 m (released)
- no object fell off the table

Failure if: skill raises, exceeds 60 s sim time, or predicate false.

Evaluation: N = 20 trials. Practice target: >= 18/20. Report mean and
per-failure-mode counts.

Privileged info available in sim: exact object poses via get_object_pose().
On the real robot this is replaced by perception; the skill code must not
change.
