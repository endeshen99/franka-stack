# Findings

One entry per result, newest last. Each has the commit the code was at, the command that produced
the numbers, the numbers, and a short interpretation. Commands assume the repo root and `.venv`.

## 2026-10-27 — Privileged skill solves the task in one shot (run1, Sonnet)

Commit `668aee1`. Command:
`python agent/loop.py --task cup_on_scale --model claude-sonnet-5-5 --trials 20 --target 0.9 --max-iters 8`

20/20 at iteration 1 ($0.016). The reference skill `agent/reference_skill.py` also scores 20/20.

With exact object poses the task is not hard enough to exercise the feedback loop; the model never saw a
failure. The skill it wrote (`agent/skills/cup_on_scale_sonnet_v1.py`) re-reads the cup pose *after lifting*
to compute the in-hand offset, which only works because the simulator tracks the object inside the hand.

## 2026-10-28 — The privileged re-read is a 17 cm drop on the real robot (real-mode analysis)

Commit `98dbf9e`. Command (FakeRobot dry run of the real path):
`python agent/runner.py --real --fake --auto-score s --skill agent/skills/cup_on_scale_sonnet_v1.py --object-pose cup 0.47,-0.10,0.045 --object-pose scale 0.45,0.15,0.02 --trials 1`

In real mode `get_object_pose` returns the typed table pose, so v1's post-lift read gives an in-hand offset of
(0, 0, −0.175) and it lowers to EE z ≈ 0.24 m before releasing: the cup base is ~17 cm above the scale.

The skill's success in sim depended on privileged in-hand tracking that no camera provides. This is the
concrete form of the sim-to-real gap for this task.

## 2026-10-28 — honest-grasp mode does not fail v1, because the end-state predicate is blind to drops

Commit `9399e2e`. Commands:
`python agent/runner.py --skill agent/skills/cup_on_scale_sonnet_v1.py --sim --honest-grasp --trials 20`  → 20/20
`python agent/loop.py ... --honest-grasp` (run2) → 20/20 at iteration 1 (`cup_on_scale_sonnet_v2_honest.py`)

Freezing object poses between `grasp()` and `release()` exposes v1's faulty reasoning (it still releases from
0.24 m), but the cylinder falls straight, lands upright within 3 cm and 10°, and the end-state predicate passes it.

A predicate that only checks the final state cannot distinguish a careful placement from a lucky drop; it had
to become trajectory-aware before the honest mode could discriminate skills.

## 2026-10-28 — Trajectory criteria make the drop visible

Commit `ac8dd11`. Re-score (20 trials, default / honest):
reference 20/20 / 20/20; v1 20/20 / **0/20** (`released_0.17m_above_scale` ×20); v2 honest 20/20 / 20/20.
Command: `python agent/runner.py --skill <skill> --sim [--honest-grasp] --trials 20`

Two criteria watched at 60 Hz: a free cup may not fall faster than 0.3 m/s (`dropped_from_<h>m`) and
`release()` with the cup base more than 1.5 cm above the scale fails (`released_<h>m_above_scale`). v2's 8 mm
release gives a 0.21 m/s peak fall speed and passes. The sim can now tell the two skills apart.

## 2026-10-28 — Implementor mode (cameras, no object poses) also one-shots; cross-conditions hold

Commits `e898e35` (cameras, depth noise, implementor API) and `e3cba7b` (skills). Commands:
`python agent/loop.py --mode implementor --trials 20 --target 0.9 --max-iters 8 [--depth-noise]`
Run A (clean) 20/20 at iteration 1, $0.051; run B (depth noise) 20/20, $0.058; run C privileged honest control 20/20, $0.016.
Cross-evaluation: A's skill under noise 20/20, B's skill without noise 20/20. Perception error measured
against ground truth: shoulder estimate 8–14 mm, after the wrist refinement ~1 mm; scale estimate biased ~13 mm toward the camera.

Classical colour+depth perception with perfect calibration is enough for this scene; the depth-noise model
did not matter. Saturation again: the feedback-image path was never triggered by a real failure.

## 2026-10-29 — Camera jitter breaks both implementor skills: 20/20 → 14 → 4

Commit `292315c`. Command:
`python agent/runner.py --skill agent/skills/cup_on_scale_implementor_{clean,noisy}.py --sim --mode implementor [--depth-noise] --camera-jitter 0.01,1 --trials 20 --trace-api`
clean: 14/20 at 1 cm/1°, 4/20 at 2 cm/3°; noisy: 13/20 and 7/20 (20/20 without jitter). Failures at 1 cm/1° are
all `dropped_from` (off-centre grasp); at 2 cm/3° also `released` and `cup_off_target`. No fallback branch executed.

The mechanism is the lever arm: the wrist camera reads from ~45 cm above the cup, so 1° of orientation error is
~8 mm of position error, and 6–8 mm is where a 6 cm cup in an 8 cm gripper catches a finger. Failures correlate
with wrist jitter, not shoulder jitter, because the wrist refinement overrides the shoulder estimate.

## 2026-10-29 — Practice under jitter: 13 → 14 → 14 → 19, and what the agent invented

Commit `e6b1fc1`. Command:
`python agent/loop.py --mode implementor --camera-jitter 0.01,1 --trials 20 --target 0.9 --max-iters 8 --trace-api`
Iterations 13/20, 14/20, 14/20, 19/20 ($0.36). Re-score of the result (`cup_on_scale_implementor_jitter.py`):
no jitter 20/20; 1 cm/1° 19/20; 2 cm/3° 7/20.

The agent did not take a closer second wrist read. It offset the hand 12 cm sideways so the hand does not
occlude the cup, added a size sanity check on the detection, checked the gripper width after grasp (one re-grasp)
and after lift (abort on drop), and, in the decisive iteration, re-detected the *held* cup in the shoulder camera
to correct the placement by the measured in-hand offset: an honest visual version of what v1 did with privileged
poses. The gain does not transfer to 3°: the correction relies on the shoulder camera's calibration, which is
jittered too.

## 2026-10-29 — The red-cube distractor passes for a fragile reason

Commit `e6b1fc1`. Command:
`python agent/runner.py --skill agent/skills/cup_on_scale_implementor_clean.py --sim --mode implementor --trials 20 --trace-api --asset sim/assets/red_cube/red_cube.xml --asset-pos cup+0,0.12,0`
20/20.

The skill ignores a second red object 12 cm from the cup only because both of its estimators keep red points
high up (top 2.5 cm of the red cloud, or above z = 7 cm), and a 2.9 cm cube never reaches those heights. A
cup-height red distractor would merge into the estimate. This is robustness by accident, not by design.

## 2026-10-29 — Scan pipeline on a real Scaniverse scan (red cube)

Commits `c1e9de0`, `ec1b192`, `03d91c1`. Command:
`python real2sim/scan_to_mjcf.py real2sim/scans/red_cube/Scaniverse_2026_10_29_143001.obj --name red_cube --up-axis y --height-mm 29 --mass-g 16 --mass-source estimated --material wood --remove-floor`
2,172-face Y-up metric scan with a table patch; scale factor 1.004 against the scan-derived 29 mm; single convex
hull; density 625 kg/m³; drop PASS (1.7°), grasp PASS (lift 9.9 cm, width 29 mm).

A real scan forced four fixes the synthetic test never needed: Y-up exports, PNG-only textures in MuJoCo, a 3 mm
floor-margin floor with a flattened cut boundary, and a convex-hull fallback for open meshes. Mass is estimated
and flagged; the 1.7° resting tilt comes from the scan's rounded base edge.

## 2026-10-29 — Safety caps reject the existing skills' long moves

Commit `4aa4052`. Command:
`python agent/runner.py --skill <skill> --sim [--mode implementor] [--honest-grasp|--depth-noise] --trials 20 --trace-api`
With `--max-move-m 0.30` on: reference 0/20 (all cap; after adding a waypoint 20/20), v2 honest 0/20 (first move
0.32–0.39 m), implementor clean 14/20, noisy 15/20, jitter 19/20 (all failures = cap on 0.37–0.40 m moves). No
`move_not_reached` anywhere. The `--fake` real-mode dry run of v2 fails on its first move.

Every Sonnet skill was practised without the cap and takes one long hop from home to above the object. Either
the cap is raised for the first run or the skills are re-practised with the cap active; the prompt now states
the cap and recommends `move_down_until_contact` for placing.

## 2026-10-29 — Cap raised to 0.45 m: all skills back to their pre-cap numbers

Commit: this entry's commit. Command:
`python agent/runner.py --skill <skill> --sim [--mode implementor] [--honest-grasp|--depth-noise] --trials 20`
reference (original single move) 20/20, reference stepped 20/20, v2 honest 20/20, implementor clean / noisy /
jitter 20/20 each. Nothing was rejected: the longest practised move is 0.41 m.

The cap exists to stop a runaway single command (wrong units, a typo'd coordinate), not a normal reach from
home into the workspace, which is 0.33–0.41 m; 0.30 made the guard indistinguishable from a path-planning
rule and would have failed every practised skill on the real arm at its first move.

## 2026-10-30 — cube_on_target (v0): honest 19/20, implementor 0 → 18/20 under 1 cm/1° jitter, zero-shot 20/20

Commit: this entry's commit (nt-box). Task `tasks/cube_on_target.py`: the scanned red cube (29 mm, 16 g estimated)
onto a 10 x 10 cm blue marker at a typed pose, reset ±8 cm, trajectory-aware (no free fall > 0.3 m/s, release
within 1 cm of the marker top), `table_z` a parameter. All runs `nice -n 15`, Sonnet 5.5, 20 trials, target 0.9.
Commands:
`python agent/loop.py --task cube_on_target --honest-grasp --trials 20 --target 0.9 --max-iters 8 --trace-api` → 19/20 at iteration 1 ($0.022; the one failure: a 0.451 m first move on a far reset, the 0.45 m cap).
`python agent/loop.py --task cube_on_target --mode implementor --camera-jitter 0.01,1 --trials 20 --target 0.9 --max-iters 8 --trace-api` → 0/20 (iteration 1: `numpy.linalg.LinAlgError` x18 in its own plane fit, 2 ValueErrors), then 18/20 at iteration 2 (2 x `cube_off_target_0.02m`, exactly at the tolerance), $0.148.
`python agent/loop.py --task cube_on_target --honest-grasp --trials 0 --max-iters 1` → zero-shot skill, never run in sim during generation ($0.019).
Re-scores (`agent/runner.py --task cube_on_target --trials 20`): zero-shot honest **20/20**; honest 19/20; implementor no jitter 20/20, 1 cm/1° 18/20, 2 cm/3° **9/20** (8 `cube_off_target`, 3 `dropped_from`).

Committed as `agent/skills/cube_on_target_sonnet_honest.py`, `cube_on_target_implementor_jitter.py`,
`cube_on_target_sonnet_zeroshot.py`. The privileged task is easy enough that the prompt alone suffices (the zero-shot
skill scores better than the practised one because it never takes the 0.45 m first hop: it hovers at 0.15 m, not 0.12).
The implementor skill (shoulder colour segmentation back-projected onto the table plane, wrist refinement from above,
yaw from the point cloud, in-hand offset compensation, contact placement) saturates at exactly the 2 cm xy tolerance
under 1° of camera error and collapses at 3°, the same lever-arm effect as cup_on_scale: the wrist reads from ~45 cm,
so 1° is ~8 mm, and a 2 cm tolerance on a 2.9 cm object leaves no margin. Calibration residual is again the
real-world risk; `real2sim/calibrate.py` is the fix on the real side.

First real run would need: typed poses `--object-pose cube x,y,table_z+0.0145 --object-pose target x,y,table_z+0.001`,
a grasp width of ~0.029 m (the skills accept 0.02-0.05), and
`FRANKA_AT_STATION=1 python agent/runner.py --real --robot-run --task cube_on_target --skill agent/skills/cube_on_target_sonnet_zeroshot.py --object-pose ... --global-dyn 0.1 --trials 5`
from a terminal at the station.

## 2026-10-30 — workspace rotation (7faa5b6): the cell table, a 77.5° workspace frame; cube honest 20/20, zero-shot 12/20

The real cell (measured): usable tabletop x −0.20..0.38, y −0.10..0.60 in the base frame, ChArUco board at
(0.15, 0.38) with its top 25 mm above the table, table_z assumed 0. The old layout (+x forward, objects around
(0.45, 0)) is off that table. `scripts/workspace_layout.py` chose the yaw and reach by maximising the margin of
the full randomised cube+target box inside the rectangle (≥ 3 cm required): yaw 77.5°, reach 0.405 m, margin
8.2 cm (best possible 8.17 cm at 78°/0.425), board 8.9 cm from the box centre. `robot.py` holds the numbers
(TABLE_X/Y/Z, BOARD_XY, BOARD_TOP_Z, WORKSPACE_YAW, WORKSPACE_REACH, `workspace_to_base`); HOME_Q turns joint 1 by
the yaw, the tasks lay out and sample in the workspace frame, the sim table and shoulder camera follow, teleop
composes the yaw into its stance map. Nominals: cube (0.185, 0.374), target (−0.059, 0.428).

Things the rotation shook out (all fixed in 7faa5b6):
- Folding the cube's yaw into ±45° of **base +x** (the reference skill and the first Sonnet skills did this) winds
  joint 7 toward its limit from the yawed home: `move_ee` fails with "rot err 5.3°" on some seeds. Fold around the
  gripper's current yaw instead; the task facts now say so. A real-robot skill has the same problem.
- `detect_board` crashed (KeyError 7) when the gripper marker was in the shoulder image: a marker that is not on the
  board is now skipped. This would have hit the real `--shoulder-from-board` run too.
- The scan validator dropped its asset onto the scene cup (both at the cube nominal) and grasped along the home
  yaw, so the width check compared the wrong extent; it now parks the cup and grasps along base y.
- `cup_on_scale_implementor_clean.py` moves 0.64 m from the new home (cap 0.45) and its fallback literals fire:
  that skill is obsolete at this layout and is kept only as a record. The cube implementor skill
  (`cube_on_target_implementor_jitter.py`) is also stale: its shoulder segmentation was practised with the old
  camera placement; it is re-run once `real2sim/calibration.json` (full-tilt rerun) is committed and
  `calibrate.py --apply-to-sim-only` has placed the sim cameras where the real ones are.

Re-runs (`nice -n 15`, Sonnet 5.5, 20 trials; driver and logs under logs/cube_runs/rot on nt-box, gitignored):
`python agent/loop.py --task cube_on_target --honest-grasp --trials 20 --target 0.9 --max-iters 8 --trace-api`
→ **20/20 at iteration 1** ($0.029; was 19/20). The skill folds the yaw around the EE's yaw, compensates the
in-hand xy offset, lowers to contact and releases.
`python agent/loop.py --task cube_on_target --honest-grasp --trials 0 --max-iters 1` → zero-shot skill ($0.022);
re-scored honest with `agent/runner.py --task cube_on_target --honest-grasp --trials 20`: **12/20** (was 20/20),
all 8 failures `dropped_from_0.01m`. The new zero-shot skill lowers the EE to marker top + 4 cm (the facts say
+2 cm: pads 1–3 cm above the surface) and then allows `move_down_until_contact` only 1.2 cm of travel, so it
releases the cube ~1 cm above the marker without ever touching down. A single arithmetic slip, not a layout
problem; it is committed as generated (the zero-shot skill is a record of what the prompt alone yields, not a
tuned artefact). The previous zero-shot skill had hovered then descended to +0.4 mm, which happened to be right.

Real run at the new layout (station only): `--object-pose cube 0.185,0.374,0.0145 --object-pose target
-0.059,0.428,0.001`; see README "Running on the arm".

## 2026-11-29 — the Franka Hand cannot be interrupted while the arm is connected; teleop gripper = tap A / tap B

Station session with the coffee kit. The hold-to-close trigger lagged and dropped the object on release, so the
gripper moved to A = grasp, B = release, joystick click = stop (dd6e4eb). The operator then wanted a slow, stoppable
jog on a held button. Seven probes of the Hand alone (`scripts/gripper_probe{,2..7}.py`, each run by the operator
at the station) measured what the Hand can do:

| property | measured |
|---|---|
| commanded speed honoured | 0.01-0.04 m/s yes (x1.05); 0.1 asked gives 0.063 (travel speed 50 mm/s per finger per the manual) |
| start-up per command | 0.24-0.25 s, also for a queued command; queuing 6 deep made it worse (replies coalesced, 8 s for 4 s of travel) |
| `stop()` with only the gripper connected | lands 0.3-2.0 s later (median 0.8 s), 11 of 13 |
| `stop()` with `franky.Robot` connected (FCI, no motion) | lost 17 of 18: returns when the move ends |
| superseding `move` / `grasp` with the arm connected | queue behind the running move, run after it |
| grasp force | manual: 30-70 N adjustable; libfranka #111: "applies at least 30 N" |

So with the arm connected, which teleop needs, a Hand move always runs to its target and the next command starts
0.24 s after it ends. "Smooth and stoppable" does not exist: one long move is smooth but ends only at the end of
travel; chained short moves stop within one segment but pause 0.24 s between them (pause share
0.24 / (segment/speed + 0.24)). A streamed width target with a follower would only move the trade-off to the
release (a bounce back to the target after the running segment). Franka: "the Franka Hand does not support
commands in real-time" (libfranka #151, April 2025; "no updates yet" March 2026); `stop()` unreliability is
libfranka #111 (2021, closed unfixed 2025). DROID and most teleop setups use a Robotiq 2F-85.

Decision: tap A (force grasp, 30 N default = the Hand's floor) and tap B (open fully) are the gripper; a held A/B is
a coarse pre-shape in 15 mm exact steps at 10 mm/s (14 % paused), nothing is sent on release. If a task needs
finger control that follows the hand, the fix is a different gripper (Robotiq 2F-85 or a Dynamixel gripper), not
software. Also found on the way: a `std::async` future dropped by the gripper thread would block it (kept alive
now), and the Quest only tracks the controller when the headset sees it (tracking check added, 2979bb8).

## 2026-11-30 — wrist singularity: a 7 Hz joint-5/7 swing at q6 = 158 deg (teleop, 10:13)

Teleop with `--dof 6`, hand tilted 31 deg and twisted toward a kettle handle (the grasp had closed on nothing,
width 0). From 13 s the orientation error sat at the 10 deg clip, i.e. the spring moment was saturated at 4.6 Nm
and the arm was not following the requested rotation. Joint 6 had reached 2.78 rad (158 deg), 22 deg short of the
wrist singularity at 180 deg where the axes of joints 5 and 7 coincide. At 15.9 s joints 5 and 7 began swinging
against each other at ~7 Hz with growing amplitude (3.3 rad/s on joint 7 within 0.4 s) while the hand hardly
moved; the joint-velocity leash caught it at 61 % and Ende pressed the E-stop at 16.3 s. No reflex, no joint
limit involved (`qmargin=j4:23deg`), servo period steady at 33 ms. Mechanism: next to the singularity the 5-vs-7
counter-rotation is a near-nullspace motion that the saturated Cartesian moment drives and the Cartesian damping
cannot see; the 30 Hz reference updates feed it.

Fix (same commit): the Jacobian joint-limit guard treats q6 = 0 and q6 = 180 deg as barriers
(`--sing-soft-deg 30 --sing-hard-deg 20`): inside 30 deg the toward-singularity moment is scaled down, from 20 deg
on joint 6 is pushed away with 1.2 Nm whatever the hand asks; status/log modes `sing-hold` / `sing-push`.

Second run (10:27, margins 30/20): no swing, but working low and close to the base (x 0.39-0.45 m, z 0.10-0.20 m)
with a vertical gripper puts q6 at 159-161 deg on this table, so the guard held or pushed for 795 ticks and the
operator could not tilt the hand ("couldn't lift my wrist"). That posture is the normal one for cups on this table,
so the margins went to 20/10 (hold from 160 deg, push from 170) and the energy source is handled instead: inside
the soft margin the rotation leash shrinks to 30 % of `--leash-deg` (3 deg) at the hard margin, which caps the
spring moment at ~1.6 Nm there. Operator side: approach handles with the wrist near its home attitude instead of
twisting into them. (The 10:27 log itself was lost: a re-run with the same `--log` path truncated it; the logger
now takes a `_2` name instead of overwriting a log with data.)

Third run (10:35, margins 20/10): the same swing at q6 = 156 deg, outside the band, ending in `cartesian_reflex` +
`tau_J_range_violation`. Both logs show the trigger: for 1-2 s before the swing the target sat 15-30 mm *below* a
hand that did not descend (the spring at its 16 N clip), tilt 25-50 deg, then the error collapsed while joint 7
rolled 40 deg in a second, then the ring. Ende confirmed: he was pressing the kettle's power switch near its base
with the tilted gripper both times. Contact + slip, not the singularity, is the trigger; the band is now 12/6 (the
10:39 run showed far-and-low work needs q6 = 166-168 deg) and the fixes are on the contact side: a contact leash on
the external-force estimate (push into the contact scaled from 8 N to nothing at 16 N, off while holding a load)
and a wrist-ring detector (joint 5/7 reversing 3x within 0.5 s above 1 rad/s stops the controller; one tick before
the 10:35 reflex on replay).

Fourth and fifth runs (11:28, 11:46; 12/6 band, contact leash, ring detector): no swing. Ende pressed the kettle's
switch and poured. The 11:46 log explains "the wrist loses control toward the end": the hand/controller rotation
ratio per clutched segment went 0.59 (first 20 s) -> 0.13 (q6 at 164-173 deg, rotation leash at 3 deg) -> 0.23
(60-280 s: joint 5 at -156 deg, 10 deg from its stop, joint-limit guard `hold` on nearly every tick) -> 0.08 (q6
back near 180). The target-to-hand orientation error stayed 3-6 deg throughout: the robot followed what it was
given, the guards gave it a fraction of the request. Joint 5 got there in one 20 s hand roll (60 -> 100 deg tilt)
made with q6 at 171 deg, where a roll is cheapest as a joint-5/7 counter-rotation (q5 -118 -> -157, q7 77 -> 120),
and nothing pulled it back: the nullspace posture task (2 Nm/rad, 1.36 Nm cap) is far too weak, the guard only
holds. The horizontal pour pose on the operator's side has exactly one configuration on this side of the
singularity (sim IK, all other branches have q6 > 230 deg), and it is that one. Fix: clutched posture recovery,
`--posture-k 10`: franky's `set_nullspace_gains` retunes the posture task at runtime while the grip is held, damping
only when released. First version: joints 5/7 pulled toward home (cap 2.5 Nm). The 12:58 run showed that is the
wrong target: Ende rolled the gripper level close in and high (q6 = 142, margin 21 at 15 s, the hand following
85 % of the commanded rotation), then as the hand went out and down the arm slid onto the other branch of the same
hand poses: base swung to -80..-100 deg, q3 +100, shoulder (q2) 6 deg from its -101 deg limit, wrist unrolled
(q5 = 0) and q6 at 167-173 deg; responsiveness fell to 0.32 then 0.15. A q5 -> 0 pull favours exactly that branch.
Sim replay from the 15 s posture with the hand pose held: pull on j6 -> 90 deg settles at q = [31 -52 4 -147 -80 90
55], margin 28; pull on j5/j7 stays at q6 = 142, margin 20; from the 90 s posture nothing recovers (q2 on its
limit blocks the swivel). Now: joint 6 pulled toward 90 deg (cap 3.6 Nm). Also in that run the finger direction kept
a forward component (about 30 deg forward of right), which raises q6 as the hand goes low and far. Since there is
no way back from that branch under teleop, the index trigger now homes the arm (hold 1 s with the grip released,
3 s countdown, 15 cm lift through the impedance servo, then the --home-first JointMotion); the Desk "Home" task
Ende exported uses the same joint angles as HOME_Q. Also checked with the full IK sweep: the arm has no handedness
(fingers left mirrors fingers right, margins 46-67 deg across the table); the earlier "toward the operator is
cramped" came from a one-roll search and was wrong. Fingers forward is impossible on the centreline and only
reaches 38 deg of margin 30 cm to either side, with the base swung 60 deg.
Operator-side: the wrist roll-rate was 2 deg/s during that wind-up, so no rate cap would have caught it; the way
to keep the wrist is to set the hand's roll before entering the q6 > 165 deg region, and a 90 deg bracket between
flange and Hand remains the real fix for horizontal work.

### 2026-11-30 13:36 run: the scoop near the table, "the wrist will not swing to the right"

Two scoop attempts on the operator's side (T 150-290 s at x 0.36-0.45, y 0.20-0.26, z 0.14-0.21; T 320-475 s at
x 0.39-0.44, y 0.25-0.28, z 0.15-0.16; gripper 20-40 deg off vertical, fingertips toward +x+y). In 1000+ clutched
ticks per attempt the rotation leash sat at its 5 deg cap and the rotation left unserved was a roll about base x
(66 % / 80 % of ticks), i.e. the fingertips swinging sideways, which is what a scoop needs. At those ticks joint 6
was at 161-178 deg (wrist straight) and in the first attempt joint 7 was also at -153..-170 (stop at -173), so
both the singularity guard and the joint-limit guard were holding. A straight wrist (joints 5 and 7 collinear)
has exactly one rotation it cannot produce, and the sideways swing at that pose is it.

Why the wrist was straight: low and close to the base the forearm points steeply down, so pointing the gripper
down needs almost no wrist bend. Sim IK over the elbow-down family (joint limits enforced), best achievable
wrist/limit margin [deg] for the scoop orientation at y = +0.25:

    z \ x   0.30  0.35  0.40  0.45  0.50  0.55  0.60  0.65  0.70
    0.10       7    16    26    30    28    32    30    31    34
    0.15       9    16    27    25    23    21    29    32    36
    0.20      10    17    15    13    20    26    31    40    39

and on the centreline (y 0) 40-48 for x >= 0.55. With the gripper straight down instead of tilted the margins are
15-25 deg better everywhere (x 0.45 / z 0.15 / y 0.25: 38). Null-space replay from the first scoop pose with the
joint-6 pull on: no change (q6 stays 177), the pose has no bent-wrist configuration in reach; the only good
branches there have the base swung 70-100 deg the other way. Joint 7 wound from -7 to -170 between the first home
(T 34) and the first scoop, because nothing centres joints 5/7 while the wrist is near straight (they are
interchangeable there). Practical: scoop 15-25 cm further from the base (x >= 0.55) or on the centreline, approach
pointing straight down and tilt at the spot, and trigger-home when q6 reads above ~150.

Trigger-home is now hold-to-run (release = stop at any stage) and runs at --home-dyn 2.0 (0.2 of full dynamics):
the two homes in this run took 22 s each at 0.5. The second one ran while the controller was untracked (jumps
every tick), which is why the trigger state is now read before the jump check.
