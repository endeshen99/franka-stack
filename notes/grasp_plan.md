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

## Stage 2: tracker, collector, student, DAgger (nt-box, 2026-12-12)

- `grasp/collect.py`: teacher episodes in the Push-T format; action = tool xyz, 6D rotation, width **command**
  (index 9) and force.  `data/grasp/teacher_gt`: 2000 episodes, 1999 successes, 180057 ticks.
- `grasp/student.py`: Push-T U-Net recipe (PointNet 256 pts + state MLP, h16 / exec 8, EMA, 160k steps);
  `eval --shadow teacher --dagger-out DIR` = shadow mode: when the stage ladder stalls for 8 decisions the teacher
  takes over and finishes the episode; the whole episode is stored with the takeover rows flagged expert.

| model | data | 100 trials (seeds 2000) | stage ladder | failures |
|---|---|---|---|---|
| G1 40k | teacher_gt, measured width as action | 8 | grasp stage is the gate | measured width taught zero squeeze |
| G2 160k | teacher_gt (2000 eps), width command | 18 | reached 100, touched 98, grasped 30, lifted 26, placed 25 | cube_tipped 21, pose_error 0.24 m 18, not_on_table 4, blowup 2 |
| G2 shadow | seeds 5000, teacher takeover | 70/90, 64 takeovers | grasped 89, released 89 | sim_blowup 12, pose 11-17 deg 5, crush 1 |
| G3 160k | teacher_gt + DAgger set 1 (2009 eps) | 26 | reached 100, touched 100, grasped 40, lifted 38, placed 35, released 33 | not_on_table 23, cube_tipped 21, pose_error 0.24 m 5, blowup 4 |
| G3 shadow | seeds 6000, teacher takeover | 64/100, 78 takeovers | grasped 76, released 75 | cube_tipped 18, blowup 3 |
| G4 170k | teacher_gt + sets 1+2 (but see below: 2019 eps loaded) | 29 | grasped 42, lifted 41, placed 40, released 40 | cube_tipped 26, not_on_table 12, pose_error 0.24 m 7, blowup 5 |
| G4 shadow | seeds 7000, teacher takeover | 53/100, 72 takeovers | grasped 66, released 62 | cube_tipped 20, blowup 8 |
| G5 160k | teacher_gt + sets 1-3 (2267 eps, 204k samples) | **42** | reached 100, touched 99, grasped 61, lifted 59, carried 53, placed 51, released 50 | cube_tipped 29, not_on_table 5, blowup 3 |
| G5 shadow | seeds 8000, teacher takeover | 64/100, 54 takeovers | grasped 77, released 72 | cube_tipped 19 |
| G6 160k | teacher_gt + sets 1-4 (2367 eps, 213k samples) | **50** | touched 100, grasped 68, lifted 67, carried 58, placed 57, released 56 | cube_tipped 26, not_on_table 6 |
| G6 shadow | seeds 9000, teacher takeover | 63/100, 54 takeovers | grasped 78, released 67 | cube_tipped 21, crush 3 |
| G7 160k | teacher_gt + sets 1-5 (2467 eps, 222k samples) | 47 | grasped 65, lifted 65, carried 56, released 54 | cube_tipped 23, blowup 4, not_on_table 4 |
| G7 shadow | seeds 10000, teacher takeover | 64/100, 59 takeovers | grasped 82, released 70 | cube_tipped 11, blowup 6 |
| G8 160k | teacher_gt + sets 1-6 (2567 eps, 231k samples) | 49 | grasped 74, lifted 70, carried 55, placed 52, released 51 | cube_tipped 22, not_on_table 6, blowup 4, crush 3 |
| G8 shadow | seeds 11000, teacher takeover | 70/100, 52 takeovers | grasped 86, released 74 | cube_tipped 18 |

Shadow worker 7 hung 3.5 h in one trial: after a MuJoCo blow-up the policy saw a reset state, predicted a
far-away target and `move_tool` ramped there with no distance bound (sim time 386 s in a 25 s episode).  Fixed in
bb2e540: targets clipped to the tool joint ranges, NaN targets hold the command, the eval loop ends on `blew_up`.
The 90 finished shadow episodes (93 files, `data/grasp/dagger_r1_w`) are DAgger set 1.  Note the blow-up rate under
takeover (12/90) is far above the teacher's own (1/2000): the hand-off happens mid-squeeze or mid-carry, which
the teacher never sees from its own runs.

Round 3 (2026-12-13): G3 18 -> 26, grasped 30 -> 40.  Set 1 helped but the gate is unchanged; the new top failure
is the cube knocked off the table (23), i.e. the student now commits to the grasp and misses sideways.  The shadow
run completed with no hang after bb2e540; DAgger set 2 (100 episodes, `data/grasp/dagger_r2_w`) has 78 takeovers,
and the teacher itself failed 18 of them with the cube tipped, so a takeover from a bad state is not always
recoverable.

Round 4 (2026-12-13): G4 26 -> 29, grasped 40 -> 42: diminishing.  Cause found: the ten shadow workers share one
output directory and each wrote `index.json`, so every DAgger set's index held only the last worker's 10 episodes.
G3 trained on 2000 + 9, G4 on 2000 + 19 episodes, not + 93 / + 193.  Fixed in the commit after 38f9f6f: each
worker writes `index_<seed0>.json`, the loader merges `index*.json`, and `grasp.student reindex --dir` rebuilds an
index from the episode files (run on sets 1-3: 93 + 100 + 100 episodes).

Set 1 also held 24 pre-fix runaway episodes (3k-530k ticks each, the blow-up hang above); dropped from its index
(68 kept).  The sample counts show what G3/G4 really trained on: 864k samples = 180k teacher + 683k ticks of
runaway garbage from the 10 indexed set-1 episodes, which is why their shadow runs got worse.

Round 5 (2026-12-13): G5, the first clean DAgger model, 29 -> **42**, grasped 42 -> 61.  Cube tipped is now the
one failure mode (29): the fingers close on an edge or the cube rotates in the approach.  Shadow takeovers
fell 72 -> 54.

Round 6: 42 -> 50, grasped 61 -> 68; a 9-point drop between lifted and carried (the cube slips or tips during
the carry) is new.  Still improving per round, so rounds continue; cube_tipped (26) stays the gate.

Round 7: 50 -> 47 (within the +-5 noise of a 100-trial eval), grasped 68 -> 65.  First flat round: the same
recipe with 100 more shadow episodes per round is levelling off near 50, with cube_tipped ~25 and the lifted ->
carried loss ~9 as the two residual modes.  Round 8 runs unchanged as the plateau check.

Options after round 8 (not started; a design choice): (a) teacher-side fix for tipping (align yaw before the
descent, slower final approach, close only when both pads see contact) and recollect; (b) carry slower or
raise the squeeze after the lift test to stop the carry loss; (c) longer training / larger U-Net now that the
dataset is 2500 episodes; (d) 300-trial evals so a 3-point change is readable.

Round 8 (plateau check): 49.  G6-G8 = 50 / 47 / 49: flat.  The grasp stage itself keeps improving (61 -> 74) but
the gain is lost in the carry (lifted 70 -> carried 55, a 15-point drop, up from 9): the student grasps more
often but with a worse hold, and the DAgger data cannot teach a better hold because the teacher's takeover only
starts after a stall.  Rounds stopped here; DAgger set 7 (`dagger_r7_w`, 100 eps) is collected and unused.
Next step is one of the options above; recommendation: (b) + (a) on the teacher, then recollect.

## Running

Nothing.  Checkpoints G2-G8 in `data/grasp/student_g*/student.pt` on nt-box; best plain eval G6 50/100.

## Next

Continue DAgger rounds until the grasp stage stops gating (G2: grasped 30/100); then the noisy-tracker
envelope (5 mm / 2 deg / 100 ms, as for Push-T model F) and the two-hand twin test.
