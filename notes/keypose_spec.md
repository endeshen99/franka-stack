# Key-pose grasp pipeline: cube pick-and-place (built 2026-12-09)

A scripted controller that completes pick-and-place from object state, no learned policy.  It runs in the twin
with exact state and on the arm with estimated state through the same code: key poses live in the object's frame
and are converted to the base frame at run time from the object's pose, so moving the object leaves the plan intact.
Three uses: a classical baseline on the real arm, a source of sim training episodes, and later the corrector that
takes over from a learned policy.  Brief: the "key-pose grasp pipeline" message of 2026-12-09; the scan stack's
primitives.json is the object-state file both builds agree on.

## Pieces (package `keypose/`, CLI `scripts/keypose_run.py`)

| piece | where | what |
|---|---|---|
| state query | `keypose/state.py` | one WorldState: objects (pose, shape, half-sizes, height, symmetry, source), gripper pose and width, external force, target, table.  Sources: `SimBody` (server op `poses`, privileged), `KnownPose` (the mark), `ScanFilePose` (the scan stack's primitives.json), `LivePose` (shape from the scan, pose from one shoulder RGB-D frame through the scan stack's pose-only mode) |
| primitives | `keypose/primitives.py` | `move_to` (via a 15 cm clearance height when the line would be low), `move_straight` (trapezoidal speed profile, one `servo_pose` per period, then a settle loop), `move_until_contact` (2-3 cm/s, stops on an external-force rise against the motion, or on a tracking stall of 8 mm, or at max distance; then relaxes to the measured pose), `grasp` (close with force until the width stops changing), `release`, `home`.  Waiting is always a command, so a non-realtime sim server advances |
| grasp generator | `keypose/grasps.py` | box: top-down across the narrower side first, both sides if they fit the 75 mm usable opening with 6 mm clearance a side, each at the 180-degree equivalent nearest the wrist; cylinder / sphere: across the diameter at the current wrist yaw; nothing fits -> empty and the trial is flagged.  Height: half the object height + 2 mm, at least 15 mm (the cube: 21 mm, what the demos did).  `Reachability` runs the sim model's IK on the grasp and pre-grasp poses plus the server's box |
| plan | `keypose/plan.py` | `CUBE_PICK_PLACE`: the eight records of the brief as data (frame grasp / target / current, offset, gripper, motion free / straight / contact, speed, tolerance, check, stage).  `--plan FILE` loads another |
| checks | `keypose/checks.py` | pose_reached, width_matches (held width within 10 mm of the object width, not closed on air), width_unchanged (6 mm), contact_height (contact and within 2 cm of table + grasp height), width_open; success `object_on_target`: the bench's rule (centre within 2 cm per axis, resting, released); None when the object is not observed after the place (operator judges) |
| runner | `keypose/runner.py` | per trial: refresh state, candidates, steps up to the lift; a failed grasp check opens, backs up and tries the next candidate (3 max); then carry, lower, release, retreat; stage ladder reached / grasped / lifted / carried / placed / released; one row per trial (controller, start, stage, failure, grasp, every check, code version) to `data/keypose/<run>/trials.jsonl` + summary.json; `--record` brackets each trial with the server's episode recorder |
| start states | `keypose/starts_cube.json` | 20 fixed cube poses (seed 0, +-5 cm round the mark, +-45 deg) for sim and for the table |
| tests | `tests/test_keypose.py` | generator rules, plan resolution, sim state query, 8 random sim trials all succeed, a wrong pose fails cleanly at the width check and tries the next candidate, the real-arm code path on the fake backend |

Server addition: op `poses(names)` (sim only) returns body position + quaternion; `bodies` stays position-only.

## Results in the twin

Sim server, physics at the server's own pace (`--no-sim-realtime`), 50 random cube poses (seed 0, +-5 cm, +-45 deg),
depth of the twin's red_cube asset, `data/keypose/sim50`:

| quantity | result |
|---|---|
| success | 50 of 50, first grasp candidate every time |
| stages | reached / grasped / lifted / carried / placed / released: 50 each |
| final cube offset from the mark | at most 1.0 mm x, 0.6 mm y |
| contact stop vs expected height | +1.3 to +1.6 mm |
| held width | 31.3 to 31.4 mm (see below) |
| wall time | 2.2 s a trial (234 commands at 15 Hz of sim time) |

Realtime sim server (paced like the arm): 3 of 3 at 18 s a trial, the demos' pacing; 5 of 5 recorded with the
server's recorder and converted with `episodes_to_lerobot.py` (same feature keys, shapes, fps 15 and gripper convention as cube_v3; 256-269 frames an episode against the teleop
set's 220, the hand's 95th-percentile speed 0.12 m/s against the demos' 0.17 before the plan speeds were raised to
the demos' values; the recorded task text is the instruction the policies were trained with.  Two things to set when
generating: the server's `--wrist-size 640x360` (cube_v3 is the ZED Mini's 16:9; the sim default is the D405's
640x480) and a realtime server (`--record` refuses a `--no-sim-realtime` server, whose recorder would sample
compressed time)).

The held width in sim is 31 mm for the 38 mm cube: the scene's red_cube is a scaled phone scan whose faces are not
flat and the fingertip pads sink in; the real hand reported 35.5 mm on the same cube (notes/baselines_plan.md).
The width check's 10 mm tolerance covers both.

## Acceptance tests (brief), status

1. Sim, exact state, 50 of 50 over random positions and rotations: see above.
2. Sim/real controller match: `scripts/replay_episode.py` replays a recorded episode's commands through a server and
   reports the tracking error; run one real key-pose episode through a sim server before generating data.
3. Real, known pose: `keypose_run.py run --robot-run --object-pose 0.4717 -0.084 0`, cube on its mark.  Confirms the
   primitives, the tool offset (grasp height 21 mm above the plane) and the contact stop on the real force estimate.
4. Real, estimated pose: `--pose-live data/scans/cube/primitives.json --trials 20`, operator confirms each outcome on
   the terminal (or the live pose judges when the arm is out of the shoulder view).  The grasp offset per trial is
   in the row (`grasp.pos_base` against the object pose).

## Station session (first real run)

1. Server: `.venv/bin/python scripts/robot_server.py --backend real --robot-run --wrist-camera zedmini --wrist-size 640x360 --record`.
   Home the arm.  Cube on its mark, target mark clear.
2. `MUJOCO_GL=egl .venv/bin/python scripts/keypose_run.py run --robot-run --object-pose 0.4717 -0.084 0 -v` and watch
   the printed primitives.  Expect: pre-grasp 10 cm over the cube, descent to 21 mm above the plane, held width
   about 35 mm, contact on lowering within 2 cm of the expected height.  If the contact stop does not fire
   (force estimate quiet), the stall rule stops it 8 mm late; lower `force_limit` in the plan.
3. Then `--pose-from-scan data/scans/cube/primitives.json` after a scan, then `--pose-live` for 20 trials.
4. Episodes: `.venv312/bin/python scripts/episodes_to_lerobot.py data/episodes --out data/lerobot/keypose_v1 --only-success`
   (same recorder and converter as the teleop sets, so action definition, rate, cameras, state fields and
   normalisation come out identical; the pacing is the demos': 16 cm/s travel, 6 cm/s descent, 3 cm/s lowering).

## Extensions for chained stages (built 2026-12-10)

The pour-over's stages reuse the pipeline with different plans, so the pieces the cube plan hard-coded moved into
the plan file, and the three things a press, a place-onto and a pour need were added.  Everything below runs in the
twin (`tests/test_keypose_extend.py`, 9 tests); nothing has run on the arm yet.

| addition | where | what |
|---|---|---|
| per-part grasps | `keypose/grasps.py`, `ObjectState.parts` | the generator iterates a scan's parts (`object_from_prims` keeps them): a handle tab or a kettle's handle arch becomes a top-down pinch off the object's centre (`Grasp.xy_obj`, `Grasp.part`).  A part the hand cannot reach down to (a taller neighbour's wall within 6 cm of the grasp point rising above the hand body, 4.5 cm over the fingertips) is skipped.  A dripper modelled as an 11 cm body plus a 16 mm tab yields the tab grasp; a kettle with a low tab beside a 20 cm body yields only the arch |
| object frames | `keypose/plan.py` | frame `object` (EE pose in a named object's yaw-only frame, offsets in object axes, `anchor: top` to measure from its top), frame `target` with `object: NAME` (the place point is that object's top centre; the held object's bottom lands on it).  Object frames start at the object's actual bottom (`ObjectState.lift`), so a cube stacked on the mug resolves at the mug's height, not the table's |
| plan-driven runner | `keypose/runner.py` | `stages`, `retry` (`through_stage`, `max_attempts`, `backoff_m`) and `clearance_m` come from the plan; a plan without a grasp (a press) runs straight through; `goal.check` picks the success rule: `object_on_target` (bench rule), `object_on_object` (`on`: the support; centres within 2 cm, bottom at its top within 2 cm, upright, released), `steps_ok`, `none` (operator) |
| chains | `keypose.runner.Chain`, `--plan A --plan B` | plans in sequence, each after the previous one's goal passed; one row per chain with the per-plan trials; stage ladder `plan:stage`; recording brackets each plan as its own episode, `reset` then `continued` |
| path primitive | `Primitives.follow`, motion `path` | waypoints run as one polyline at constant speed (ramps at the ends, orientation interpolated per segment); `path: {type: spiral, r0, r1, turns, start_deg, dz}` or `{type: waypoints, points}` round the step's resolved pose |
| press | `Primitives.move_until_contact`, check `contact` | unchanged primitive; the contact step's expected height is the resolved step pose, so a press onto an object top checks against that top |
| clearance rule | `Runner._set_clearance` | the plan's clearance is raised to the tallest object's top + what hangs under the hand (the grasp height, else 2 cm) + 5 cm, capped under the server's box; recorded per trial (`clearance_m`) |
| plan files | `keypose/plans/` | `cube_pick_place` (the built-in), `pick_place_on_object` (cube onto the mug, goal object_on_object), `press_top` (fist, approach, contact, retreat; goal steps_ok), `pick_spiral_place` (two turns from 3 cm in over the mark before setting down) |
| CLI | `scripts/keypose_run.py` | `--plan` takes a name in `keypose/plans/` or a path, repeated for a chain; `--sim-object NAME=BODY,shape,size...` (another twin body read live), `--known NAME=X,Y,YAW,shape,size...` (a fixed object, sim and real), `--place ASSET,X,Y[,YAW]` (sim: put an asset there each trial) |

Twin results (non-realtime sim server, bench scene plus a solid 8 cm x 8 cm "mug" the scan pipeline emitted; the
`synthetic_cup` asset is hollow):

| run | result |
|---|---|
| press_top on the cube | contact at the cube's top within 2 mm of the expected height, retreated, fingers reopened |
| chain pick_place_on_object -> press_top (2 cube starts, 0 and 30 deg) | both chains complete: cube on the mug within 2 cm, contact where the cube meets the mug top, then the press finds it 8 cm up; clearance raised 0.15 -> 0.163 m for the held cube over the mug |
| chain with the cube missing | stops after the first plan with `press_top: press: contact_height failed`, second plan not started |
| pick_spiral_place | 49-waypoint spiral (0.22 m of path at 8 cm/s) with the cube held, width unchanged, placed on the mark |
| replay of a recorded key-pose episode (`replay_episode.py`, realtime sim server, cube at the recorded start) | tracking against the recorded measured pose mean 1.3 mm, max 14.7 mm; the replayed pick puts the cube 0.9 mm from the mark (acceptance test 2, sim side) |

Still open for the pour-over: the scale as a state source and the feedback primitive built on it (how the scale
reports is the first question), twin assets for the mug and dripper through the scan pipeline and a hand-made
kettle, the switch-pressed and dripper-seated checks on the arm (sim has `object_on_object`; the arm falls back to
the operator), held-object tilt for the pour, and the real force threshold for a press (the 8 mm stall fallback is
longer than a switch's travel, so the force rule has to fire first).

## Known limits and what comes next

- Straight-line free-space moves with one clearance height per plan, raised above the tallest object listed in the
  state: enough for a sparse table; no obstacle planning (cuRobo if the table gets crowded).
- Top-down grasps only (centre or part); side grasps are the generator's next rule if the handle-tab and arch
  grasps fail on the real dripper and kettle.
- The pour needs a sensor-feedback primitive (scale) that does not exist yet; the plan format leaves `motion` open.
- `move_until_contact` reads the server's `f_ext` (sim: contact force on the hand; arm: libfranka's external force
  estimate, noisy at a few N).  The stall rule is the fallback.
