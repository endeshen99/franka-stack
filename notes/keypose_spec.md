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

## Known limits and what comes next

- Straight-line free-space moves with one clearance height: no obstacle planning (cuRobo when the mug, kettle and
  dripper share the table).
- Top-down grasps only; side grasps, the kettle handle and the dripper rim are the generator's next rules.
- One object per plan; the pour-over stages chain six plans with per-stage checks (the runner's stage ladder is per
  plan).  Path primitives (spiral, arc) and a sensor-feedback primitive (scale) are the two primitive types to add;
  the record format leaves `motion` open for them.
- `move_until_contact` reads the server's `f_ext` (sim: contact force on the hand; arm: libfranka's external force
  estimate, noisy at a few N).  The stall rule is the fallback.
