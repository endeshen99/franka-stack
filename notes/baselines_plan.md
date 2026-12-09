# Pour-over baselines: decisions, protocol, roadmap (settled 2026-11-30)

## Decided

- **Benchmark**: six pour-over subtasks: place dripper on mug; filter paper into dripper; scoop grounds; switch the
  kettle on; pour (lift, bloom, main pour, return); remove dripper. Development starts on an **orange cube
  pick-and-place** and upgrades to the six subtasks once the loop works end to end.
- **Policies, no fine-tuning**: teleoperation (reference on the six subtasks only, skipped on the cube); open VLAs
  via their DROID checkpoints: `pi05_droid` (openpi), `GR00T-N1.7-DROID`, MolmoAct2-DROID (optional third);
  frontier LLM agents: Claude Fable, GPT-6 Astra (OpenAI), Gemini Robotics-ER 2.
- **Harness**: Robocurve **Inspect Robots** (MIT, v1.0.0, Python 3.11-3.13, github.com/robocurve/inspect-robots).
  We write task definitions and ONE embodiment plugin backed by our FrankaArm / SimRobot (our guards, E-stop
  protocol and one-process rule stay in force). Their VLA adapters (OpenPI, GR00T, MolmoAct2, XPolicyLab
  websocket), agent policy, EvalLog, Rerun replay and reports are used as shipped. The plugin registers two
  embodiments on the same arm: joint-position (8-D absolute, 15 Hz, for VLAs) and end-effector (cm / deg deltas
  in the base frame, for the LLM agents). Fallback if the framework disappoints: a ~200-line runner of our own;
  task definitions carry over.
- **LLM agent**: generic tools only (move to pose / move by delta, gripper, take picture, sleep, done, give up).
  **No pour primitive, no commit gates, no task-specific engineering**: the goal is the base ability of the model.
  Low reasoning effort by default (Pantograph: more images beat more thinking). Two harness conditions: **bare**
  (images only) and **with pointing** (a generic pointing tool: model marks a pixel, ZED depth + hand-eye
  calibration return a robot-frame point, keypoints tracked across frames; Anthropic measured 6 % -> 32 % from it).
  Later variant: the same agent supervising MolmoAct2.
- **Compute**: policy servers on a rented Lambda GPU (A100 40 GB, ~$2/h; A10 24 GB suffices for pi05/GR00T alone),
  only during VLA sessions, reached from nt-box over an SSH tunnel, nothing exposed. Second Python environment
  `.venv312` (uv-managed Python 3.12) for Inspect Robots and LeRobot; the robot venv stays 3.14.
- **Safety / scene**: kettle UNPLUGGED for all autonomous policies ("switch on" judged by switch position);
  room-temperature water, hot water teleop-only. Operator (Ende) resets between trials and may stop a trial at any
  time (reasons: unsafe, hopeless); every stop is recorded as a failure with the stage reached.
- **Licences**: GR00T N1.7 weights are under the NVIDIA Open Model License (commercial use allowed; "Built on
  NVIDIA Cosmos" line on anything published that builds on it; GitHub's Apache 2.0 covers code only). No
  publication intent as of now.
- **Pour measurement**: visual (water visibly enters the dripper, no spill), no scale.

## Trial protocol (keep simple)

Five trials per subtask per policy (three where obviously hopeless), hand-placed layout on tape marks, no
deliberate randomization, five-minute cap (eight for the pour). Per trial: success (bool), **stage reached**
(one ordinal from a fixed 3-4 step ladder per subtask, e.g. reached / grasped / placed / released), duration,
end reason (done / give_up / timeout / operator_stop:unsafe / operator_stop:hopeless). Nothing else.

Cube task: cube ~55 cm out, ~10 cm toward the operator (+y), target square 20 cm away; ladder reached / grasped /
placed / released. First autonomous run on the arm in approval mode (Enter per motion chunk), then five free trials.

## Roadmap (station = Ende at the E-stop)

| # | Item | Mine | Station | Needs | Output |
|---|------|------|---------|-------|--------|
| 1 | `.venv312`, Inspect Robots + agent plugin, doctor passing | 0.5 d | - | - | env (DONE 2026-11-30) |
| 2 | Embodiment plugin (FrankaArm server in the robot venv, plugin as client; joint + EEF modes; guards in `step`; SimRobot backend; conformance tests) | 2-3 d | - | 1 | plugin (DONE 2026-11-30: `scripts/robot_server.py`, `bench/`) |
| 3 | Cube task in sim with the Claude agent, bare | 2 d | - | 2 | first sim numbers (task + CLI ready; BLOCKED on a valid Anthropic key, see progress below) |
| 4 | Station session one: table measurements (gate item 5), camera placement, hand-eye calibration of ZED + D405 | 0.5 d follow-up | 0.5 d | - | DONE 2026-11-30/12-01 (plane, calibrations, sim aligned); the 26 legacy layout tests stay deferred |
| 5 | Claude bare on the cube, 5 trials | 0.5 d | 40 min | 2, 3, measurements | **first real number**: 1/1 on 2026-12-01 (run stopped for cost; 4 trials to go) |
| 6 | Pointing tool (`contribute_tools`), Claude + pointing on the cube | 2 d | 1 h | 4, 5 | DONE 2026-12-01: sim Fable 1/1 with pointing (18 calls); station check passed; arm pointing result taken from Astra 1/1 (Ende: benchmark status sufficient, no further cube trials) |
| 7 | Astra + Gemini adapters (OpenAI-compatible path), cube bare + pointing | 1 d | 2 h | 6 | DONE 2026-12-01 at today's numbers (Ende): sim Astra 1/2, Gemini 0/2; arm Astra bare 0/2 / pointing 1/1, Gemini bare 0/1 / pointing errored (collision) |
| 8 | Lambda A100, openpi `pi05_droid` server + tunnel, OpenPI adapter vs our plugin; then GR00T, MolmoAct2 | 2 d | 3 h | 5 | nt-box side ready 2026-12-01 (robocurve's openpi adapter + `-E camera_names=exterior_cam,wrist_cam` pass the compat check); waiting on the Lambda server and the openpi-client install |
| 9 | Six pour-over task definitions (scene, ladder, cap, visual criterion) | 2 d | 1 h (ladders) | 3 | |
| 10 | Campaign: teleop reference + every policy on six subtasks | between sessions | ~15 h | 7, 8, 9 | all cells |
| 11 | Writeup: table from EvalLogs, bare vs pointing, DROID gripper mismatch stated | 1 d | review | 10 | |

Weeks: 1 = items 1-3 (+4 whenever possible); 2 = 5, 6, then 7 and 8 in parallel; 3 = 9 then campaign; 4 = campaign
and writeup. Operator time ~25 h total, GPU bill < $100.

## Research notes behind the choices

- Anthropic, "How Claude performs on robotics tasks" (Jul 2026): direct image-to-arm control 0-5.5 % on LIBERO;
  cursor/pointing tool 6 % -> 32 %; LLM supervising a VLA (MolmoAct) beats the VLA alone on novel tasks; code
  announced at github.com/safety-research/embody (not public on 2026-11-30).
- Pantograph, "Benchmarking Frontier LLMs on Robots" (Sep 2026): generic harness, 3 x 480p images per turn,
  parameterized moves, floor-collision warning instead of hard limits, 20 min / 96 turns; Astra 36 %, Fable 15 %,
  humans 100 %; low effort better; models falsely claim success; depth is the weak point. No code.
- FAEA (arXiv 2601.20334): Claude Agent SDK, script writing with privileged sim state, 85 % LIBERO, sim only.
- LEASH (arXiv 2611.14115): safety gates (task / action / commit) in front of agentic planners.
- RoboHarness (github.com/npow/RoboHarness, MIT): agent marks points, optical flow + depth back-projection track
  them; the model for our pointing tool.
- Inspect Robots Franka plugin (github.com/robocurve/inspect-robots-franka): franky over FCI, 8-D absolute
  joint_pos at 15 Hz, hard clamp per step, V4L2 cameras, attended-mode prompts; we reuse its conventions in ours.

## Progress log

### 2026-11-30: items 1-3

* Item 1 done: `.venv312` (uv, Python 3.12.16) with inspect-robots 1.0.0 and inspect-robots-agent 0.30.0.
* Item 2 done. Design as decided: `scripts/robot_server.py` in the robot venv holds the robot (FrankaArm / SimRobot /
  FakeRobot) behind a JSON-lines TCP API on 127.0.0.1:7447 and applies the guards itself (workspace box, z floor,
  5 cm / 15 deg per command, joint limits, 0.2 rad per command, 15 Hz pacing on the arm, impedance tracker with the
  teleop stiffness). `bench/franka_bench` is the Inspect Robots plugin: `franka_eef` (`eef_abs_pose`, rotation
  repr `none` = rotation vector relative to the start orientation, which is what the agent's `move_to` tool needs)
  and `franka_joint` (`joint_pos`, 8-D DROID layout). Both pass `inspect-robots doctor --embodiment`. The sim
  backend reports privileged success for `cube_on_target` targets (cube within 3 cm of the marker in xy, within
  2 cm in z, gripper open), so sim runs need no operator. A scripted oracle policy places the cube through the
  full `eval()` stack with the default guards (`bench/tests/test_bench.py`): success_at_end = 1.0.
* Provisional sim table: `sim/scenes/table_bench.xml` is 1.2 x 1.2 m (x -0.30..0.90, y -0.60..0.60) because the real
  table was extended and not yet measured; the cube layout is 55 cm out, +10 cm y, marker at -10 cm y. Replace the
  extents after station session one (item 4), together with the shoulder camera pose.
* Item 3: `cube_pick` task registered (`-T trials`, `-T scorer=operator|auto`, `-T jitter_m`), the CLI run works up
  to the model call. The run then fails with HTTP 401 "Invalid Anthropic API Key": the key in `.env` (file dated
  2026-10-30) is rejected by a plain `curl https://api.anthropic.com/v1/models` too, so it is revoked or wrong, not a
  plumbing problem. Needs a fresh key in `.env`; then the README command runs unchanged. The smoke-test log is
  `logs/bench/cube-pick_284b334d.json` (errored trial, no model output).
* Agent settings for the first sim numbers: `-P model=anthropic/claude-fable-5-2 -P images=on_demand -P effort=low`,
  default `max_llm_calls=100`, `max_speed_frac=0.1`; task cap 300 s. Use `claude-sonnet-5-5` for plumbing checks.

### 2026-12-01: first agent trials in sim (cube_pick, `franka_eef`, images on demand, effort low)

| Trial | Model | Sim | Turns | Env steps | Wall | Outcome |
|---|---|---|---|---|---|---|
| 1 | claude-sonnet-5-5 | stepped, 5 mm floor | 60 (cap) | ~1300 | ~10 min | no: grasped twice, dropped on lift, hit the 60-call cap while re-trying |
| 2 | claude-sonnet-5-5 | real-time, 12 mm floor | 59 | 640 | 285 s | **yes by the rubric** (cube fully inside the square, 3.5 cm off-centre); the old 3 cm radial check scored it 0 |
| 3 | claude-fable-5-2 | real-time, 12 mm floor | 31 | 297 | 472 s | **yes** (first attempt; cube 0.5 cm from the square's centre; waited for the gripper to settle before releasing) |

What trial 1 taught, fixed in commits be2682d / 4c70f91:
* The stepped sim only advanced while commands streamed, so the arm froze mid-motion while the model thought and
  every readback trailed its setpoint by ~1.7 cm; the servo itself converges to 0.2 mm given time. The server now
  runs the physics in real time (like the arm) and waits out one control period after each command before
  returning (act, then observe). Residual tracking lag at the end of a move is ~1 cm and the agent adapts to it.
* The finger pads reach 8 mm below the EE point; with the 5 mm floor the agent pressed them into the table while
  grasping (55 N) and the cube slipped out on lift, twice. Floor is 12 mm now (grasp height for the cube is 15 mm).
* "Gave up" in the log was the forced stop at `max_llm_calls=60`, set for the smoke test; the agent was on its
  third, correctly reasoned attempt. Use the default 100 calls for real trials.
* Success in sim is now "the cube's footprint lies inside the 10 cm square" (per-axis 3.55 cm for the centre),
  which is what the operator rubric says; the first check (centre within 3 cm radially) was stricter than the task.

Trial 2 behaviour worth knowing before the arm: the agent located both objects from the shoulder view, calibrated
image axes with small test moves, grasped at z = 0.017 on the first try, placed, then regrasped twice to nudge
the cube further onto the square. Its estimate of the square's centre was 4.5 cm off (it placed the cube where it
believed the centre was), so a pointing/depth tool (item 6) is the obvious next lever. Its own hindsight notes:
wrist camera axes are rotated relative to the table, the gripper takes ~2 s to close, descents land ~1.5 cm high.

Fable 5.2 at low effort solved it in one pass with half the turns, but each turn took ~15 s (472 s wall for 31 turns), so on the arm the five-minute wall-clock cap would have cut it off: either count the cap from the first motion, or accept ~8 min for the LLM policies on the cube and keep 5 min for the VLAs. Decide before item 5.

Protocol notes: the framework's `max_seconds` becomes an env-step budget (300 s -> 4500 steps at 15 Hz), not a
wall-clock cap; LLM latency dominates (trial 2: 640 steps in 285 s), so the five-minute wall-clock cap on the arm
is the operator's Esc, and in sim the practical cap is `max_llm_calls`. Cost per Sonnet trial was small; the Fable
trial below is the first real baseline number.

### 2026-12-01: item 4 done (station session one, 2026-11-30, plus the follow-up)

* Table: fingertip touches (`scripts/touch_points.py`, read-only, closed fingers) fit a plane
  `touch z = 0.0070 + 0.0281 x + 0.0011 y` (residual 3.4 mm), i.e. the top rises 1.61 deg along +x relative to
  the base; confirmed by a second set with the gripper vertical. y extents -0.611..0.581; the far x edge is beyond
  reach (0.869 touched). Marks: cube (0.4717, -0.084), target (0.4188, 0.1914), 28 cm apart. The real cube is
  orange; the target square is still to be made (tape; tell me the colour for `-T target=`).
* Server: `--table-plane` (default `real2sim/station_points.json`) makes the floor the plane's touch reading + 12 mm
  at every (x, y) instead of one `--z-floor`, and `place(..., z=None)` puts sim objects on the plane. The sim table
  in `table_bench.xml` is raised and tilted to the plane (sim touch = real touch within 2.5 mm at all six points).
* Cameras: ZED 2i at the left table edge, 0.71 m up, looking across and 42 deg down (taped); calibrated from the
  touched board, 0.72 px over 5 frames. D405 hand-eye: 20/20 poses, 0.10 px, 1.6 mm / 0.5 deg consistency. Both
  applied to the sim scenes; the sim shoulder render overlays the real frame (base, table edges, scale agree).
  Depth is for the pointing tool (item 6) and the operator; the VLAs see RGB only.
* `cube_pick` defaults: layout at the marks, instruction "Pick up the small orange cube and place it on the
  {target} target." Checklist D in `notes/station_session_1.md` is the station command for item 5.
* Not done: `robot.py` `TABLE_X/Y/Z` and the 26 legacy layout tests (deferred; not on the benchmark path).
* Target and cube, settled with Ende 2026-12-01: the target is the existing tape mark coloured black (no square);
  "placed" = the cube covers the mark. The cube is ~1.5 in (3.8 cm), so the sim cube is scaled to 3.8 cm and the sim
  check is the cube centre within 2 cm of the mark per axis. Instruction: "Pick up the small orange cube and place
  it on the black tape mark."
* Wall-clock cap, decided 2026-12-01 (Ende delegated the call): **10 min per trial for the LLM policies, 5 min for
  the VLAs**, on the cube and, until a subtask says otherwise, the pour-over subtasks (pour keeps its 8 min). Why:
  Fable 5.2 needed 7.9 min in sim at ~15 s per turn, and the arm paces the same 15 Hz, so a 5 min cap would score
  the model on latency rather than on manipulation; 10 min leaves one retry after a drop (trial 2 pattern) while
  keeping five trials inside an hour. The VLAs act at control rate, so 5 min of a VLA is 4500 control steps and
  already generous. The two caps are reported side by side in the writeup; the cap is the operator's Esc, the
  framework's `max_seconds` (`-T seconds=600`) is only a step budget.

### 2026-12-01: item 5, first trial on the arm (Fable 5.2, bare, cube_pick)

**Success, 1 of 1.** Operator verdict y (stage 4). 30 model calls, 9 min 15 s from the first call to `done`
(09:30:00-09:39:05), 419k input / 39k output tokens, about $4.90 at list price without caching. The run was
stopped after this trial for cost; the remaining four trials are open. `notes/real_trial1_first_last.jpg` is the
shoulder view before and after.

What the agent did (from the wire capture `logs/bench/wire/20261201_172936_960870e5/cube-e0/calls.jsonl`):
* Calls 1-7: located both objects in the first shoulder frame, approached in four steps from 25 cm down to 6.8 cm
  using the wrist camera to centre the cube. Call 8: noticed from the shoulder view that the fingertips were
  several centimetres beyond the cube, inferred the wrist camera looks ~6 cm behind the fingertips, corrected.
* Calls 11-17: descended; the readback settled 1.3-1.7 cm above the commanded z at low heights (commanded
  0.024-0.036, read ~0.045-0.049). It waited (sleep 1.5-2 s), judged it a steady offset with no contact force, and
  grasped at a readback of 0.045; the fingers stopped at 33 mm width (the cube is 38 mm, pads compress). Lifted.
* Calls 20-26: carried the cube over, aligned with the mark from the wrist view in four steps, set it down at the
  pick height, released only after the mark was hidden under the cube, waited for the fingers to open, lifted clear.
* Hindsight it wrote: the wrist camera looks ~6 cm behind the fingertips at the start orientation (an object
  between the fingers is at the bottom-centre edge of the wrist image); image-down = +x, image-right = +y; the
  controller settles 1-3 cm above the commanded z at low heights and keeps creeping for a few seconds.

Lessons for the protocol:
* The z offset near the table is partly the floor: at the cube mark the commandable floor is touch 0.0203 + 0.012
  = 0.032, so commands of 0.024-0.030 were clamped to 0.032 and the readback of 0.045 is 1.3 cm above that.
  The sim showed ~1 cm end-of-move lag too. Worth measuring once (command the floor, read back) and either telling
  the agent the floor height or tightening the tracker; the agent coped, but it cost ~5 calls.
* Ctrl-C at the next trial's homing gate ended the run with "cancelled: no log written": the EvalLog (with the
  verdict) was lost, only the wire capture and frames survived. Fixed: `q` at the homing gate stops the run through
  `Readiness(False)` and the log with the finished trials is written. Use `q`, never Ctrl-C, to stop between trials.
* Per-trial cost at Fable 5.2 list price is ~$5 bare; five trials ~$25. Prompt caching would cut the input side
  (the system prompt and tool list repeat every call); check whether the agent policy sends cache_control.
* Timing: 30 calls in 9.3 min is inside the 10-minute cap with little margin; the cap stands, but a drop-and-retry
  would not fit. Keep the cap and report the time to `done` with each trial.

### 2026-12-01: item 7 adapters, sim smoke runs (keys for OpenAI and Gemini added to `.env`)

Both frontier competitors run through the same agent policy and tools as Claude, no adapter code of ours:
* **GPT-6 Astra**: `-P model=openai/gpt-6-astra -P wire=responses`. On the default chat wire OpenAI rejects
  function tools with `reasoning_effort` for this model (HTTP 400); the Responses wire is the fix the harness
  itself suggests. 8-call smoke run: pictured, approached, descended, closed before the move converged, carried
  nothing, gave up at the cap (`logs/bench/cube-pick_3de23113.json`). `gpt-6.2-astra` also exists on the account.
* **Gemini Robotics-ER 2**: `-P model=google/gemini-robotics-er-2-preview` (chat wire through Google's
  OpenAI-compatible endpoint). 8-call smoke run: pictured, then searched for the cube on the wrong side (+y) with
  the cube at y = -0.084, gave up at the cap (`logs/bench/cube-pick_68b1e37e.json`). A left/right confusion in
  the first frame; a full run will tell whether it recovers.
* Smoke runs are plumbing checks only (8 calls, one trial, auto scorer); the comparable numbers come from the
  item 7 cube trials in sim (5 each, default 100 calls) and on the arm. Claude's sim result stands at 1/1 (Fable
  5.2, 31 turns).

### 2026-12-01: item 7, GPT-6 Astra on the sim cube (2 trials, full budget) and the Gemini quota

| Trial | Outcome | Calls | Wall | Env steps | Tokens in (cached) / out |
|---|---|---|---|---|---|
| Astra 1 | **success** (cube on the mark, auto scorer) | 34 | 2.6 min | - | 251k (208k) / 2k |
| Astra 2 | gave up: "repeated closures reached zero width without lifting the cube" | 64 | 4.9 min | - | 750k (671k) / 4k |

Both trials together: 606 env steps, 7.6 min. `logs/bench/cube-pick_0cfc6598.json`. Astra at low effort on the Responses
wire answers in ~4.5 s per call (Fable 5.2: ~15 s), so it takes 2-3x the calls in the same wall time and hit 64 calls
on the failed trial; it also leans on OpenAI's prompt cache (most input tokens cached after the first call). Its
hindsight on the failed trial names the same two rig facts Fable found on the arm: the wrist image centre is not the
grasp centre, and low z targets stop above the commanded height. Score so far in sim: Fable 5.2 1/1, Astra 1/2.

**Gemini Robotics-ER 2: 0 trials.** Both errored with HTTP 429 "Quota exceeded for metric
generate_content_free_tier_requests, limit 20 per day, model gemini-robotics-er-2-preview": the Gemini key is on the
AI Studio free tier (20 requests/day, which the 8-call smoke run already used). It needs billing enabled on that
Google AI Studio project (or a key from a billed project); then the same command runs unchanged
(`logs/bench/cube-pick_18a4bfda.json`).

### 2026-12-01: item 6, pointing tool (`-E pointing=true`)

What it is: the embodiment contributes one tool, `locate(camera, x, y)`: a pixel of the last image the model
received (shoulder 640x360, wrist 640x480) becomes a base-frame point, with its height above the table top, the
distance from the camera, the method, and the offset from the fingertip point. The server answers for the frame
the model actually saw (it remembers per camera the capture time, the EE pose and what depth needs).
* Sim: depth rendered from a physics snapshot taken with the frame (`mj_copyData`, so a snapshot per frame costs
  nothing noticeable; depth is rendered only when `locate` is called). Tests: 1.8 mm (shoulder) / 0.2 mm (wrist)
  from the true cube top, table pixels 0.3 mm from the plane.
* Station, wrist (D405): the aligned depth stream now runs beside colour (`cameras.py`); point = depth at the pixel
  through `T_base_ee(at capture) @ T_ee_cam` (hand-eye of 2026-11-30); falls back to the table plane when depth
  is missing there. Station, shoulder (ZED over UVC, no SDK depth): the line of sight through the calibrated
  `T_base_cam` meets the measured table plane: exact for marks and anything flat, biased for object tops (the tool
  says so and suggests the wrist). The fake backend runs the same geometry with the real calibration (tests).
  Untested on hardware until checklist E (20 min): `scripts/locate_check.py` against a fingertip touch.
* Trial, Fable 5.2 effort low, sim, one trial: **success**, 18 model calls, 141 env steps, 75 s wall, 6 `locate`
  calls, 157k in / 4.3k out tokens, about $1.40 (`logs/bench/pointing/cube-pick_90a668fc.json`). Bare, the same
  model needed 31 calls / 297 steps / 472 s in sim and 30 calls / 555 s on the arm. With pointing it located both
  objects from the first wrist frame (2 calls), moved over the cube, re-located twice from closer (0.469, -0.073
  then 0.468, -0.085 against the true 0.4717, -0.084), grasped at the first attempt, located the mark twice from
  above (0.414, 0.193 against 0.4188, 0.1914), and released; cube released over the mark. It also noticed and compensated
  the 1.5 cm readback offset near the floor on its own.
* Why so much faster: the agent stops calibrating image axes with test moves and stops guessing distances; each
  `locate` replaces two or three look-and-move turns. Output tokens fell 9x (4.3k vs 39k on the arm bare).
* Caveat for the comparison: the sim trial ended on the privileged success check at release; a real trial runs
  until the agent says done, adding a lift and a final look (2-3 calls).

### 2026-12-01: item 8, nt-box side

* The OpenPI adapter is robocurve's, shipped in `inspect-robots-franka` (installed into `.venv312`, no `[franka]`
  extra): `--policy openpi`, DROID wire format over the openpi websocket (`host`/`port` default 127.0.0.1:8000,
  `actions_are_velocity=true`, `velocity_action_scale=0.2` rad per 15 Hz step, `action_horizon=15`,
  `replan_interval=8`, images padded to 224). It reads images named `exterior_cam` / `wrist_cam` and the 8-D
  `joint_pos` state, emits 8-D absolute `joint_pos` with gripper 1 = open: our `franka_joint` contract. New
  `-E camera_names=exterior_cam,wrist_cam` renames our shoulder/wrist for it (test: compat report has no errors).
* `openpi-client` installed (Ende, from Physical Intelligence's git; it pins numpy 1.26 in `.venv312`, the harness
  tests still pass). Wiring proven without a GPU: `scripts/mock_openpi_server.py` speaks the openpi websocket
  protocol and answers a constant velocity chunk; `--policy openpi --embodiment franka_joint -E backend=sim
  -E camera_names=exterior_cam,wrist_cam` ran a 300-step trial against it: 38 inferences, DROID keys with 224x224
  padded images and the prompt, j1 integrated from the velocities at our 0.05 rad/step guard up to the joint limit,
  gripper polarity right (stayed open). `logs/bench/vla_dry/cube-pick_7d160b89.json`.
* Still needed: the GPU box
  (`uv run scripts/serve_policy.py --env=DROID` on Lambda, A10 suffices for pi05_droid), the SSH tunnel to
  127.0.0.1:8000. Then: a dry run against the fake backend, the sim cube, the arm (5-minute cap for VLAs).

### 2026-12-01: item 7, Gemini Robotics-ER 2 on the sim cube with the billed key (2 trials)

**0/2.** Trial 1 spent all 100 calls without a grasp; trial 2 gave up after 98: "I cannot locate the small orange
cube because it is too small or occluded from the wrist and shoulder camera views." 1139 env steps, 11.5 min, ~2.3M
input tokens per trial (mostly cache reads). `logs/bench/cube-pick_9dfc83fe.json`. Sim tally: Fable 1/1 bare and
1/1 with pointing, Astra 1/2, Gemini 0/2. Gemini's failure mode is perception at this image size (640x360 shoulder,
the cube ~10 px); the pointing tool or a zoomed capture would be the first thing to try for it, after the arm.

### 2026-12-01: item 6 station check (checklist E) and the ZED SDK fix

* First pass: wrist depth path within 7 / 1 / 4 mm of the cube top; shoulder 2.5 cm off the tape mark. Cause: the
  server read the ZED over plain UVC (raw left image) while the calibration used the SDK's rectified image; the
  factory file shows the principal points 7 x 12 px apart plus k1 = -0.073 barrel distortion, which at ~1.1 m and
  42 deg down is the 2.5 cm.
* Fix (commit below): `cameras.ZedSDK` opens the ZED through pyzed in a grab thread (rectified left HD720 + depth
  NEURAL_LIGHT, SDK intrinsics), UVC stays as the fallback with the raw model (`extrinsics.zed_raw_left_model`,
  pixel undistortion) and `--zed-uvc` to force it. The shoulder now has depth, so `locate` returns method
  "depth" for both cameras.
* After the fix: tape mark from the shoulder 3 mm x / ~10 mm y / 3 mm z (the y is my reading of the mark's
  centre in the image); the cube's bottom edge within 2 mm. Wrist within 8 mm x/y; its z drifts ~1 cm over seconds
  at 53 cm range (D405 beyond its best range at the home height), stable within 3 mm per frame; depth lookups are
  now a 5x5 median and the tool text tells the model to point from close by.
* Item 6 is complete: the pointing variant can run on the arm (`-E pointing=true`).

### 2026-12-01: item 7 on the arm, GPT-6 Astra bare, 2 trials (operator Ende, 10-minute cap)

| Trial | Verdict | Calls | Wall | Cost | What happened |
|---|---|---|---|---|---|
| 1 | n, stage 1 | 21 | 1.9 min | $0.37 | first close on air (wrist-camera offset), then OUR BUG: the gripper width readout froze at 59.7 mm while the fingers were open, Astra concluded "the gripper is no longer responding" and gave up |
| 2 | partial (stage 3 reached, then lost) | 72 | 8.5 min | $2.20 | 7 grasp attempts: centred the cube in the wrist image and closed 10 cm beyond it, read the shoulder view, corrected the wrong way (+14 cm), then back in steps; grasped on attempt 7 (held width 35.5 mm); carried it, set it down about 1 cm off the black mark, released; then regrasped to centre it, missed, and nudged it further off; gave up with the cube beside the mark |

Logs `cube-pick_a109c381.json` (trial 1) and `cube-pick_d00501ce.json` (trial 2, operator note: the cube had been
set down ~5 cm off its start mark for this trial; cube finally beside the tape). Astra's own hindsight matches
Fable's on the arm: the wrist image centre is not the fingertip centre; short moves leave 1-3 cm of lag; the
grasp that worked was commanded at z 0.028 with a readback of 0.044.

Astra vs Fable on the arm so far: Fable 1/1 in 30 calls (9.3 min, ~$4.90); Astra 0/2 (one partial) in 21 + 72
calls (~$2.60 total, cached input). Astra acts about three times faster per call, commits to a grasp before the
arm has settled, and needed the failed closes to discover the camera offset that Fable inferred from one
shoulder frame. Gemini on the arm is next.

Three station bugs found and fixed between the two Astra trials (all pushed):
* Gripper width readout frozen while a gripper command stays "in flight" (the driver does not poll during a
  command; a command whose future never resolved froze it for good). Watchdog: after 2.5 s the command is
  treated as finished and polling resumes. The server also hung on Ctrl-C for the same reason (`kill` needed).
* Homing move ended in a `joint_motion_generator_acceleration_discontinuity` reflex with the arm at HOME_Q; the
  run aborted and the robot stayed in error. `home()` now recovers a robot in error first, waits for standstill,
  and accepts a reflex at the end of the move when the arm is at home; new `recover` op; the embodiment's health
  check recovers a leftover reflex instead of refusing the run.
* `agent_tail.py` did not read OpenAI's Responses wire.

### 2026-12-01: item 7 on the arm, GPT-6 Astra WITH POINTING, 1 trial

**Success, verdict y.** 23 calls, 1 min 51 s from the first call to `done`, 175 env steps, 4 `locate` calls,
$0.38. `logs/bench/cube-pick_0f03d05f.json`. First `locate` from the shoulder, then from the wrist at close range
(cube top at z 0.041); the fingertips went to x 0.473, y -0.080 (mark: 0.4717, -0.084) and the FIRST close held
the cube at 33.5 mm; carried to the mark, `locate` on the tape from the wrist (0.417, 0.204; mark 0.4188,
0.1914), set down, released, confirmed from the wrist. Hindsight: use close wrist depth (the high shot
underestimated the cube top), moves end 1-2 cm short, gripper commands take about a second.

Bare vs pointing, same model, same arm, same morning: 0/2 (one partial, 72 calls, 8.5 min) vs 1/1 (23 calls,
1.9 min). The tool removes the two things bare Astra could not infer, the wrist camera's offset from the
fingertips and the object height; it still had to manage the tracker's 1-2 cm settling lag itself and did.

### 2026-12-01: item 7 on the arm, Gemini Robotics-ER 2 bare, 1 trial

**Fail, verdict n.** 43 calls, 2.6 min, 286 env steps; it called `done` claiming "grasped it and transferred it to
the black tape mark" with the cube untouched on its start mark. `logs/bench/cube-pick_bc7221cf.json`. Two full
pick-and-place cycles with an empty hand: closed at x 0.505 then 0.534 (cube at 0.472: the wrist-centre
overreach, 3-6 cm), lifted within two seconds of closing, carried to the mark, released, and never once read the
gripper width (0.2 mm = shut on nothing) that Claude and Astra checked right after every close. It noticed the
cube still at its start from the shoulder view once, re-tried the identical sequence, and declared success. About
3 s per call. Hindsight it wrote: the wrist image axes (+x down, +y right at rz 0) — true, and the one thing it
did learn. Pointing run next: the tool gives it the cube position; the grasp check stays its own problem.

### 2026-12-01: item 7 on the arm, Gemini Robotics-ER 2 WITH POINTING, 1 attempt (errored)

Ended at call 21 (73 s, 96 steps) by libfranka's `cartesian_reflex`: descending to z 0.035 at x 0.503, y -0.036
while opening the fingers (which open along x), one finger came down on the cube at (0.472, -0.084).
`logs/bench/cube-pick_e43be562.json`, no verdict (the harness aborts the run on an EmbodimentFault).
Tool use: 5 `locate` calls, four of them on the table next to the cube (pixel choices a few cm off; the tool
answered "-0.2 cm above the table top" each time) and Gemini moved to those points regardless; it never used the
reported height, which Astra read correctly the same hour. Two closes on air before the reflex, again without
reading the gripper width. Pointing helps Gemini less than Astra because its pixels are off the object.

To do before the next session: a reflex during a trial should end THAT trial (termination "collision", recover,
next gate) rather than abort the run; today it cost the second Gemini trial.

**Arm tally 2026-12-01:** Fable bare 1/1 (30 calls, 9.3 min). Astra bare 0/2 (one partial), pointing 1/1
(23 calls, 1.9 min). Gemini bare 0/1 (done with an empty hand), pointing: errored (collision reflex).

### 2026-12-01: policy list settled (Ende)

Teleoperation; pi0.5 (`pi05_droid`) and GR00T N1.7 (`GR00T-N1.7-DROID`); Astra and Fable (Gemini stays at its
cube numbers). MolmoAct2 is dropped. GPU: an A10 24 GB serves either VLA alone (openpi needs > 8 GB, GR00T 16 GB+),
one at a time; both at once needs an A100 40 GB. GR00T's backbone (nvidia/Cosmos-Reason2-2B) is gated on
Hugging Face: request access and `huggingface-cli login` on the GPU box before the GR00T session. GR00T-DROID's
action tag is OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT (relative targets): the adapter mapping onto our 8-D joint
contract is to be checked (robocurve's gr00t policy ships in their yam / g1 plugins with 14/16-D contracts).

### 2026-12-01: item 8, both VLAs served from Lambda (A10, us-east-1), sim plumbing done

GPU box: 1x A10 24 GB, Virginia (chosen for the region where the A10, A100 40 GB and A6000 overlap), persistent
filesystem `franka-pour-over` holding the code checkouts and the model caches (`cache/openpi`: pi05_droid 11.6 GB,
`cache/hf`: GR00T-N1.7-DROID + Cosmos-Reason2-2B). Lessons: a Python venv on the network filesystem is unusable
(imports take minutes, `uv pip install -e .` crawled the tree for 10 min); venvs live on the instance disk under
`~/venvs`, rebuilt by `serve_pi05.sh` / `serve_groot.sh` on the filesystem (README there). gsutil's first copy of
the pi05 checkpoint left one file with a bad crc32c on NFS; `gsutil rsync` fixed it, checksum verified. GR00T's
`uv sync` needs `git lfs pull` first (the repo stores an aarch64 wheel in LFS and uv reads it even on x86_64).
With `XLA_PYTHON_CLIENT_MEM_FRACTION=0.40` both servers share the card: pi05 9.3 GB (port 8000), GR00T 6.3 GB
(ZMQ port 5555); tunnel from nt-box `ssh -f -N -L 8000:127.0.0.1:8000 -L 5555:127.0.0.1:5555 ubuntu@<ip>`.
Through the tunnel: pi05 0.5-0.8 s per 15-action chunk (first call 14 s, compile), GR00T 1.0 s per 40-action chunk.

GR00T-N1.7-DROID's modality config (queried from the server): video T = 1, state eef_9d / gripper_position /
joint_position, action 40 x (eef_9d, gripper_position, joint_position), language key
`annotation.language.language_instruction`. Its `joint_position` actions are absolute targets (first row 0.08 rad
from the current joints, as NVIDIA's own DROID client applies them); our plugin `gr00t_droid` executes 15 of 40.

Sim plumbing (no hardware): pi05 `logs/bench/vla_sim/cube-pick_3f05f8af.json`, 1 trial to the 300 s cap, no
faults/clamps, hovered and swept between cube and mark without a grasp. GR00T `cube-pick_73cc55f6.json`, 120 s cap,
120 inferences, no guard events: went straight to the cube, hovered with it between the fingers (stage 1), opened
and closed the gripper, never lifted. Neither is expected to work on rendered images; both plumbings hold.

### 2026-12-01: item 8 on the arm, pi05 attempt 1 (fault) and the joint-servo fix

First arm trial: 52 steps, 7 inferences (0.6-1.2 s), the arm swung up and forward at the harness cap (0.05
rad/step) and libfranka raised `joint_motion_generator_acceleration_discontinuity`; the trial ended as a fault
(`logs/bench/cube-pick_eaa2ea0e.json`, operator n) and the health check before trial 2 found the robot still in
error (recovered through the server). Cause: the joint servo streamed a JointMotion per tick at effective dynamics
0.1, the same preemption mechanism that gave the Cartesian reflexes in October (clean at 0.05). Fix 601920c:
`FrankaArm.servo_joints()` at effective dynamics 0.05 (`--joint-servo-dyn` to raise at the station), targets
pulled to within 0.1 rad of the measured joints, `return_when_finished=False`. Consequence to record with the VLA
numbers: the arm follows the policies at ~0.13 rad/s on the big joints, slower than a DROID rig.

### 2026-12-01: item 8 on the arm, the joint servo settled on a torque tracker; first VLA trials

Three arm starts, three servo lessons, all fixed and pushed the same hour:
1. pi05, streamed JointMotions at effective dynamics 0.1: `joint_motion_generator_acceleration_discontinuity` at step
   51 (`cube-pick_eaa2ea0e.json`). Cap to 0.05 + continuity clamp (601920c).
2. pi05 at 0.05: 1609 steps clean (`cube-pick_7d63d3c7.json`, operator n: hovered high over the far side of the
   table, cube at the edge of the wrist view, never descended). Then the homing before GR00T: "Move command
   preempted!" (the keep-alive motion), then the discontinuity reflex at the START of the homing move with
   control_command_success_rate 0.6 (1fc178e, 3254a51). GR00T at 0.05: the reflex again at step 96
   (`cube-pick_760130a0.json`) while it was descending onto the cube, centred in the wrist view.
3. Streamed JointMotions are not reliable at any speed we tried. `servo_joints` now drives franky's
   `JointImpedanceTrackingMotion` (torque control, like the Cartesian tracker the LLM policies use; 94ffc97).
   GR00T on it: 864 steps / 58 inferences / 120 s, no reflex, no guard event (`cube-pick_f0fea8fb.json`).
Also: `-E wall_seconds=120` (745b89c) because the harness budget counts control steps and a VLA on the arm makes
~5-7 steps/s of wall time (pi05's "300 s" ran 14 min).

**VLA arm tally 2026-12-01 (cube on its mark, shoulder camera behind the robot):** pi05_droid 0/1 (hovered,
operator-ended at 1609 steps), GR00T-N1.7-DROID 0/1 (hovered and drifted toward the mat and mugs, 25 gripper
closes in the air, 2 min cap) plus one reflex-aborted attempt each. Neither VLA descended to the cube on the arm;
in sim GR00T did (hovered with the cube between the fingers, stage 1). Both ran at the tracker's pace, slower
than a DROID rig (joint stiffness 150 Nm/rad, references within 0.1 rad of the measured joints).

Reading of the failures (Ende's and mine): the exterior camera. DROID's exterior cameras stand beside or in front
of the table looking at the arm; ours is behind the robot, so the policy sees the back of its own forearm with the
gripper occluded for most of a reach, and the dark mats and mugs of the pour-over station fill the frame behind the
cube. Both policies drifted toward that clutter. Next experiment, one trial per VLA: the ZED on a stand beside the
table facing the arm (a DROID-like view), same cube mark, prompt unchanged. Second-order: a plainer background
(cube and mark moved forward onto bare wood), and the D405 wrist view, which looks ~6 cm behind the fingertips
where DROID's ZED Mini looks at them.

### 2026-12-01: item 8, evening: wrist roll finding, rotated-wrist trials, VLA motion statistics

Preview (`scripts/cam_stream.py`) with the arm at home: the wrist image has the robot base at its top edge, no finger
in frame, and a hand moving along +x goes DOWN in the image. DROID's wrist camera looks along the fingers with the
reach direction UP and the fingers entering from the bottom: our D405 is on the right side of the hand (base-facing)
but rolled 180 deg and tilted to look ~6 cm behind the fingertips. `-E rotate=wrist=180` (760edba) fixes the roll
in software; the tilt needs a bracket (DROID's mount STLs saved under `real2sim/hardware/droid_hand_camera/`).

Rotated-wrist trials (cube on its mark, 120 s wall cap, operator n both):
* pi05 `cube-pick_c8efdcb4.json`: 463 steps, 58 inferences; "moved around pretty violently" (Ende). Its commanded
  motion is the same as before the rotation: 59% of joint-steps at the 0.05 rad cap, a direction reversal every
  5 steps, 1.4-2.4 rad of travel on every joint. The old streamed servo (effective dynamics 0.05) had been low-pass
  filtering that into a slow hover; the joint tracker follows it.
* GR00T `cube-pick_da4c83f2.json`: 826 steps, 56 inferences, 0.009 rad/step but a reversal on 46% of steps
  (jitter), reached low and forward past the cube to the far side of the table (x ~0.7), wrist view on bare wood
  and the mat edge, 12 gripper closes in the air. Same drift toward the mat as before the rotation.

Adapter check: DROID's own controller applies a normalised joint velocity of 1 as 0.2 rad per 15 Hz step
(`robot_ik_solver.max_joint_delta`), which is robocurve's `velocity_action_scale` exactly; our harness cap of
0.05 rad/step is four times gentler than a DROID rig. pi05's flailing is the policy on our observations, not the
conversion. `scripts/vla_trial_stats.py <log>` prints these statistics per trial.

**VLA arm tally 2026-12-01 (final):** pi05 0/2 (hover; flail), GR00T 0/2 (drift to the mat, twice), one
reflex-aborted attempt each before the torque tracker. Open hypotheses, in the order to test: (1) wrist tilt so the
fingertips are in frame (bracket), (2) exterior camera moved ~40 cm forward along +x to a side-on DROID view,
(3) background: mats and mugs out of the exterior frame or the cube forward on bare wood. Item 8 closes at these
numbers unless one of these is tried; the gripper (DH AG-105-145-W-S as a 2F-85 stand-in) is a later question.

### 2026-12-01, late: exterior camera moved, table cleared; third trial per VLA; pi05 replay diagnostics

Exterior ZED moved from beside the base to a lower, nearly level view (robot at the right edge, table filling the
frame; still looking along +x rather than across); USB through a dongle failed twice (USB 2 bus, then dropped) and
works on the dongle's USB 3 side. Mats, kettle and mugs removed for the GR00T trial. Wrist image rotated 180 deg.
* pi05 `cube-pick_64b13ef4.json` (mats still on the table): 321 steps, 41 inferences, 58 s; went to the kettle /
  mat area, gripper commanded CLOSED from step 0 (94% of steps). Replaying its first observation to the server:
  raw output gripper 0.02 (= open), |v| mean 0.13 (no saturation), same with the wrist un-rotated, blank, or the
  exterior blank; with gripper state = 1 (closed) the policy answers 0.75 (keep closed) and changes its motion. So
  pi05 keeps a closed gripper closed; a wrong or closed gripper at trial start ruins its trial. The server read the
  width as 0.000 after the trial; whether the fingers were open at the start is unverified (check visually after
  every homing from now on).
* GR00T `cube-pick_e0f439c7.json` (table cleared): 519 steps, 35 inferences; reached the cube region (cube large at
  the top of the wrist view = ahead of the fingertips), then drifted past and hovered 15-20 cm up over bare wood,
  reversal rate 50%, 17 gripper closes, operator "swung around". Reading: our wrist camera looks behind the
  fingertips, so the cube leaves the wrist frame exactly when the gripper comes over it; a policy that keeps the
  object in view cannot converge on it. Clearing the table did not change the hover; the exterior move did not either.

**Tally 2026-12-01 (final):** pi05 0/3, GR00T 0/3 on the arm (plus one reflex-aborted attempt each). Nothing
further without hardware: ZED Mini on the wrist in a bracket that shows the fingertips (software ready:
`--wrist-camera zedmini`), then one trial per VLA with the table cleared and the exterior camera as it now stands.

### 2026-12-02: teleop recording infrastructure (item 10 prerequisite; fine-tuning data)

Checked the adapter points raised in the side chat against the installed code: inspect-robots-franka clips the
DROID velocities to [-1, 1] and integrates them at `velocity_action_scale` 0.2 rad per 15 Hz step (DROID's own
`max_joint_delta`, see the 2026-12-01 adapter check), gripper polarity wire = 1 - droid both ways
(`policy.py` lines 118 / 145), a 0.1 gripper deadband (`gripper_deadband`), FR3 joint limits inset 0.05 rad
(`config.py`), no inference timeout on the openpi client. All as described; nothing to change on our side.

Built the recorder (`recorder.py`, commit this entry's): one format for teleop, agent and VLA episodes, at the
robot-server level AND in teleop (teleop drives `FrankaArm` directly, so it carries its own recorder; both report
every command to it). 30 Hz samples of state + the last command (Cartesian target, joint target, gripper), both
cameras as MJPEG, per-episode task / subtask / source / start_state (reset vs continued, set by homing) / success.
`scripts/replay_episode.py` replays an episode's commands through the server (the open-loop proof, to run on a few
episodes before collecting many); `scripts/episodes_to_lerobot.py` writes LeRobot v2.1 (openpi pins lerobot at
0cf8648, v2.1 era; GR00T reads v2 + `meta/modality.json`) at 15 Hz with idle trimming and every action form stored.
Checked end to end on FakeRobot + synthetic cameras and on the MuJoCo server backend (renders as camera frames,
26 Hz effective with two renders per tick); tests in `tests/test_recorder.py` (7, the conversion one in `.venv312`).

Next at the station: record 2-3 teleop episodes of the cube pick with `--record`, replay one through the server,
convert, and validate the dataset with `LeRobotDataset` on the Lambda box before any real collection. Camera
placement first (the ZED Mini bracket): episodes recorded before the camera move are not reusable.

### 2026-12-02, afternoon: first teleop recording attempt on the arm; homing reflex at the start of the move

Station: D405 back in the yellow bracket after the caliper session, both cameras on USB bus 004, Quest on USB
(`scripts/quest_awake.sh` OK), nothing else holding the arm. `teleop.py --robot-run --home-first --record` found
the arm far from home (q2 +57 deg, q4 +37 deg, q6 +119 deg off HOME_Q, i.e. the wound-up wrist of 11-30 was
never unwound) and the homing JointMotion was aborted by libfranka at 0.0 s:
`joint_motion_generator_acceleration_discontinuity`, control_command_success_rate 0.4. Nothing moved; the robot
stayed in the reflex. Same start-of-motion signature as 12-01 (0.6, second attempt clean): most of the first 100
command packets late, the robot-side generator sees a jump. The server's homing already recovers and retries since
12-01; teleop's `--home-first` did not, it just reported the error. `teleop.home_with_recovery()` now does what
`GuardedRobot.home()` does (recover a robot in error first, start from standstill, on a reflex recover and accept
if at HOME_Q else one more move); three tests. Box load at the time: admin's desktop session active (Firefox
~1/3 core, gnome-shell, web content), ZeroTier; the control thread is SCHED_FIFO (franky RealtimeConfig.Enforce,
rtprio 99 available), so that should not reach it. If the retry also starts at a low success rate the timing
problem is sustained and the control-thread scheduling is the next thing to look at.

**Same afternoon, outcome:** second attempt homed (the retry), tracking + alignment checks passed, one 33.5 s teleop
cube pick recorded as `ep_20261202_143539_e95f` (1003 steps at 29.96 Hz; shoulder 98 % / wrist 100 % fresh frames,
longest repeat 2 frames; 1 late tick; Cartesian command on 86 % of steps, age 1-12 ms; gripper close / grasp /
open events; success). Wrist stills at the grasp show table only, no fingers, no cube: the D405 problem, as
expected, so this is a pipeline proof, not training data. Open-loop replay through the server
(`replay_episode.py --speed 0.5`): 502 commands at 15 Hz, tracking vs the recorded pose mean 5.1 mm, max 17.2,
final 5.0; the gripper read 34 mm after the replayed close, i.e. it closed on the cube again. Conversion
(`episodes_to_lerobot.py --only-success`): 1 episode / 502 frames at 15 Hz, both videos (mpeg4), parquet without
NaNs, the empty false-start episode skipped. Left to do on the data path: `LeRobotDataset` load on the Lambda box.

The start-of-motion reflex happened again in the server's own homing (first JointMotion after connect, recovered,
second move clean): three connections today, the first move of each aborted at 0.0 s with a low
control_command_success_rate, the retry always fine. Box: governor `powersave`, intel_idle with no C-state cap on
the kernel line. Franka's RT-setup guidance is performance governor / no deep C-states; a control thread waking
idle cores is the textbook cause of a packet burst lost in the first cycles. That is admin's config (sysfs/GRUB),
not ours; raised with Ende. The retry covers it meanwhile.

### 2026-12-02, evening: ZED Mini on the wrist (rev-4 print), first light, bracket rev 5

Ende printed and mounted rev 4 with the Mini. USB: the Mini enumerated only its USB 2 half (IMU HID, no video,
SDK "ZED-M serial 0 NOT AVAILABLE") on every port of the GenesysLogic dongle and on a PC port that turned out to be
USB 2 only (root port 11, no SuperSpeed peer); on a PC port of the onboard ASM107x hub beside the 2i it came up at
5 Gb/s, S/N 15750990. Both ZEDs stream HD720@30 together on that hub (30.1 + 30.1 fresh frames/s). `cameras.py`
did not recognise the SDK's model string "ZED-M" (it looked for "ZED_M"): fixed, model compared without punctuation.
First light (`real2sim/hardware/zedmini_wrist/first_light.jpg`): closed fingertips at row ~270 of 360 (design 275),
table above them, bracket out of frame, image upright for DROID (no 180 deg rotation for this camera, unlike the D405).
Ende's two findings on the print: (1) the two lenses sit asymmetrically about the gripper. Confirmed from Stereolabs'
STEP: pods at -22.75 / +40.25 from the body centre, pair midpoint 8.75 toward the open end; rev 4 centred the body.
Rev 5 centres the stereo pair (`LENS_CENTRE = "pair"`, cradle moved 8.75 toward its closed end; `--lens-centre left`
would centre the left eye, the image the policies see). (2) Tongue 5.6 proud instead of Franka's 5.2 (`TONGUE_EXTRA`,
the STEP's tip face extruded 0.4; the yellow bracket's 6.0 fits). CAVEAT found while doing it: probing Franka's
visual hand mesh under the whole tongue footprint puts the recess floor at |x| 15.26, so Franka's own 5.2 tongue
(tip 15.0) already reaches 0.26 past it and 5.6 reaches 0.66; the earlier "no penetration" came from a 1 mm grid
that stopped 0.4 short of the tip (hand_fit.py now samples 0.1 mm in x near the tip and probes the floor directly).
Either the mesh is off by ~0.3-0.7 mm or the rev-4 tongue already bottoms out and holds the lip off the ring; the
caliper's depth rod on the recess (needs >= 3.2 from the broad face for 5.6, >= 2.8 for 5.2) settles it before the
reprint. Shoulder camera recalibrated earlier today (board re-taped, --touch, --shoulder-from-board, 0.24 mm).
Teleop episode e95f recorded, replayed (5.1 mm mean) and converted; both pipelines proven on the arm.

### 2026-12-03, morning: rev 5 settled (left eye centred, tilt 35), DROID mount checked

Ende asked whether rev 4 should stay, since the policies use one eye. Checked against DROID itself: 24 wrist frames
sampled across `lerobot/droid_100` (AV1; PyAV installed in .venv312 to decode) put the finger midpoint 3-8 % of the
image width right of centre; rev 4 has 15 %, the pair-centred rev 5 would have had 21 %, the left-eye build 0 %. DROID's
mount STLs (Ende downloaded them from the shopping list's Drive folder, now `droid_mount/`): a tab bolted to the back
of the Robotiq 2F-85 (arc r 34.6 about the gripper axis, holes 30.2 apart at r 40.6), Mini channel 75 mm off the axis
near the flange, broad face tilted 20 deg toward the fingers; the lens position along the finger axis is not
recoverable from the two loose halves. Decision: rev 5 = left eye on the finger plane (`LENS_CENTRE = "left"`), tilt
35 deg (Ende: more of the fingers in the image; fingertips at row 246 of 360 by design, DROID's are about two thirds
down; at 40 the hand body enters the frame), tongue 5.6. STL 69.0 x 128.8 x 63.4, 163 cm3, lowest point 34 mm above
the fingertips. Before printing: caliper the hand's recess depth (>= 3.2 mm from the broad face for the 5.6 tongue).
Also this morning: the Mini came back after its cable was reseated (it had re-enumerated at USB 2 only), and two frames
showed the fingers at the TOP of the image: the camera went into the pocket upside down when Ende re-seated it. (The print
on the hand today is NOT rev 4 but the pair-centred rev 5 of 12-02 17:02, Ende printed it overnight; so the 5.6 tongue is
already on the hand, and today's left-eye offset is 31.5 mm, not 22.75.)
The fingers are rigidly fixed to the camera, so their image position does not depend on the arm pose; fingers at the
top means a flipped camera. Episode stills, the 12-01 GR00T trial frames and the DROID frames are under
`data/episodes/ep_20261202_143539_e95f/stills/`, `data/vla_trials_1201/` and `real2sim/hardware/zedmini_wrist/droid_wrist_frames/`.
Afternoon: the USB-C port is at the LEFT-eye end of the Mini. Ende measured the pod nearest the port with its edge 30 mm
from it (the other end would give 13 mm); Stereolabs' STEP (scratchpad zedmini_dl/zed_mini.step, 125.2 x 30.25 x 26.62,
pods at 38.0 and -25.0 about a body centre at -2.25) is a bare body with no connector, so the design had assumed the
port at the right-eye end. That assumed roll is the upside-down one (the camera did exactly that with the cable through
the notch). bracket.py now has POD_X = (22.75, -40.25) with +X = open end = USB end, so LENS_CENTRE "left" shifts the
body 22.75 toward the CLOSED end: left eye 0, right eye -63, body centre -22.75, casing -85.4 .. +39.9. The file
committed at 11:27/11:39 today had the shift the wrong way (left eye would have landed 45.5 off); do not print those.
Ende's print on the hand now is the pair-centred rev 5 of 12-02 17:02 (identical bytes), left eye 31.5 off.
Tilt: Ende asked for 45 deg after seeing the sim sheet (`wrist_view_sim_30_45.png`): fingertips at the image centre,
the hand housing a strip across the bottom (acceptable to Ende), a cube 15 cm ahead at the top edge on approach. At 45
the lower lens pod clipped Franka's block by 1 mm at cam-x -62, so the camera sits at cam-x -65 (2.0 mm clear). Final
rev-5 file: left eye on the finger plane, tilt 45, cam-x -65, tongue 5.6, closed end wall; 71.7 x 128.8 x 64.7 mm,
160 cm3, lowest point 35 mm above the fingertips. `scripts/cam_stream.py --no-wrist --zed-serial 15750990` streams the
Mini's left eye | depth to a browser (new --zed-serial flag) so Ende can judge the live view before printing.
Decision (Ende, 2026-12-03 afternoon): keep the pair-centred rev-5 print on the hand (tilt 30, left eye 31.5 off; the
grasp point sits in the bottom third, 17 % right of centre) because the shallower tilt shows more ahead on approach.
The left-eye/45-deg build stays in the repo as the candidate. USB: the Mini's own cable is the fault (five USB-2-only
enumerations in two sockets; on the 2i's cable it came up at 5 Gb/s at once). Needs a USB 3 USB-C cable, 1.5-2 m; until
then the 2i's cable is on the Mini and the shoulder camera is offline. Sanity frame on the borrowed cable: upright, both
open fingers in the bottom corners, scene sharp beyond ~15 cm (`stills/zedmini_sanity_pair.jpg`).

2026-12-03, afternoon: first recordings on the ZED Mini wrist camera. Loop shakedown with Ende at the station:
- Attempt 1 raised `communication_constraints_violation` (control packet success 66 %, 17 lost in a row) one second after
  `r`. Checked and ruled out: the recorder's start (git subprocess 1 ms, MJPG writer open 15 ms, 1.5 ms/frame), CPU 8
  (both the ZED USB controller's and eno1's interrupts land there; 18 % busy with both ZEDs streaming). The station
  desktop had 83 HTTPS connections to the robot (Desk in Firefox); Franka's docs name Desk open in a browser as a cause
  of this fault. Attempt 2 with Desk closed ran clean (3178 servo ticks, no errors). Not proven, but Desk stays closed
  during FCI from now on.
- The headset sits 45 deg to the workspace: attempt 1's alignment check came out 35-48 deg rotated and only just passed
  on retries. `--headset-yaw -45` fixed it (all three moves passed first time).
- Two successful episodes, ep_20261203_135552_e0d8 (34 s, reset) and ep_20261203_135639_e54a (26 s, continued: the arm
  was not homed between them): 30 Hz, p99 step 34 ms, 98 % fresh frames on both cameras, frame age 10-35 ms, gripper
  34 mm on the cube, wrist stream upright with the cube and both fingertips in view from the first frame. Contact
  sheets in the episode folders. Ende: the current (pair-centred, tilt 30) mount view is what they want at the grasp.
- The hand drooped: EE tilt 0 -> 12 deg over episode 1 and to 20 deg by the end of episode 2. Cause: in 4-DoF mode the
  latch re-took the orientation at every grip press, so the 1-2 deg sag under the impedance spring accumulated. Fixed
  (default, no flag, Ende's call): the orientation reference is taken once at the session's first latch (home with
  --home-first) and later latches re-take only the position; 6-DoF unchanged. tests/test_teleop_dof.py covers it.
- Procedure for the 10-episode set: new cube position each episode, `r` ... `d`, then trigger-home (marks the next
  episode "reset"), `f` for a bad demonstration. Then rent the A100 once: zero-shot baselines on this mount, the
  fine-tunes, and the evaluation in one session.

### 2026-12-03, evening: calibration for the ZED Mini wrist camera

`real2sim/calibrate.py --wrist` only knew the RealSense (opened by serial through pyrealsense2) and planned its poses
for a camera looking straight down the gripper axis. The ZED Mini sits 62 mm outboard of the hand with its optical
axis tilted 30 deg toward the fingers, so the same EE poses would have put the board at the edge of or outside the
Mini's view. Added `--wrist-camera {d405,zedmini}`: the Mini opens through the ZED SDK (serial 15750990, rectified
left image, like the shoulder camera), the scripted frames are treated as CAMERA poses and the EE poses are derived
through the bracket's nominal camera pose (`ZEDMINI_T_EE_CAM_NOMINAL`: left eye at (-62, +31.5, 45.5 - 103.4) mm in
the EE frame, optical axis (sin 30, 0, cos 30)); the solution itself does not depend on the nominal. Consequence:
the EE leans up to ~55 deg from vertical at the most tilted poses (30 deg bracket + 25 deg scripted) and comes down
to ~16 cm above the board; the joint planner drops anything unreachable. Result stored under `15750990_left`; the
`sim` block now records which wrist serial it was built from and the camera's vertical FOV from its intrinsics
(the sim still uses the fixed 58 deg; the Mini is ~60). Fake rig has the Mini variant (nominal + 5 mm / 2.5 deg
offset, 1920x1080, 90 deg HFOV): the calibration recovers it to 0.4 mm / 0.03 deg (test).

Station, same evening: `--touch` redone by Ende (edges 199.6 / 149.7 mm, far-x corner 5 mm higher than the other
two = 1.4 deg apparent board tilt, possibly a shallow touch); caliper on the printed ruler: 99.5 mm, consistent with
the short edges. Shoulder refresh: `--shoulder-from-board --robot-run --ruler-mm 99.5`. Wrist:
`--wrist --wrist-camera zedmini --robot-run --ruler-mm 99.5` (20 poses, 20-30 min, E-stop in hand, Desk closed).
Not needed for the pi05 / GR00T fine-tunes (those learn from images); needed for the LLM/scripted track and the sim.

Evening: training prep (Ende: "we will use LoRA"; rent the A100 only when everything is ready). 13 successes converted
to `data/lerobot/cube_v1` (openpi layout) and `cube_v1_gr00t` (GR00T-DROID 17-D layout with eef_9d in NVIDIA's DROID
frame; new `--layout gr00t-droid` in the converter), 4550 frames each, validated here (schema, NaNs, video frame
counts). `training/`: openpi TrainConfigs `pi05_franka_cube_lora` / `_full` + installer, GR00T fine-tune script
(Isaac-GR00T has no LoRA; its default trains the projector + diffusion head only), Lambda setup, upload (rsync to the
filesystem or HF with a token), dataset validator, and the session runbook (`training/README.md`): baselines on the
new mount, pi05 LoRA ~1 h, GR00T ~1 h, evaluation; 4-5 h on an A100 40 GB in us-east-1. Full pytest: the sim-scene
tests (test_agent_loop, test_cube_on_target, test_calibrate*) fail at HEAD and also at the 12-01 commit, unrelated to
today's teleop change; to be looked at separately.

### 2026-12-03, afternoon/evening: 11 more episodes, two LeRobot datasets, the fine-tune package

Second recording session 14:13-14:20 with the orientation hold and trigger-home between episodes: 11 episodes in
7 minutes, all success, 10 tagged reset. With the 13:55 pair: 13 usable episodes (the 13:46 no-motion shakedown
excluded), 30 Hz, p99 step 34 ms, >= 96 % fresh frames, gripper 33 mm on the cube, no robot errors, cube at ONE
position (grasp (48, -8) cm, place (43, 21) cm), two episodes with a retry inside. Converted with
`scripts/episodes_to_lerobot.py --fps 15 --trim-idle --only-success` into `data/lerobot/cube_v1` (openpi layout:
state 8 / DROID joint-velocity action 8) and, with the new `--layout gr00t-droid`, `data/lerobot/cube_v1_gr00t`
(state/action 17 = eef_9d + gripper + joints, NVIDIA's DROID eef_9d derivation; the eef action is the NEXT frame's
measured flange pose, not the teleop command, after finding the command leads the arm by 15-20 mm in tracking and by
100-190 mm for the first frames after a latch). 4550 frames, 62 MB each.

`training/`: `openpi_franka_cube_config.py` + `install_openpi_config.py` (TrainConfig `pi05_droid_franka_cube_lora`:
pi05_droid weights and norm stats, gemma LoRA variants, freeze filter, no EMA, 3000 steps at the schedule of Ende's
earlier pi05_libero_lora_moka; installer verified on upstream main and on endeshen99/openpi main), `finetune_pi05.sh`,
`finetune_gr00t.sh` (N1.7 has no LoRA: projector + diffusion head, backbone frozen, batch 16 x 2 for a 40 GB card),
`transcode_h264.py` (nt-box writes mp4v; GR00T's torchcodec wants H.264), `validate_lerobot_dataset.py`,
`upload_dataset.sh`, `README.md` runbook. Decisions: LoRA for pi05 (Ende); the A100 is rented only when the data is
up and the scripts are ready (now); 80 GB preferred for GR00T's headroom. Ende's forks: openpi (LIBERO entropy/value
work, the LoRA config pattern reused here) and RLinf (LIBERO-Safety pi0.5 SFT / GRPO; not used for this SFT pass,
relevant if we move to RL fine-tuning later).

Wrist calibration run (Ende, 14:48, `--wrist --wrist-camera zedmini --robot-run --ruler-mm 99.5 --apply-to-sim`):
20/20 poses planned, 15 used (5 rejects with 2-3 corners in view at the sweep's edge), reprojection 0.20 px,
consistency 1.34 mm / 0.42 deg (max 2.5 mm / 0.67 deg), solver agreement 2.1 mm / 0.12 deg. T_ee_cam t =
(-53.2, 16.6, -43.0) mm, optical axis 30.6 deg toward the fingers (nominal (-62, 31.5, -57.9) mm / 30 deg).
Written as `15750990_left`, sim scene + sim block updated. Shoulder refresh earlier: 1.08 mm / 0.08 deg.

Training package consolidated (two sessions had built one each in `training/`): kept `openpi/franka_cube_configs.py`
(own `FrankaCubeDataConfig`, configs `pi05_franka_cube_lora` with the moka schedule and `pi05_franka_cube_full`),
`openpi/install_config.py`, `openpi/serve_finetuned.sh`, `gr00t/prepare_dataset.py` (stats + loader smoke test),
and the orchestration scripts `finetune_pi05.sh` / `finetune_gr00t.sh` (source the filesystem's env.sh, venvs under
~/venvs, token file in HF_HOME). Lambda A100 40 GB rented 2026-12-03 ~23:00 UTC (150.136.45.125): both venvs built,
datasets rsynced and transcoded to H.264, openpi config installed, one sample through repack + DroidInputs OK
(state 8, actions 15x8, prompt), GR00T stats generated and the N1.7 loader opens the 13 episodes. The pinned lerobot
raises if the deprecated LEROBOT_HOME is set (only HF_LEROBOT_HOME).

### 2026-12-04 — pi05 LoRA run 1 (cube_v1, 13 episodes) and the first robot trial
- `pi05_franka_cube_lora/cube_v1_lora` on the Lambda A100 40 GB: 3000 steps, 3.1 s/step, loss 1.55 → 0.0036. Stopped at
  522 to serve checkpoint 500; resumed (`RESUME=1`) to the end. Final checkpoint is `2999` (openpi names the last step so).
- Trial 1 with step 500 (bench, replan 8): the first two seconds matched the demonstrations, then the arm drifted up and
  away (j2 peaked at +7° vs +26° in the demos, j6 at 132° vs 154°). Decoding checked and correct: gripper 1-g both ways,
  velocity ×0.2 integrated from the measured joints, cameras and sizes match training, start pose = teleop home.
- The training loss says nothing about the fit: `training/openpi/eval_offline.py` samples chunks on recorded frames and
  compares with the recorded actions (18 frames of eps 0/6/12, 8-step displacement, degrees):

  | step | displacement err | worst joint | direction cos | gripper err |
  |---|---|---|---|---|
  | 500 | 1.94 | 4.9 | 0.47 | 0.08 |
  | 1000 | 1.68 | 4.3 | 0.57 | 0.07 |
  | 1500 | 1.27 | 3.1 | 0.77 | 0.05 |
  | 2000 | 1.17 | 2.9 | 0.69 | 0.04 |
  | 2500 | 1.19 | 3.1 | 0.70 | 0.03 |
  | 2999 | 1.03 | 2.5 | 0.73 | 0.02 |

  Predicting no motion scores 1.25. So the fit is still weak at 3000 steps on this data; the 15-step/15 Hz chunks are
  mostly near-zero motion. Next: trial with 2999 and `-P replan_interval=4`; a 5 Hz variant of the dataset; correction
  data (takeover mode) with varied cube positions and off-nominal starts.

### 2026-12-04 — takeover mode (correction data) built
- Overnight on the A100 (queue `training/overnight_queue.sh` + `queue_e.sh` + `queue_f.sh`): no recipe variant beat the
  baseline's replay error (2999 steps 1.03°; at 2000 steps baseline 1.17°, D img-frozen/expert-full 1.40°, B 5 Hz 1.42°,
  C absolute 1.32°, E 5 Hz+abs 1.75°; F = baseline at 2× learning rate pending). GR00T A1 (projector + head, backbone
  frozen) MAE 0.0078 → 0.0018 over 500 → 2000 steps; A2 (5 Hz) 0.0155; A3 (tune LLM) OOMs on 40 GB. Zero-shot
  pi05-DROID replays at 17.97°. Conclusion: data-limited; the next data is corrections.
- Takeover mode (`scripts/robot_server.py --takeover quest`, README "Takeover"): the Quest grip hands the arm from the
  policy to the human and back inside the server (teleop.Teleop with release_mode free, gripper gated by the clutch, no
  trigger-home; its servo takes the server's lock); client ops answer `{"takeover": true}` meanwhile; the recorder stamps
  `control` (1 policy / 2 human) per step and `interventions` in meta; the bench drops the policy's stale chunk after a
  hand-back (targets > 0.1 rad from the arm) and ends a trial on the joystick click (`operator_stop`);
  `episodes_to_lerobot.py --frames human` cuts the human segments out as dataset episodes. Design after RaC (Quest clutch
  as the gate, recover-then-correct, train on the human segments), Sirius (per-frame control label) and LeRobot's
  HIL-SERL (teleop action recorded on intervention frames). Tested on FakeRobot end to end (`tests/test_takeover.py`); not
  yet run on the arm.
- F (baseline recipe at peak lr 2.5e-5, `pi05_franka_cube_lr2x/flr2x`): loss 0.0032 at 2000; replay 1000 → 1.30° (cos 0.59),
  1999 → **0.94° (cos 0.73, gripper 0.019)**, the first variant under the 3000-step baseline's 1.03° and with 1000 fewer
  steps. Served on :8000 by the queue (`serve` tmux) in place of the baseline; this is the checkpoint for today's trials.
  The complete 2000-step comparison, replay error at the final checkpoint: F 0.94 < baseline-at-2000 1.17 < C 1.32 <
  D 1.40 < B 1.42 < E 1.75 (zero-shot 17.97).
- First takeover trial on the arm (ep_20261204_100511_0cd5, F 1999, replan 4, headset yaw -43): seven takeovers, 630 human
  steps of 5433. Policy reached above the cube by 26 s but 25 cm high (as in the plain trial, ep_..._094912: hovered at
  z 0.25-0.28 and crept forward past x 0.53, never descended, gripper never closed); human brought it down; policy
  lingered at grasp height for 20 s without closing; human grasped (73 s); policy carried the cube to the tape by itself
  (76-145 s, y -0.03 -> +0.24); human lowered and released (150 s); policy lifted away toward home. Policy drift mode:
  wrist tilt grows 5 -> 33 deg and j6 goes to 202 deg (demos: tilt <= 5 deg, j6 <= 167): past the j6 = 180 singularity.
  Two fixes: 4-DOF takeover now holds the arm's orientation at each grip instead of the session's first (the snap back
  to vertical was felt as uncommanded motion; 6-DOF takeover is the way to untwist), and the alignment check corrects a
  yaw >= 25 deg even when the moves pass (43 deg had passed; the arm moved diagonally under the hand).
- Sim as a proxy (2026-12-04 afternoon): the server's bench scene had the pre-calibration shoulder camera and the D405
  wrist FOV (fixed: calibrated pose in both scenes, ZED Mini 45.5 deg read from calibration.json). On the old cameras
  F and the zero-shot base both hover over the cube in sim exactly as on the arm (6 trials, 0 placed; F descended and
  closed on the cube once). Fidelity: kinematics, table plane and layout match to the mm; appearance does not (wavy
  texture, checker floor, red cube). Two sim-server failures (a NaN reset at start-up, a segfault) coincided with
  offline EGL renders running on the same GPU; do not render while a sim comparison runs.
- Scripted expert for sim corrections built (scripts/sim_expert.py, `--takeover script`): the Quest takeover with a
  script, shaped on the 13 demos (approach at home height, descent from 4-8 cm out at 0.06-0.11 m/s with a creep,
  grasp table+0.021, lift 6-9 cm, carry arc peaking 0.11-0.20 m, place table+0.028, retreat 9 cm), triggers hover /
  hover_mark / stall / tilt / out_of_box / finish, privileged verification, failed segments dropped by the converter.
  Plan: real round first (sure thing), then the three-way warm-start experiment (real / sim / both) to see whether
  sim corrections transfer.
- Sim look pass (2026-12-04 evening): bench scene restyled (real table texture from a wrist frame, dark floor and
  background, orange cube, softer lights). F alone on it, 3 trials: same wander as before (hand at or above home
  height, up to 0.85 m, within 10 cm of the cube 5-11 % of the time, never a grasp). Appearance alone is not the gap;
  the sim stays a data source, not an evaluation. Sim generation started anyway (`scripts/sim_corrections.sh 100
  data/sim_corr_r1 8000`, software rendering ~100 ms/frame since Mesa has no NVIDIA path here and the proprietary EGL
  fails on this box): the corrections there are full expert sequences from F's wander, not repairs of the hover.
- Why F hovers (from the two arm trials): while the policy drove, the hand moved at a median 0.005 m/s (demos 0.14-0.18
  cruise, 0.06-0.11 descent) and the arm achieved about half of each second's commanded joint motion (tracker lag ~1
  deg). A hedged, phase-averaged regression from 13 demos, made worse by the policy replanning from states the demos
  never contain. DROID (2024) notes: 50-150 in-domain demos per task, 50/50 co-training with DROID made policies
  "smoother and more precise"; a 50 % DROID mix is a cheap experiment for tonight.
- G (`pi05_franka_cube_g`: F with the action expert trained in full) trains at batch 16 beside the served F (batch 32
  OOMed next to the 11 GB server); batch-32 rerun owed tonight for the clean ablation.
- H (phase windows, `scripts/segment_phases.py` + converter `--windows`): the 13 demos cut into reach / grasp / carry
  / place / retreat by gripper and hand position, goal-phrased prompts, windows ending at each goal event and starting
  up to 2 s earlier in 0.5 s steps. Queued after G (`~/queue_h.sh`). Decision metric: replay on the shared frames
  (episodes 0, 6, 12) against F's 0.94 deg, plus the phase-prompt replay and the new predicted/recorded magnitude line
  (is the descent more decisive?). Inference sequencing deferred until the fit says yes.
- G result (2026-12-04, 20:40 UTC): replay 0.94 deg / cos 0.65 / magnitude 1.71 at step 1999 (1.49 deg at 1000). F
  stays the best checkpoint (0.93 deg / cos 0.74 / magnitude 1.91). Unfreezing the image encoder and action expert
  did not help at this data size; the batch-32 rerun is still owed for a clean ablation.
- F is not timid: its predicted 8-step displacement is 1.9x the demo's (per-episode 1.7-3.8). The arm looks slow for
  a different reason, measured on today's episodes: the bench executes 4 steps at 15 Hz (0.27 s) and then waits 0.7-1.0
  s for the next chunk, 4.7 commands per second overall, so the arm moves about a quarter of the time. Round trip from
  the station: 1.25 s at 640x360, 0.6 s at 224 px; 235 ms on the GPU box itself (shared with training); ping 105 ms.
  Fix is on the deployment side (execute 8 per chunk, or request the next chunk while the current one plays, and
  send smaller images), not in the data. The earlier "hedged regression" diagnosis was wrong on the cause.
- Correction round 1 (2026-12-04, 12:48-13:16 local): two check rounds found and fixed a teleop gripper-state desync
  (A/B presses ignored until `_latch` re-read the width) and policy opens mid-carry about 8 s after hand-back (hold
  guard: a client open is refused while the fingers hold something above table + 5 cm; fired twice in 13 trials).
  The ZED 2i vanished from the SDK list once and the server silently took the Mini as the shoulder camera; replugging
  fixed the camera, the code now refuses the Mini as exterior and exits on a missing camera. 13 episodes, 30 Hz, 97-99 %
  fresh frames, 37 human segments, 205 s of human control, 11 of 13 placed with help. Pattern in every episode: the
  policy does the coarse reach and the carry; the human does the close approach + grasp (first segment, 5-11 s, ends
  with the close) and the descent + release (last segments, 2-7 s). Merged set `cube_v2` = 13 demos (4550 frames) +
  37 segments (3072 frames), human frames only; warm start from F queued as `~/queue_w.sh` (W) after H, with F scored
  on four correction segments first as the baseline.
- H result (2026-12-04, 22:13-22:51 UTC): on the true shared demos (phase-set indices 0,131,257; the set interleaves
  each demo with its windows, so the queued "0,6,12" eval had scored demo 0 + two of its windows) H replays at 1.26
  deg / cos 0.63 / mag 2.03 with the task prompt, the zero-motion level (1.25), against F's 0.93 / 0.74. On the 15
  offset-0 phase windows with the phase prompts H gets 1.70 deg / cos 0.64 / mag 0.89 (zero motion 2.45); F, which
  never saw a phase prompt, gets 1.27 / cos 0.69 / mag 0.93 on the same windows. Closed: the subtask conditioning
  gave H nothing F did not already have, and the window stop-targets cost it the whole-task fit. Side finding: the
  window approach only differs from whole-episode training through the prompt; same-prompt windows would be a
  reweighting plus conflicting stop targets at the window ends.
- W result (warm start from F on cube_v2, batch 16, 1000 steps): demo frames 0.96 deg / cos 0.74 (F 0.93 / 0.74), so
  no forgetting; real correction segments (episodes 13,20,30,40 = human frames) 0.54 deg / cos 0.19 / mag 1.49
  against F's 0.88 / 0.25 / 2.16 there (zero motion 0.46). The corrections cut the error on the corrected states by
  40 % at no cost on the demos; direction agreement on those slow human frames is noisy for both. W is the serve
  candidate for the next arm round; the batch-32 three-way (real / sim / both, `~/queue_night.sh`) runs after G32.
- Deployment follow-up still owed: execute 8 steps per chunk (or prefetch the next chunk) and send 224 px images,
  since the arm moves only ~27 % of the time at 4 steps per 0.6-1.2 s round trip.
- Normalisation finding (2026-12-04 evening): every fine-tune so far (D, F, G, H, W) normalised actions with DROID's
  stats. DROID's action q99 per joint is 0.45-0.80 (its joint velocities are rad/s, commanded, about 4.3x our
  (q[t+1]-q[t])/0.2 units); cube_v1 actions have q99 0.07-0.14 and the correction frames 0.01-0.07. Our targets sat in
  the inner tenth of the normalised range, the corrections in the inner few percent, so the loss barely weighted the
  fine motions; W learned magnitude but not direction. Fix: `own_stats=True` (AssetsConfig(), NORM_STATS=1 computes
  them from the dataset; q99 0.07-0.14 per joint). Inference un-normalises with the checkpoint's stats, so adapter
  units are unchanged. Four reruns queued the same night (`~/queue_own.sh`, batch 32, 2000 steps, server down).
- W arm trials (2026-12-04 15:09 local, replan_interval 15, 3 unassisted): 0/3 placed, arm moving 11-20 % of the time,
  18 gripper closes in a trial; hesitation, not only the chunk gap. The bench executes 8 of 15 steps by default (not 4
  as written above), bursts of 8 over 0.53 s then a 1.1 s pause; images 224 px. Pipelined action manager still owed.
- Own-stats results (2026-12-05, Lambda box, replay through the own_v2 config; demo frames = cube_v2 episodes 0,6,12,
  correction segments = 13,20,30,40; error deg / cosine / magnitude):

  | run | recipe | data | demo frames | correction segments |
  |---|---|---|---|---|
  | F | LoRA head, lr 2.5e-5, DROID stats | cube_v1 | 0.93 / 0.74 / 1.91 | 0.88 / 0.25 / 2.16 |
  | W | F warm-started, DROID stats | cube_v2 | 0.96 / 0.74 / 1.89 | 0.54 / 0.19 / 1.49 |
  | 1 `own` | F recipe, own stats | cube_v1 | **0.56 / 0.78** / 1.3-2.0 | 0.98 / 0.25 / 4.98 (slow frames) |
  | 2 `own_v2` | + corrections | cube_v2 | 0.81 / 0.72 / 1.09 | 0.31 / 0.46 / 1.00 |
  | 3 `own_g` | + corrections, action head fully trained | cube_v2 | 0.70 / 0.76 / 1.5 | **0.25 / 0.56** / 1.4 |
  | 4 `own_lr1` | + corrections, lr 1.25e-5 | cube_v2 | 0.94 / 0.68 / 1.4 | 0.40 / 0.38 / 1.9 |

  Zero motion: 1.25 (demos), 0.46 (corrections). Own stats alone cut the demo-frame error 40 % (run 1 vs F). The
  corrections only register under own stats (run 2 vs W, same data); they cost demo fit with the LoRA head, and the
  fully trained head recovers most of it (run 3 beats run 2 on both sets). Run 3's checkpoint loads only through its own
  config `pi05_franka_cube_own_g` (the shared LoRA eval config fails with a PyTree mismatch). Next arm round: run 1 and
  run 3, three unassisted trials each, then correction round 2 collected on whichever wins. Run 4 (finished 2026-12-06 on a new instance, 129.213.27.213, resumed from step 1000) is the
  weakest of the four: the halved learning rate under-fits at 2000 steps, so lr 2.5e-5 stays. The instance was shut down
  2026-12-05 06:10 UTC with run 4 at step 1020; `$FS/RESUME.md` and `$FS/resume_own_lr1.sh` on the Lambda filesystem
  hold the bring-up and resume steps; logs are in `$FS/queue_logs/`.
- Side notes: sim correction generation r2 died because the episode wall clock ended during an expert takeover and
  `home` refused ("takeover active"); fix before the next sim run. nt-box's RTX 5060 is unusable until the NVIDIA module
  is built for the realtime kernel (dkms install for 7.0.0-43-realtime + reboot; admin task).

### 2026-12-06 — run 3 on the arm, camera re-seat tool, sim three-way on the Lambda box, checkpoint prune

- New Lambda instance `ubuntu@129.213.27.213` (same persistent filesystem); run 4 finished and replayed there (row above).
  Served run 3 from tmux `serve` (`serve_finetuned.sh pi05_franka_cube_own_g own_g 1999`, 11.8 GB); tunnel from nt-box
  `ssh -f -N -L 8000:127.0.0.1:8000 ubuntu@129.213.27.213`.
- Shoulder camera re-seat: the camera had been moved since the demos. `scripts/cam_stream.py --overlay <episode dir>`
  serves `/align` (reference frame 0 of the episode under the live image: green/magenta edges, anaglyph, abs-diff, and a
  phase-correlation shift in px with the turn direction written on the image). Reference = arm at HOME_Q, cube on the
  demo spot. Final residual x -0.1 / y -1.2 px. Lessons: the scene moves opposite to the camera (picture right -> turn the
  camera right); keep depth off and 640x360 views, nt-box's Wi-Fi uplink (power save, -78 dBm) plus admin's rsync
  transfers made the stream lag until the server was given a 32 kB send buffer per client. Tests in
  `tests/test_cam_stream_overlay.py`.
- `scripts/goto_mark.py [place|grasp]` streams the arm over the demos' release point (black tape) or grasp point (white
  marker, cube start) through the server at 4 cm/s so the marks can be put back after the table is cleared.
- Run 3 on the arm, three unassisted trials before the re-seat (`cube-pick_8fafc953.json`): 0/3; it descended to
  z 0.055-0.062 over the cube in two trials (2.3-3 cm above grasp height), never closed the gripper, with a consistent
  offset dx -0.018 / dy -0.051..-0.056 m (robot's right). The cube was confirmed on the demo spot from the wrist camera,
  so the miss is the policy's, with the camera shift as a plausible part. After the re-seat (`cube-pick_dda19aca.json`,
  `cube-pick_cbc8999f.json`, tag own_g_r2): both n; the first descended to z 0.055 with dy -0.031 and closed the gripper
  on air, then open/close chatter at z 0.07. Reading: run 3 tracks the cube visually, keeps a 3 cm lateral bias and
  stalls in the last 3 cm. Thirteen demos from one cube position is brittle; the next data round is ~40 more teleop
  demos with the cube spread over ~10 cm around the marker (50-demo convention), then a run-3-driven correction round.
- Sim three-way (2026-12-07 02:00-03:28 UTC, sim robot server and bench moved to the Lambda box: `~/franka-stack` copy,
  venv `~/venvs/sim` with mujoco 3.17 + inspect-robots + the bench plugin, software EGL at 18 ms/frame, policy round
  trip 0.1 s; over nt-box's Wi-Fi the same run timed out at 3 s per round trip). 10 trials each, auto scorer, cube
  jitter 2 cm, 130 s cap, 8 of 15 steps executed. Placed: run 3 0/10, F 0/10, zero-shot pi05-DROID 0/10. Stage
  breakdown by replaying the commanded joints through the sim kinematics (`~/sim_stage.py` on the box; nominal cube
  (0.472, -0.084)):

  | sim | run 3 `own_g` | F | pi05-DROID zero-shot |
  |---|---|---|---|
  | trials staying within 17 cm of the cube column | 9 | 0 | 0 (all 19-35 cm off) |
  | descents below 10 cm | 1 (z 0.07, 1 cm off, no close) | 1 (z -0.03, 17 cm off: into the table) | 3 (z 0.01-0.10; closed within 1.7 and 2.9 cm twice) |
  | gripper | open throughout | chatter, half-closed | closed on 3 descents |

  Reading: none of the three finishes the sim task (the fine-tunes never saw a rendered image), so the sim cannot score
  them; as a ranking it says run 3 hovers over the right spot but rarely commits, F wanders off, and DROID zero-shot
  descends and closes more readily but in the wrong place. Use sim only as a regression check until the rendered scene
  matches the real one.
- Sim server race fixed (f82d509): the fixed-body branch of `place` (the tape marker) wrote `model.body_pos` and ran
  `mj_forward` from the request thread while the physics thread was in `mj_step`; segfault inside libmujoco three
  times on the fast box (never seen on nt-box). Now goes through `SimRobot.place_fixed_body` under the physics lock.
  `tests/test_robot_server.py::test_locate_in_sim_hits_the_cube_top_from_both_cameras` fails before and after (bare-table
  locate returns -0.785 m; pre-existing, open).
- Lambda filesystem pruned from 796 GB to 187 GB: every openpi run keeps only its final step (1999 / 2999 / w 999),
  the two GR00T runs keep only the merged root model (trainer-state `checkpoint-*` dirs deleted). F and DROID servers
  stopped after the sim run; run 3 keeps serving (11.8 GB), so a batch-16 training run fits beside it, batch 32 does not.

### 2026-12-08/09 — 16 varied demos, clutch + still trims, video glitch repair, cube_v3 overnight, pipelined client

- Collection (2026-12-08 afternoon): 16 more teleop demos with the cube 5-10 cm off the marker (right 4, back 3,
  left 4, forward 5). Three (20a3, 1c3d, 0222) excluded: the wrist ZED Mini's USB link delivered row-streaked
  frames from the carry on (the same failing link as the earlier drops; the frames arrived on time, so CAMERA STALE
  did not fire). Also excluded e95f (Dec 2 pipeline proof: D405 wrist at 640x480; every later demo is the ZED Mini
  at 640x360). Usable: 66 = 50 marker + 16 varied; 4 more varied wanted (1 right, 2 back, 1 left). Re-seat / swap
  the ZED Mini USB-C cable before the next session.
- Trims (converter `--trim-clutch --trim-still`, `7afbd95`, `3399bb1`): the recorded clutch state (new steps.npz
  column; teleop CSV logs for the older episodes) cuts the grip-release pauses, keeping the arm's settling toward
  the frozen target so the cut leaves no speed spike; `--trim-still` cuts clutched standstills >= 0.33 s under
  10 mm/s except within 0.5 s of a gripper command. 70 demos: 383 release pauses (13 % of active frames) + 152
  hovers -> ~2 gripper dwells per demo; e.g. 3099: 411 -> 329 -> 300 frames, acd9: 336 -> 297 -> 265. What is left
  moves at ~70 mm/s mean; the 18 % still frames are 70 % gripper dwell. Decision: train on clutch + still trimmed
  data only (no ablation), judge on the arm; time-warp augmentation rejected (speeds the arm never produced).
- Video glitches (`3399bb1`): both ZEDs deliver one shifted/streaked frame about once in a thousand; the converter
  replaces one- or two-frame glitches (jump on both sides; neighbours agree or the stream settles right after) by
  the nearest good frame and skips episodes with a garbled stream (>= 12 abrupt frames and > 2 %); recorder counts
  abrupt frames (meta `abrupt_frames`), teleop prints CAMERA GARBLED. Converter also refuses mixed camera sizes.
- Datasets (`8dbaf0c`, `dc751dd`): cube_v3 = 62 demos (48 marker + 14 varied) + the 13 cube_v2 correction
  episodes (31 human segments), 93 episodes / 20421 frames; cube_v3_marker = 48 marker demos + corrections,
  79 / 16920; cube_v3_eval = 4 held-out demos (2 marker: 8a4a, 1317; 2 varied: ea19, ce35), 1081 frames.
  `eval_offline.py --dataset cube_v3_eval` replays any checkpoint on the held-out demos with its own norm stats.
- Overnight queue (`training/queue_v3.sh`, A100 40 GB 150.136.146.217, started 05:18 UTC; first attempt died in
  compute_norm_stats on the mixed wrist size, hence the e95f exclusion): run 3 own_g/1999 on cube_v3_eval
  = 1.22 deg / cos +0.81 / magnitude 0.93 (marker demos 0.69 and 1.89, varied 1.13 and 1.17: the varied spots are
  not out of distribution for it). Then pi05_franka_cube_v3 (run 3 recipe, 4000 steps, replay at every 1000) and
  pi05_franka_cube_v3_marker (3000 steps). Results table below when done; the box is terminated by the 20-min
  check from nt-box when all replays are in (kill switch `$FS/terminate.sh`, tested).
- Why run 3 stopped and went on the arm, measured: mean inference latency 2.7 s per chunk with 8 of 15 steps
  played; nt-box's Wi-Fi uplink is ~2 Mbit/s (2 MB in 7.7 s, RTT 137 ms, power save on, -72 dBm) and each
  request carried two raw 224x224 images (300 kB). Fix (`6ae0e10`, bench): `-p pipelined -P inner=openpi_jpeg`:
  images as JPEG (~20 kB each) to `serve_jpeg.py` (serve_finetuned.sh default), and a wrapper that keeps one
  inference in flight and serves the newest chunk from the wall-clock row (replan every 2 steps; starvation held
  and counted). Tested end to end on the fake arm with the mock server in JPEG mode. nt-box's RTX 5060 (8 GB)
  cannot serve pi05 locally; a wired uplink would still help.

### 2026-12-09 — cube_v3 overnight (A100, queue_v3.sh, 05:18-12:09 UTC)

Held-out replay on cube_v3_eval (4 unseen demos: ep 0-1 marker 8a4a/1317, ep 2-3 varied ea19/ce35; 10 frames each,
8 executed steps; displacement error in deg, direction cosine, predicted/recorded magnitude; zero-motion 2.00 deg):

| run | config / step | data | disp | cos | mag |
|---|---|---|---|---|---|
| 3 (best so far) | pi05_franka_cube_own_g / 1999 | cube_v2 (13 demos + corr) | 1.22 | +0.81 | 0.93 |
| v3 | pi05_franka_cube_v3 / 1000 | cube_v3 (62 demos + corr, trimmed) | 1.09 | +0.79 | 1.11 |
| v3 | / 2000 | | 0.92 | +0.86 | 1.02 |
| **v3** | **/ 3000** | | **0.86** | **+0.86** | **0.96** |
| v3 | / 3999 | | 0.87 | +0.85 | 1.04 |
| v3m | pi05_franka_cube_v3_marker / 1000 | cube_v3_marker (48 marker demos + corr) | 1.13 | +0.84 | 0.94 |
| v3m | / 2000 | | 0.92 | +0.83 | 0.94 |
| v3m | / 2999 | | 0.92 | +0.83 | 0.97 |

Reading: v3/3000 is the checkpoint to serve (`serve_finetuned.sh pi05_franka_cube_v3 v3 3000`, with the JPEG server and
`-p pipelined -P inner=openpi_jpeg`). It beats run 3 on every held-out demo (per episode 1.08 / 0.88 / 0.72 / 0.77 vs
0.69 / 1.89 / 1.13 / 1.17) and is as decisive as the demos (magnitude 0.96-1.04; run 3 0.93). The curve flattens after
3000 (3999: 0.87), so 4000 steps was enough, not too few. The marker-only run is worse than the full set on the marker
demos themselves (ep 0/1: 1.01 / 1.02 vs 1.08 / 0.88; mean 0.92 vs 0.86): the 14 varied demos help rather than cost
at the marker spot, so the position spread stays in. Losses: v3 1.65 -> 0.015 (step 3550), v3m 1.32 -> 0.017.
Replay is a fit metric: the arm round decides. Logs: `$FS/queue_logs/queue_v3/` (summary.txt, results.tsv, stage and
eval logs). Instance 9e146880 terminated by the kill switch after the copy (about 7.3 h, ~$15).

### 2026-12-09 — v3/3000 on the arm: first success (1/5), gripper plumbing fixed

Served from a Lambda A10 (`serve_finetuned.sh pi05_franka_cube_v3 v3 3000`, JPEG server), tunnel from nt-box,
`-p pipelined -P inner=openpi_jpeg`: round trip 0.36 s warm (0.5 s mean during trials, 2.7 s on Dec 6). Shoulder camera
re-seated against a Dec 8 reference (`cam_stream.py --overlay ep_20261208_145224_1317`): residual x -1.7 / y +0.3 px.
Dec 3 vs Dec 8 frames differ by 2.5 / 4 px and by the table clutter (plank gone, right edge), which matches run 3 doing
best on the Dec 3 held-out demo and worst on the Dec 8 one. Wrist camera must be the ZED Mini (`--wrist-camera zedmini`);
the server's default is the D405, which the policy never saw.

Round 1 (`cube-pick_d7a6daa1.json`, 4 trials, all n): reached and closed on the cube every time (run 3 never closed),
then the gripper command flipped open/close 17-19 times per trial and the cube was dropped. Cause, plumbing, two parts
(`6c964a4`): (1) `FrankaArm` sent every finger command to the Hand at once; the Hand executes them in order and cannot
drop one, so moves piled up and kept playing after the episode; (2) the width cache is refreshed only after a command
completes, and a superseded command never did, so the policy read an open hand (80 mm) for the whole trial while it held
the cube, a state no demo contains. Fix: one command in flight, the newest request waits and is sent after the width is
re-read; the pipelined wrapper snaps the gripper column to open/closed (12 of 474 steps were in-between values, which
would part-open the fingers). Command timeout 2.5 -> 1.0 s (the franky grasp future took 1.2-6.9 s to resolve on the arm).

Round 2 (`cube-pick_e0a2808a.json`, episodes `v3_3000_r2`, 5 trials): **1 success, 1 partial, 3 n = 20 %**.

| trial | first close: height / off the cube mark | held | carried to | release | verdict |
|---|---|---|---|---|---|
| 1 (646b) | 6.6 cm / 3.3 cm (dy +2.9) | never (closed on air 24x) | - | - | n |
| 2 (169d) | 4.4 cm / 2.3 cm | 1.1 s | dropped 26 cm from the target at the start of the lift | 11 cm | n |
| 3 (b35d) | 4.5 cm / 1.2 cm | 7.6 s | 1.3 cm from the target mark | 20 cm up | partial |
| 4 (a00f) | 6.1 cm / 2.6 cm | 19 s | 3.1 cm from the target mark | 7 cm up | **y** |
| 5 (364c) | 4.7 cm / 3.8 cm (dy +2.7) | never (closed on air 13x) | - | - | n |

Reading: the policy knows the task end to end now: it reaches, grasps (3 of 5), carries 27 cm to the right spot (within
1-3 cm, twice) and opens there. Two precision failures remain, both the policy's: (a) the first close lands 1-4 cm off
the cube, biased to the robot's left (dy +2-3 cm) and 1-3 cm too high, so two trials closed on air and chattered; (b) it
opens too high over the target (20 cm, 7 cm) instead of setting the cube down. Still flips open/close while off target
(5-49 per trial). Also seen: the homing move after a trial ended in a reflex twice (velocity/acceleration discontinuity,
recovered): the home motion starts while the last servo target is still being tracked.
Next: a correction round on exactly these two states (hand over the cube, hand over the target) with the Quest, which
the data pipeline already supports (`--takeover quest`, `--frames human`), and more demos; sim eval of v3/3000 below.

Round 3 (`cube-pick_b0b98786.json` + `cube-pick_c95d9f94.json`, episodes `v3_3000_r3`, 7 trials, after the deadline
pacing fix `b92df27`): **1 success, 2 partial, 4 n**. Same two failure modes: the first close lands 1.6-3.5 cm off the
cube (six of seven to the robot's left, dy +0.02..+0.035) and 4-6 cm up, so three trials closed on air and chattered
(29-46 flips); when it holds (4 of 7), it carries to within 2-6 cm of the target and opens at 22-26 cm (twice) or 7 cm
(the success). Day total for v3/3000: 2 successes + 3 partials in 12 trials.

Timing, measured from the 30 Hz recordings (command arrival from `cmd_age_s`):
- Pacing: command interval 67 ms median / 73 p90 (74 / 76 before the fix); peak |acc| p95 33-63 cm/s^2 (63-69 before).
  Delta-limit clamps unchanged, 19-61 per trial: the chunk-switch seams remain (a crossfade would address them).
- Stalls unchanged: 14-29 gaps > 150 ms per trial (mostly 0.15-0.3 s, none > 0.9 s; 4-9 s per trial). Structural:
  latency through the Wi-Fi tunnel is 0.5 s mean (max 1.0-1.2 s every trial) = half the 1 s chunk, so on average the
  next chunk arrives as the current one runs out and any jitter starves the arm. Payload is not it (a real 224 px pair
  is ~21 kB at JPEG 85); of the 0.5 s about 0.18 is GPU (A10), the rest the 137 ms RTT and Wi-Fi jitter. Options in
  order: a USB Ethernet uplink for nt-box (eno1 is the robot network), two staggered inferences in flight, a crossfade
  at chunk switches, a longer action horizon (retrain from the DROID base, 15 rows = 1 s is the model's).
- The server prints "gripper command unfinished after 1 s" on every finger command: the Hand tops out near 65 mm/s,
  so a full 80 mm travel takes ~1.2 s; the timeout is what refreshes the width, behaviour is right, message is noise.
- Homing after a trial ended in a reflex (velocity/acceleration discontinuity) three more times, each recovered with a
  second homing move: the home motion starts while the last servo target is still tracked. To fix in the server.

Sim eval of v3/3000 on the box (`sim_eval_2026-12-09`, 10 trials, 2 cm jitter, auto scorer, 130 s cap, 0.19 s round
trip): 0/10, all at the wall, the delta-limit guard clamping ~95 % of steps. Same as run 3 and zero-shot DROID on Dec 6:
a policy that is clearly better on the real table is invisible in the sim, so the sim is a ceiling, not a ranking,
for real-camera policies (appearance gap). Keep it for data and plumbing; the arm round + held-out replay is the eval.

Decision (evening): leave the client/server timing as is; next is a Quest correction round at the two failing moments
(grasp 2-3 cm left and high, release 7-26 cm up), 15-20 episodes, then retrain; buy a USB Ethernet adapter. Before the
round, check whether the leftward grasp bias tracks the shoulder-camera offset across the three rounds. Instance
704af49e (A10, $1.29/h, ~1.3 h) terminated 15:40 UTC; Lambda logs mirrored to nt-box `logs/lambda/` (git-ignored).
