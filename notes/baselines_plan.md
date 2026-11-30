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
| 1 | `.venv312`, Inspect Robots + agent plugin, doctor passing | 0.5 d | - | - | env |
| 2 | Embodiment plugin (FrankaArm server in the robot venv, plugin as client; joint + EEF modes; guards in `step`; SimRobot backend; conformance tests) | 2-3 d | - | 1 | plugin |
| 3 | Cube task in sim with the Claude agent, bare | 2 d | - | 2 | first sim numbers |
| 4 | Station session one: table measurements (gate item 5), camera placement, hand-eye calibration of ZED + D405 | 0.5 d follow-up | 0.5 d | - | fixes the 25 layout tests too |
| 5 | Claude bare on the cube, 5 trials | 0.5 d | 40 min | 2, 3, measurements | **first real number** |
| 6 | Pointing tool (`contribute_tools`), Claude + pointing on the cube | 2 d | 1 h | 4, 5 | |
| 7 | Astra + Gemini adapters (OpenAI-compatible path), cube bare + pointing | 1 d | 2 h | 6 | |
| 8 | Lambda A100, openpi `pi05_droid` server + tunnel, OpenPI adapter vs our plugin; then GR00T, MolmoAct2 | 2 d | 3 h | 5 | |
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
