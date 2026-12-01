# Handover: simulation / agent / real2sim work, 2026-10-27 to 2026-10-30 (Mac session)

Written for the unified development setup on nt-box. Everything described here is on `origin/main`
(last Mac commit `92c6f07`, then nt-box's teleop/calibration commits on top). `notes/findings.md` has the
dated per-result log with commands and numbers; this file is the narrative, the design decisions and the
open ends. Read `tasks/TASKS.md`, `real2sim/README.md`, `real2sim/NOTES.md` and the README sections for
details that are deliberately not repeated here.

## 1. The bigger picture

Goal: a real-to-sim-to-real loop for a Franka FR3 tabletop manipulation cell, in the style of the RPG
paper (Reconstruct, Practice, Go real):

1. **Reconstruct.** Scan real objects (phone photogrammetry) into simulation-ready MuJoCo assets with
   measured mass and dimensions; place them in a scene whose coordinates agree with the real cell
   (robot base frame = world origin, table top z = 0).
2. **Practice.** An LLM (Claude Sonnet) writes a manipulation *skill* as Python against a small, fixed
   robot API. The skill runs across randomized resets in simulation, is scored by a task predicate, and
   the failures are fed back until it reaches a target success rate.
3. **Go real.** The same skill file runs on the real FR3 through the same API, bound to `FrankaArm`
   instead of the simulator, with typed object poses now and perception later.

The non-negotiable contract is the robot interface in `robot.py`: `FrankaArm` (franky, Linux/NUC only),
`FakeRobot` (software stand-in) and `sim/sim_robot.py:SimRobot` (MuJoCo) expose the same methods and the
same `get_state()` dict. Skills never see any of them directly; they see `agent/skills_api.py`.

Machines (updated 2026-10-30): **nt-box** (Ubuntu 26.04, real-time kernel, RTX 5060, user `ende`) holds
all three roles: it drives the arm (franky, 172.16.0.2 over eno1, `--robot-run` with a person at the E-stop),
has the ZED 2i shoulder camera and the D405 wrist camera, and is the development home where every task stream
is worked on. **Mac** was development until 2026-10-30 (no robot, no franky) and is now a pull-only viewer.
The NUC is no longer part of the setup. Remote access to nt-box comes in over the remote-access network
(`FRANKA_REMOTE_NET`, default 10.168.0.0/16); from such a
session `FrankaArm.connect()` refuses unless `FRANKA_AT_STATION=1` is set by the person at the station
(`robot.check_at_station()`, see the README section "Running on the arm"). The paragraphs below that say
"NUC" describe the situation as it was when they were written.

## 2. What exists, module by module

| Area | Files | One line |
| --- | --- | --- |
| Robot contract | `robot.py` | `FrankaArm`, `FakeRobot`, pose helpers; `ext_force()` added (franky `O_F_ext_hat_K`); nt-box added reflex classification. |
| Simulator | `sim/sim_robot.py`, `sim/scenes/table_cup.xml`, `sim/depth_noise.py` | `SimRobot` with the full interface, cameras, depth noise, camera jitter, asset attachment. |
| Tasks | `tasks/TASKS.md`, `tasks/base.py`, `tasks/cup_on_scale.py` | The spec, the `Task` interface (reset / success / observe / on_release / get_object_pose / scene facts). |
| Skill API + sandbox | `agent/skills_api.py` | The only functions generated code may call; AST + builtins sandbox; honest-grasp mode; implementor mode; safety caps; contact descent. |
| Runner | `agent/runner.py` | Trials, scoring, traces, CLI (`--sim` / `--real`), flags for every mode. |
| Real mode | `agent/real.py` | Typed object poses, prompts, workspace guard, 10 Hz state log, manual scoring, software stop. |
| Practice loop | `agent/loop.py`, `agent/prompts/*.md` | Prompt building (files, not strings), Anthropic/Google SDKs, images in feedback, cost cap, per-iteration artifacts. |
| Audit | `agent/audit.py` | Per-trial JSON traces and `audit.md` (API counts, scene facts shown, fallback check, camera timeline, jitter). |
| Replay | `agent/replay.py` | One trial in the viewer or headless, frames saved, assets placed. |
| Skills | `agent/reference_skill.py`, `agent/reference_skill_stepped.py`, `agent/skills/*.py` | Hand-written reference and the five committed Sonnet skills. |
| Scan pipeline | `real2sim/scan_to_mjcf.py`, `synthetic_scan.py`, `coacd_runner.py`, `README.md`, `NOTES.md`, `measure.md` | Phone scan to MJCF asset with validation. |
| Assets | `sim/assets/synthetic_cup/`, `sim/assets/red_cube/` | Generated, validated, committed. |
| Demo | `examples/sim_demo.py` | Home, above, descend, grasp, lift; `--headless` PNG; `--asset` to grasp a scanned object. |
| Tests | `tests/test_*.py`, `tests/conftest.py` | ~190 tests; rendering modules skip without GL. |

## 3. Milestones in order, with the design decisions and why

### 3.1 Simulation backend (branch `sim-backend`, commits `e377cc1`, `d19c50f`)

- **Model composition.** Menagerie's `franka_fr3` has no gripper, and MuJoCo's `<include>` cannot add a
  child to a body inside the included file, so `build_model()` loads the scene with `MjSpec`, attaches
  `franka_emika_panda/hand.xml` at `attachment_site` (rotated -45 deg like Menagerie's own panda.xml) and
  adds `ee_site` at flange + 0.1034 m. The result reproduces the real `O_T_EE`: at `HOME_Q` the EE lands on
  `HOME_POSE` from robot.py to 0.1 mm. This is what makes sim and real coordinates agree.
- **Single global meshdir.** The scene must override `meshdir` for the robot include; that is why asset
  fragments cannot be `<include>`d from this scene and are attached with `SimRobot(extra_assets=[...])`.
- **Control model.** Position actuators from Menagerie plus gravity/Coriolis compensation on the arm
  (steady-state error otherwise ~0.4 deg). `move_joints` = synchronised trapezoid under FR3 limits x
  (global x per-motion dynamics factor), exactly how `FrankaArm` passes factors to franky. `move_ee` =
  straight Cartesian line tracked by damped-least-squares IK on `mj_jac` at the EE site (matters: a joint
  interpolation would swing the gripper into the cup). Jerk and collision reflexes are not modelled.
- **Time.** `realtime=False` (tests, loop): the sim advances only inside blocking calls, `servo()`,
  future `wait()` and `step()`. `realtime=True` (teleop): a background thread steps at wall-clock pace.
- **Gripper physics.** Menagerie's 100 N/m finger stiffness cannot hold 250 g: raised to 2000 N/m with
  the force limit from `grasp(force)`. The fingertip "nub" boxes dig into curved objects and lock the
  fingers shut with sideways friction: disabled, the flat pad remains. `noslip_iterations=5` removes the
  slow creep of a held object. A grasp keeps the commanded width at the target so the force limit governs.
- **Placeholder cup is 6 cm, not 8 cm** (the brief said 8): the Franka Hand opens to 80 mm.
- **Step callback fires every control tick** (`control_dt` = 1/60) regardless of the step size asked for,
  so observers at 60 Hz never miss a drop during a long `sleep()` or the settle second.

### 3.2 Practice loop (branch `agent-loop`, `668aee1`)

- `tasks/TASKS.md` is the spec and is implemented literally (reset distribution, 60 s cap, failure strings).
- **Skill API** (privileged mode): `get_object_pose`, `get_ee_pose`, `move_ee(pos, quat=None, dyn)`,
  `move_ee_relative`, `grasp() -> bool`, `release`, `home`, `sleep`; entry point is `def run():`. Every
  function is a thin wrapper that also works on `FrankaArm`.
- **Sandbox.** AST walk rejects imports outside math/numpy (cv2 in implementor mode), dunder attributes,
  dangerous builtins; exec in a namespace with only the API names and safe builtins.
- **Same seeds every iteration** so iterations are comparable. The loop connects `SimRobot` with global
  dynamics 1.0, so the API's `dyn` is the full fraction of limits; on the arm the global 0.1 applies on top
  (a sim `dyn=0.2` is 10x slower on the NUC unless `--global-dyn` is raised).
- Result: Sonnet 20/20 at iteration 1 ($0.016). The task was too easy to exercise the feedback path.

### 3.3 Real runner (branch `real-runner`, `98dbf9e`)

- `agent/runner.py --real --robot-run`: the eight API functions bind to `FrankaArm`; `--object-pose NAME x,y,z`
  gives `get_object_pose` a fixed answer (same pose every call, also after a grasp: no in-hand tracking is
  faked); prompts before homing and before each trial; workspace guard (below table, > 0.8 m reach);
  robot errors end the trial; Ctrl-C stops; manual s/f scoring to `results.csv`; 10 Hz EE/gripper CSV.
- **Finding:** the Sonnet v1 skill re-reads the cup pose after lifting to compute the in-hand offset. In
  real mode that offset becomes (0, 0, -0.175) and it releases ~17 cm above the scale. The skill's success
  in sim rested on privileged in-hand tracking.
- `tasks/cup_on_scale.py` imports mujoco lazily so `tasks/` loads on the NUC (no mujoco there).

### 3.4 Honest grasp and gripper feedback (`9399e2e`)

- `--honest-grasp`: between `grasp()` and `release()`, `get_object_pose` returns the poses captured when
  the grasp was commanded (the last thing a camera could see). New API: `get_gripper_width()`, `is_grasped()`.
- **Finding:** v1 still passed 20/20 honestly because a 17 cm straight drop lands upright within the
  end-state tolerances. The predicate was blind to drops.

### 3.5 Trajectory-aware predicate (`ac8dd11`)

- `Task.observe()` runs at 60 Hz via the step callback and after every API call; `on_release()` at the
  release command. Criteria: a free cup faster than 0.3 m/s downward fails `dropped_from_<h>m`; a release
  with the cup base more than 1.5 cm from the scale top fails `released_<h>m_above_scale`.
- Re-score: v1 honest 0/20 (released 0.17 m), v2 honest 20/20 (8 mm release, 0.21 m/s peak), reference 20/20.

### 3.6 Sim cameras, depth noise, implementor mode (`e898e35`, `e3cba7b`)

- Shoulder camera (ZED 2i stand-in, 640x360, HFOV 110, nominal pose 1.0 m forward, 0.35 m left, 0.6 m up,
  30 deg down) and wrist camera (D405 stand-in, 640x480, HFOV 87, 5 cm behind the flange, 6 cm to the side,
  looking along the approach axis). Both marked uncalibrated-nominal. The hand occludes the left third of
  the wrist image, which is realistic.
- `get_rgbd(cam)` returns rgb, metric depth with NaN, K, and `T_cam_base` in OpenCV convention (+z forward,
  +y down); `pixel_to_base(cam, u, v, depth=None)` unprojects a pixel of the last frame. Calibration is
  assumed known, as a real system would have.
- `--depth-noise`: sigma(z) per camera, 2 % holes, edge bleed by one random dilation at > 2 cm jumps,
  wrist NaN outside 0.07-0.50 m. Off by default.
- **Implementor mode**: no `get_object_pose`; the agent is given the privileged skill as a reference and
  told to obtain poses from the cameras; cv2 allowed; failed trials save shoulder/wrist RGB+depth at the
  first move and at the grasp and attach two images to the next prompt; cost per iteration from usage with
  a $2 cap.
- Result: 20/20 at iteration 1 both clean and noisy; cross-conditions 20/20. The feedback path was still
  never exercised by a real failure; the format was verified offline with a deliberately broken skill.

### 3.7 Traces, audit, camera jitter (`292315c`)

- `--trace-api`: every API call per trial to JSON; `audit.md` per run with API counts, the verbatim scene
  facts shown to the agent, a hard-coded-fallback heuristic (a `move_ee` target within 2 mm of a numeric
  literal in the source), a camera-read timeline, and the jitter applied.
- `--camera-jitter DPOS,DDEG`: the TRUE camera poses move per reset by up to the bounds while `get_rgbd`
  reports the nominal pose (`camera_extrinsics(nominal=True)` computes it from the stored nominal local
  pose and the parent body).
- **Finding:** clean skill 20/20 -> 14/20 (1 cm, 1 deg) -> 4/20 (2 cm, 3 deg); noisy 13/20 -> 7/20.
  Failures correlate with wrist jitter: the wrist reads from ~45 cm above the cup, so 1 deg is ~8 mm, and
  6-8 mm catches a finger on a 6 cm cup in an 8 cm gripper. No fallback branch ever executed.

### 3.8 Assets in trials, distractor, practice under jitter (`e6b1fc1`)

- `--asset XML` (repeatable) and `--asset-pos x,y,z | BODY+dx,dy,dz` on runner and replay; placement is
  re-applied at every reset. `replay.py` infers implementor mode from `get_rgbd` in the source and
  `--save-frames` writes every camera frame.
- **Distractor:** red cube 12 cm from the cup, clean skill 20/20. Fragile reason: both estimators keep only
  red points high up (top 2.5 cm of the red cloud; above z = 7 cm); a 2.9 cm cube never reaches them.
- **Practice under 1 cm / 1 deg jitter:** 13 -> 14 -> 14 -> 19/20 ($0.36). The agent invented: a sideways
  12 cm hand offset so the hand does not occlude the wrist view, a size sanity check on the detection,
  gripper-width checks after grasp (one re-grasp) and after lift, and re-detecting the HELD cup in the
  shoulder camera to correct the in-hand offset at placement (an honest version of v1's privileged
  re-read). Re-score: no jitter 20/20, 1 cm/1 deg 19/20, 2 cm/3 deg 7/20 (the shoulder correction relies on
  the shoulder's own calibration). Committed as `agent/skills/cup_on_scale_implementor_jitter.py`.

### 3.9 Scan-to-MJCF pipeline (branch `scan-pipeline`, `c1e9de0`, `ec1b192`, `03d91c1`)

- Survey of SimFoundry and ACDC in `real2sim/NOTES.md` (PolaRiS not public). Adopted: near-convex single-hull
  short-circuit, bbox and CoM offsets in `meta.json`, volume sanity check. Different: measured mass and
  calipers instead of VLM estimates, inertia from the watertight mesh (not the hull union), friction in the
  MJCF geom, base-at-z=0 origin, geometric handle-to-+x yaw.
- Stages, each a function with tests on `real2sim/synthetic_scan.py` (a textured cup with a handle fused
  to a floor slab by a manifold boolean union, arbitrary scale, optional tilt, optional second body):
  ingest (texture named after the source; `--up-axis y` for Scaniverse/Polycam/glTF), clean (largest
  component or `--pick-near`; `--crop`; floor plane fitted iteratively from the lowest band, cut with a
  margin of max(3 % height, 3 mm), the cut boundary flattened onto the plane; repeated repair/close-holes
  until watertight; texture-preserving quadric decimation BEFORE hole filling because filled faces have no
  UVs), canonicalize (scan up by default, `--upright` from the floor normal or PCA; base z=0; centroid on
  z; handle to +x by area-weighted protrusion; `--yaw-deg`), scale from `--height-mm` with the `--width-mm`
  residual, collision (CoACD in a subprocess because its C++ asserts abort the interpreter, retry with
  CoACD preprocessing, convex-hull fallback; `--collision` primitives), physics (`--mass-g`, uniform density
  or `--shell`, principal-frame inertia, material table incl. wood, `--mass-source` flag), emit (plain
  relative filenames; textures as PNG downscaled to `--texture-max 2048` because MuJoCo loads PNG only),
  validate (5 cm drop: tilt < 2 deg, drift < 5 mm; grasp at `top - 2.5 cm` and lift 10 cm with the expected
  width from the bbox; `--hollow` sphere test; two PNGs; report).
- **No scipy** (not an allowed dependency): convex hulls and point-to-surface distances go through pymeshlab.
- **Real scan (red cube, Scaniverse):** metric already (scale factor 1.004 vs 29 mm), Y-up, table patch
  included, open bottom. Single hull, 625 kg/m^3, drop PASS 1.7 deg, grasp PASS. Mass 16 g is ESTIMATED
  (flagged); the scan itself stays untracked in `real2sim/scans/`.

### 3.10 Skill safety (branch `skill-safety`, `4aa4052`, cap retuned in `92c6f07`)

- Per-move cap `--max-move-m` (now 0.45): guards a runaway single command (wrong units, a typo), not a
  normal home-to-workspace reach of 0.33-0.41 m. At 0.30 it rejected the first move of every practised
  skill, so 0.30 would have failed the real run at move one. Reach check `--reach-tol-m 0.01 /
  --reach-tol-deg 5`: a blocking move ending farther than that ends the trial `move_not_reached_<dist>`.
- `move_down_until_contact(max_dist_m, force_n=5, dyn=0.05)`: 5 mm steps until the external vertical
  force (zeroed at the call) exceeds the threshold or the descent is blocked. `ext_force()` on all three
  backends. Recommended in the prompt for placing. Tested with the scale height typed 1 cm wrong.
- `--real`: Enter during a trial is a software stop (`select` on stdin, never consumes prompt input),
  recorded as `operator_stop`. Not a substitute for the E-stop.
- All five skills re-score 20/20 at the 0.45 cap. `reference_skill_stepped.py` kept as the 0.30-m variant.

### 3.11 Housekeeping (`f94d08a`)

- `tests/conftest.py` probes `mujoco.Renderer` once and does not collect the rendering modules without a
  GL context (`FRANKA_TESTS_NO_GL=1` forces the path). README documents `MUJOCO_GL=egl` for headless Linux.
- `teleop.run()` writes one final log row before shutdown so an A/B stop is in the CSV deterministically.
- `notes/findings.md`: the dated result log.

## 4. State of the numbers (20 trials each, sim, caps active)

| Skill | default | honest | jitter 1 cm/1 deg | jitter 2 cm/3 deg | distractor |
| --- | --- | --- | --- | --- | --- |
| reference (privileged) | 20 | 20 | n/a | n/a | n/a |
| sonnet v1 (privileged) | 20 | **0** (released 0.17 m) | n/a | n/a | n/a |
| sonnet v2 honest | 20 | 20 | n/a | n/a | n/a |
| implementor clean | 20 | n/a | 14 | 4 | 20 |
| implementor noisy (+depth noise) | 20 | n/a | 13 | 7 | n/a |
| implementor jitter | 20 | n/a | 19 | 7 | n/a |

Total LLM cost over all runs: about $0.55.

## 5. Open ends, in priority order

1. **First real run.** Candidate skills: `cup_on_scale_sonnet_v2_honest.py` (privileged API with typed
   poses, no camera dependence) or `cup_on_scale_implementor_jitter.py` once perception exists. Neither
   uses `move_down_until_contact`; a re-practice with the current prompt would. Use `--global-dyn 0.1`
   first; expect ~30-40 s per trial under the 60 s limit. Command in the README.
2. **Task saturation.** Every mode one-shots the task with perfect calibration. Levers: randomize the scale
   position (TASKS.md says "later randomized"), a cup-height distractor (the current one passes by
   accident), lighting variation for the colour thresholds, or a second object class.
3. **Calibration error is the dominant real-world risk** for the implementor skills (section 3.7). The
   hand-eye calibration tool nt-box wrote (`real2sim/calibrate.py`, `--apply-to-sim` feeds `SimRobot`) is
   the fix on the real side; on the sim side, `--camera-jitter` set to the calibration's measured residual
   is the honest test.
4. **In-hand pose without privileged state**: the jitter skill's shoulder-camera re-detection is the first
   honest version; it inherits the shoulder's calibration error.
5. **Scan pipeline on more objects**: the handle rule (area above 1.25x the median radius) and the
   `--upright` floor-normal assumption are untested beyond the cube and the synthetic cup; hollow objects
   (`--hollow`, shell inertia, sphere test) untested on a real scan.
6. **Nice to have**: `--record out.mp4` on `sim_demo.py`/`replay.py` (render every control tick, pipe to
   ffmpeg) for sharing runs from a headless box.

## 6. Operating rules that came out of this

- **Interfaces are the contract.** `FrankaArm` signatures were never changed; additions only (`ext_force`,
  `home(dynamics)` from nt-box). Anything awkward for sim is worked around in `SimRobot`, not in the contract.
- **Nothing in `sim/`, `agent/`, `tasks/` imports franky**; `import mujoco` is lazy in `tasks/` so the
  NUC can run `--real`. Network only for the LLM call.
- **Dependencies**: numpy, mujoco, pytest, anthropic, google-genai, opencv-python-headless (implementor
  sandbox), trimesh, coacd, pymeshlab, manifold3d, Pillow. No scipy, no rtree, no networkx. Ask before adding.
- **Secrets**: `ANTHROPIC_API_KEY` in `.env` (gitignored, dotenv format), loaded by `agent/loop.py`.
- **Prompts are files** (`agent/prompts/*.md`) so they can be edited without touching code; the API
  docstrings are rendered into the prompt verbatim, so docstrings are prompt text.
- **Tests must not depend on local data** (nt-box fixed the jump-guard test accordingly) and must skip,
  not fail, without GL. `MUJOCO_GL=egl` in the shell profile on nt-box.
- **`--robot-run` is a station-only command** with a person at the E-stop; remote sessions are sim and code.
  Enforced since 2026-10-30: from the remote-access network (`robot.REMOTE_NET`) `FrankaArm.connect()` raises
  `RemoteSessionError` unless `FRANKA_AT_STATION=1` is set by the person at the station.
- **Pull before every session; one agent on the repo at a time**, or strict feature branches ff-merged.

## 7. Local-only data on the Mac (not in git)

`.env`; `agent/generated/` (run1 privileged, run2 honest, runA/B/C implementor, runD jitter: prompts,
responses, per-trial results); `logs/` (re-score traces, audits, validation PNGs, teleop CSVs);
`real2sim/scans/red_cube/` (Scaniverse export). Copy with scp if wanted; the committed skills, assets and
`notes/findings.md` carry everything needed to reproduce.

## 8. Command cheat sheet

```bash
# environment (nt-box)
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
git submodule update --init --depth 1 third_party/mujoco_menagerie
export MUJOCO_GL=egl
.venv/bin/python -m pytest -q tests

# sim demo / replay
python examples/sim_demo.py [--headless] [--asset sim/assets/red_cube/red_cube.xml]
python agent/replay.py --skill agent/skills/cup_on_scale_implementor_jitter.py --seed 3 [--headless] [--save-frames]

# score a skill
python agent/runner.py --skill <skill.py> --sim [--mode implementor] [--honest-grasp] [--depth-noise] \
    [--camera-jitter 0.01,1] [--asset X.xml --asset-pos cup+0,0.12,0] --trials 20 --trace-api

# practice loop
python agent/loop.py --task cup_on_scale --model claude-sonnet-5-5 --trials 20 --target 0.9 --max-iters 8 \
    [--mode implementor] [--honest-grasp] [--depth-noise] [--camera-jitter 0.01,1] --trace-api

# real robot (NUC, station only)
python agent/runner.py --real --robot-run --skill agent/skills/cup_on_scale_sonnet_v2_honest.py \
    --object-pose cup 0.19,0.37,0.045 --object-pose scale -0.059,0.428,0.02 --trials 10   # robot.py workspace nominals
python agent/runner.py --real --fake --auto-score s --skill ... --object-pose ...     # dry run anywhere

# scan -> asset
python real2sim/scan_to_mjcf.py real2sim/scans/<obj>/<file>.obj --name <obj> --up-axis y \
    --height-mm <calipers> --mass-g <scale> --material <m> --remove-floor [--hollow] [--dry-run]
```

## Reaching Franka Desk from the Mac (2026-11-30)

Desk (https://172.16.0.2) lives on nt-box's robot link only. Tunnel it through nt-box and open https://localhost:8443
(accept the certificate warning once):

```bash
ssh -L 8443:172.16.0.2:443 ende@192.168.1.239          # in the office: nt-box on the MissionRobotics Wi-Fi
ssh -L 8443:172.16.0.2:443 ende@10.168.209.246         # remote: ZeroTier
```

The ZeroTier route drops several times an hour ("Host is down" on the Mac, "Connection reset by peer" in nt-box's
sshd log): nt-box's uplink is Wi-Fi with power save on and a weak signal (-66 dBm), and ZeroTier's UDP heartbeats
do not survive it. Prefer the LAN address when on the same Wi-Fi. Remote, keep the tunnel alive and self-healing:

```bash
autossh -f -M 0 -N -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
    -L 8443:172.16.0.2:443 ende@10.168.209.246
pkill -f '8443:172.16.0.2'                              # stop it / free the port after a dead ssh
```

The cure is on nt-box (admin only, network config): Wi-Fi power save off (`wifi.powersave 2` on the connection) or a
wired uplink via a USB Ethernet adapter, since eno1 is taken by the robot. Desk through a tunnel can unlock brakes
and run tasks from anywhere: use it for status and error recovery, keep moves to the station with the E-stop in hand.

## Pre-existing test failures (state on 2026-11-30) and small backlog

Full suite: 25 failures remain after the gripper-poller fix (c2ed6ff). Nearly all come from one cause: the MuJoCo
scene's table layout no longer matches what the tests and `robot.py` assume. Symptoms: objects reported at
z = -0.66 / -0.75 where tests expect the cup top at z = 0.09 (`test_sim_cameras`, `test_trace_jitter`,
`test_honest_grasp`, `test_implementor`, `test_agent_loop` "dropped_from_-0.07m", `test_skill_safety` "no
contact"), `test_calibrate` "wrist camera does not see the whole board", and `test_real_runner` /
`test_scan_pipeline` asserting on the same chain. `TABLE_X = (-0.20, 0.38)`, `TABLE_Y = (-0.10, 0.60)`,
`TABLE_Z = 0` in `robot.py` are placeholders; the scene has the table top at z = 0 and the floor at -0.75.
Fix needs station measurements (table surface height relative to the base plate; front / back / left / right
edge distances from the base centre; positions of mat, kettle, dripper, mug), then the scene, the constants and
the object placements follow. Update 2026-12-01: the table plane and y edges are measured
(`real2sim/station_points.json`; 1.6 deg tilt about y) and applied to `sim/scenes/table_bench.xml` and the
benchmark server, but `table_cup.xml`, `robot.py`'s constants and these tests are untouched: the benchmark path
(`bench/`, `scripts/robot_server.py`) does not use them, so they stay deferred. One extra failure, `test_alignment_measures_a_yawed_headset_frame...`, is
timing-flaky under CPU load and passes alone. Scheduled as part of station session one in `notes/baselines_plan.md`.

Backlog, not yet built:
- `scripts/cam_stream.py`: `/zed/left.jpg` and `/zed/depth.jpg` answer "no frame yet (or --full not given)" unless
  `--full` is passed; make the native-size stills available in default mode.
- Contact-leash exemption while the gripper is HELD should depend on the width (> ~5 mm = holding something); on
  2026-11-30 11:25 a HELD-on-nothing gripper (0.1 mm) disabled the leash and 20 N presses caused two reflexes.
- Null-space objective while clutched: widen the joint-6 pull into a manipulability gradient plus centring of
  joints 5/7 (joint 7 wound from -7 to -170 deg before the 13:36 scoop). Would not have fixed the scoop itself.
- Status line could name the finger direction in words (`fingers=`), started and dropped on 2026-11-30.
