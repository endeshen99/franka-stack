# franka-stack

Thin Python adapter for the Franka FR3 at `172.16.0.2`, built on
[franky](https://github.com/TimSchneider42/franky) 2.0.0 (bundles libfranka 0.21.2).
Everything that talks to the arm sits behind `--robot-run`; `--dry-run` swaps in
`FakeRobot` / synthetic cameras so the whole stack runs on a laptop.

Python: `.venv/bin/python` (3.10). `requirements.txt` holds the cross-platform set (`numpy`,
`mujoco`, `pytest`); the robot PC additionally has `franky-control 2.0.0`, `opencv-python`,
`pyrealsense2` (Linux-only wheels). A MuJoCo simulation backend (`sim/`, below) runs the whole
stack on a laptop without franky.

## Files

| File | What it is |
| --- | --- |
| `robot.py` | `FrankaArm` (franky.Robot + franky.Gripper wrapper) and `FakeRobot` with the same interface. Pose math helpers (`ee_delta_to_pose`, quaternion/matrix conversions). |
| `cameras.py` | `Cameras`: ZED 2i left image via OpenCV (UVC side-by-side frame, left half cropped, no ZED SDK) plus a RealSense colour stream via `pyrealsense2` when present. |
| `examples/wrist_wiggle.py` | Reads `q`, moves joint 7 by +0.035 rad with a slow `JointMotion`, prints `done`. |
| `teleop.py` | Meta Quest right-controller teleop driving `FrankaArm`/`FakeRobot` through `servo()`. Clutch on the side grip, trigger = gripper, joystick click = re-zero forward, A/B = stop. |
| `third_party/oculus_reader/` | jborbik's maintained fork of RAIL's `oculus_reader` (Quest 3 support, OpenXR app). Installed editable into `.venv`. APK fetched from Git LFS, not installed on any headset. |
| `third_party/oculus_reader_rail_berkeley/` | The original RAIL repo DROID pins as a submodule (legacy VrApi APK, Quest 1/2). Reference only. |
| `sim/sim_robot.py` | `SimRobot`: MuJoCo backend with the `FrankaArm` interface (joint position actuators, DLS IK on the EE site, gripper futures). `build_model()` composes the scene. |
| `sim/scenes/table_cup.xml` | FR3 on a table (base = world origin, table top z = 0), cup, flat "scale" target, scene camera. Includes Menagerie's `fr3.xml`. |
| `examples/sim_demo.py` | Viewer / headless pick-up demo on `SimRobot`: home, above the cup, descend, grasp, lift, hold; `--headless` writes `logs/sim_demo.png`. |
| `third_party/mujoco_menagerie/` | MuJoCo Menagerie (git submodule, Apache-2.0): `franka_fr3` arm + `franka_emika_panda/hand.xml` gripper. |
| `tests/test_dry_run.py` | Offline checks of the math helpers and `FakeRobot` behaviour (the franky quaternion check is skipped where franky is absent). |
| `tests/test_sim_robot.py` | `SimRobot`: scene loads, home/move_ee accuracy, grasp lifts the cup, state dict matches `FakeRobot`, servo convergence, realtime mode. |
| `tests/test_teleop.py` | Offline checks of the teleop frame mapping, re-zero, clamps and gripper debounce. |
| `tests/test_check_mode.py` | Axis-map syntax, axis-map suggestion logic, calib file round trip. |
| `teleop_calib.json` | Written by teleop: last good axis map + yaw re-zero (created on first successful check or re-zero). |
| `logs/teleop_*.csv` | One row per servo tick from every teleop run (normal and `--check`): controller pose/buttons, clutch, mapped delta, target, actual EE, gripper width, check step id. |

## FrankaArm API

```python
from robot import FrankaArm, FakeRobot, ee_delta_to_pose, HOME_Q

arm = FrankaArm().connect("172.16.0.2", relative_dynamics_factor=0.1)  # 20 Nm / 20 N collision limits (Franka factory)
st = arm.get_state()        # ee_pose (4x4), ee_pos, ee_quat (xyzw), q, dq, gripper_width, timestamp
arm.home()                  # JointMotion to [0, -pi/4, 0, -3pi/4, 0, pi/2, pi/4]
arm.move_joints(q, blocking=True)
arm.move_ee(pose_4x4, blocking=True)

# 30-60 Hz streaming. Default "impedance" mode: the first servo() starts one franky
# CartesianImpedanceTrackingMotion, later calls only set_reference() (no re-planning, no
# motion-generator discontinuity checks; compliant, wrench bounded by stiffness x error clip and by the
# per-axis force_constraints derived from tau_frac, see "Commanded-torque budget" below).
# "pose" mode preempts a CartesianMotion per tick, clamped to the measured pose, effective dyn <= 0.05.
arm.configure_servo("impedance", translational_stiffness=400, rotational_stiffness=30, tau_frac=0.5)
target = ee_delta_to_pose(st["ee_pose"], dpos=[0, 0, 0.01], drot=[0, 0, 0])
arm.servo(target)
arm.stop()                  # impedance: TorqueStopMotion ramp-down; required before a later JointMotion

fut = arm.gripper_grasp(width=0.03, force=20)   # franky *_async -> BoolFuture, non-blocking
arm.gripper_move(0.08, speed=0.1)
arm.gripper_width
arm.stop(); arm.recover()
```

`FakeRobot()` exposes the same methods, integrates the targets and prints them.

## Teleop (teleop.py)

```bash
.venv/bin/python teleop.py --dry-run --fake-controller --duration 5   # no hardware at all
.venv/bin/python teleop.py --dry-run                                   # real Quest via adb, FakeRobot
.venv/bin/python teleop.py --robot-run                                 # real Quest, real arm
.venv/bin/python teleop.py --robot-run --quest-ip 192.168.x.y          # adb over wifi
```

Options: `--pos-scale 0.5 --rot-scale 1.0 --alpha 0.3 --max-step-m 0.02 --max-step-deg 5
--axis-map "x:-z,y:-x,z:y" --servo-hz 30 --input-hz 60 --collision-nm 20 --collision-n 20
--servo-mode impedance|pose --k-trans 400 --k-rot 30 --tau-frac 0.5 --error-clip-m 0.03 --error-clip-deg 10
--posture-stiffness 5 --trigger-on 0.3 --trigger-off 0.2`
(collision thresholds also on `wrist_wiggle.py`; Franka factory 20/20, franky's own default 20/30).
After a servo error the clutch drops and the grip is ignored until released and re-pressed. The axis map reads "base x = -headset z,
base y = -headset x, base z = +headset y" (headset: x right, y up, z backward); the default is an
operator standing behind the robot facing +x. Joystick click re-zeros only the yaw, so gravity
stays aligned.

Calibration file: the last good axis map and yaw re-zero are stored in
`~/franka-stack/teleop_calib.json` and loaded on every run. Precedence is `--axis-map` > calib
file > built-in default. `--no-calib` ignores and never writes the file, `--calib-file PATH` relocates it.
Yaw rules: a normal run saves the yaw on every joystick click and prints
`[teleop] yaw re-zeroed to X deg (saved)`; `--check` saves only the axis map and leaves the file's
yaw untouched (the step-8 test click is not persisted); `--reset-yaw` writes yaw=0 (keeping the
stored axis map) and exits.

Log: every run (normal and `--check`) writes `logs/teleop_YYYYmmdd_HHMMSS.csv` (override with
`--log PATH`), one row per servo tick (30 Hz): `t`, `t_rel`, `step` (check-mode step id, e.g.
`2_forward`), raw controller position + quaternion (xyzw, headset frame), buttons (`btn_A/B/RJ/RG/RTr`,
analog `trig`, `grip_analog`, `js_x/y`), `clutch`, `gripper_cmd_closed`, mapped delta in the base
frame (`d_x/y/z`, `drot_x/y/z` rotvec, raw target minus latched EE), smoothed target pose
(`tgt_*`), actual EE pose (`ee_*`, FakeRobot or real), `gripper_width`, `rezero_count`,
`latch_count`, `has_errors`, `errors` (libfranka error names). Empty cells mean "not available yet".
The path is printed on exit. A franky exception in the servo loop is printed and releases the clutch;
a robot error state prints `[teleop] ROBOT ERROR: ...` once when it appears. `FrankaArm.gripper_width`
polls the hand at most every 0.5 s (the read blocks for tens of ms and holds the GIL).

### Guided check (`--check`)

```bash
.venv/bin/python teleop.py --dry-run --check                        # live Quest controller, FakeRobot
.venv/bin/python teleop.py --dry-run --check --fake-controller      # scripted fake operator, no hardware
.venv/bin/python teleop.py --dry-run --check --axis-map "x:x,y:y,z:z"   # try a candidate map
```

Nine steps, 30 s timeout each (`--step-timeout`): hold grip; move forward, left, up ~10 cm;
release and verify the target freezes for 2 s; grip again and verify the re-latch has no jump;
trigger close/open; joystick click; A/B exit. Each axis step prints a 2 s "get ready" countdown,
then re-latches the reference to the controller's current pose (grip still held) and says GO, so
displacement is measured from wherever the hand is - no need to return to a start point. The
target must move >= 3 cm on the expected +axis and that axis must dominate; the measured line
also reports how far the hand travelled. The summary table lists PASS/FAIL/TIMEOUT with measured
deltas. If an axis step fails, it prints the axis map that would make all three pass, e.g.
`re-run with: --check --axis-map "x:-z,y:-x,z:y"`. When all three axis steps pass, the map is
saved to the calib file (yaw unchanged). `--check` always uses FakeRobot.

Quest setup (your step, not automated here): developer mode on the headset, USB debugging
accepted, `adb devices` shows it. The first `OculusReader()` call installs
`third_party/oculus_reader/oculus_reader/APK/teleop-debug.apk` (the fork's OpenXR build) if
the app is missing. Quest 3 / 3S: Meta dropped VrApi support in 2022, and the RAIL APK is a
VrApi (Mobile SDK 1.50) build that users on Quest 3 reported as broken (rail-berkeley issue
5), so use the fork's APK. The fork marks Quest 3 as beta and does not mention the 3S; the
3S runs the same Horizon OS, chipset and Touch Plus controllers as the Quest 3, so expect the
same APK to apply, but it is untested. The original VrApi APK is at
`third_party/oculus_reader_rail_berkeley/oculus_reader/APK/teleop-debug.apk` (fetched from LFS).

## Simulation (MuJoCo, no hardware)

`sim/sim_robot.py` implements the `FrankaArm` interface on top of MuJoCo, so anything that runs on
`FakeRobot` runs on `SimRobot`. The arm is MuJoCo Menagerie's FR3 with the Panda hand attached at
the flange (Menagerie's `franka_fr3` has no gripper); the EE site reproduces `O_T_EE` (flange +
0.1034 m, hand rotated -45 deg), and at `HOME_Q` it lands on `HOME_POSE`. The robot base frame is
the world origin, so sim and real coordinates agree.

```bash
/opt/homebrew/bin/python3.10 -m venv .venv            # or any Python 3.10-3.12
.venv/bin/pip install -r requirements.txt
git submodule update --init --depth 1 third_party/mujoco_menagerie

.venv/bin/mjpython examples/sim_demo.py                 # macOS: viewer needs mjpython (UI thread)
.venv/bin/python   examples/sim_demo.py                 # Linux
.venv/bin/python   examples/sim_demo.py --headless      # any OS: no viewer, writes logs/sim_demo.png
.venv/bin/python   teleop.py --sim --fake-controller --duration 5   # teleop against the sim
.venv/bin/python   teleop.py --sim                      # real Quest via adb, simulated arm
.venv/bin/python   -m pytest -q tests                   # all tests, headless
```

`mjpython` ships with the `mujoco` wheel (`.venv/bin/mjpython`); on macOS the passive viewer
must own the main thread and `sim_demo.py` prints an error if started with plain `python`.

What is and is not modelled:

* Physics at 2 ms. `move_joints`/`move_ee` run synchronised trapezoidal profiles (joint space,
  or a straight Cartesian line tracked by damped-least-squares IK on `mj_jac`) under the FR3
  velocity/acceleration limits scaled by *global x per-motion* dynamics factor, as franky does.
  Jerk limits, Ruckig's exact timing and collision reflexes are not modelled; `errors` is `""`
  unless a blocking motion fails to settle (blocked by an object).
* `servo()` in impedance mode pulls the joint targets toward the reference through the IK with a
  50 ms time constant and the configured error clips; pose mode applies the same clamps as
  `FrankaArm`. With `SimRobot(realtime=True)` (what `teleop.py --sim` uses) a background thread
  steps the physics at wall-clock pace; by default (tests, demo) the sim only advances inside
  blocking calls, `servo()` (one `servo_dt` per call), `SimFuture.wait()` and `step(dt)`.
* Gripper commands ramp the finger width at `speed` and return a `SimFuture`; a grasp holds the
  configured force and reports success with libfranka's epsilon rule.
* The cup is 6 cm in diameter (the brief said 8 cm, but the Franka Hand only opens to 80 mm).

## Practice loop (LLM writes the skill, sim scores it)

`tasks/TASKS.md` is the task spec. `agent/loop.py` asks an LLM for a `skill.py` that uses only the
skill API (`agent/skills_api.py`: `get_object_pose`, `get_ee_pose`, `move_ee`, `move_ee_relative`,
`grasp`, `release`, `home`, `sleep`), runs it across randomized resets on `SimRobot`, scores it with
the task's success predicate (`tasks/cup_on_scale.py`) and feeds the per-mode failure counts and
example traces back until the target success rate is reached. Generated code runs in a sandbox
(only `math`/`numpy` imports, no robot/mujoco/os/network access). Prompts are files in
`agent/prompts/`.

```bash
# key in the environment or in .env (ANTHROPIC_API_KEY or GOOGLE_API_KEY); never committed
.venv/bin/python agent/loop.py --task cup_on_scale --model claude-sonnet-5-5 --trials 20 --target 0.9 --max-iters 8
.venv/bin/python agent/loop.py --model gemini-2.5-flash ...                 # Google GenAI SDK
.venv/bin/mjpython agent/replay.py --skill agent/generated/<run>/best_skill.py --seed 3   # watch one trial (macOS viewer)
.venv/bin/python   agent/replay.py --skill agent/reference_skill.py --seed 3 --headless   # PNG in logs/
```

Outputs land in `agent/generated/<timestamp>_<task>/iter_<k>/{prompt.md, response.md, skill.py,
results.json}` plus `summary.json` and `best_skill.py` (gitignored). `agent/reference_skill.py` is a
hand-written skill that the tests require to pass >= 18/20, so the loop can succeed before any LLM
is involved. `--honest-grasp` (loop and runner, default off) freezes `get_object_pose()` between
`grasp()` and `release()` at the pose seen when the grasp was commanded, i.e. no privileged in-hand
tracking; `get_gripper_width()` and `is_grasped()` give the skill real gripper feedback instead.
Committed skills: `agent/skills/cup_on_scale_sonnet_v1.py` (privileged run) and
`cup_on_scale_sonnet_v2_honest.py` (honest run). The loop connects `SimRobot` with a global dynamics factor of 1.0, so the API's `dyn`
argument is the full fraction of the robot's limits; on the real arm the global factor (0.1) applies
on top.

## Running an agent skill on the real robot

`agent/runner.py --real` binds the same eight skill-API functions to `FrankaArm` instead of
`SimRobot` (global dynamics factor `--global-dyn`, default 0.1 like teleop; the skill's `dyn`
multiplies it). There is no perception yet: `--object-pose NAME x,y,z[,qx,qy,qz,qw]` gives
`get_object_pose(NAME)` its answer, the same pose on every call, also after a grasp (no in-hand
tracking is faked). Before each trial the runner prints the poses, homes the arm (Enter / q), waits
for you to place the object, runs the skill with a workspace guard (targets below the table or
more than 0.8 m from the base are rejected before they are sent), stops on Ctrl-C or any robot
error, and asks you to score the trial. Logs: `logs/real_<timestamp>_<task>/results.csv`
(trial, success, reason, duration_s, errors) and `trial_NN_state.csv` (EE pose + gripper width at
10 Hz, teleop CSV style).

On the NUC (brakes released, FCI active, hand on the E-stop):

```bash
python agent/runner.py --real --robot-run --skill agent/skills/cup_on_scale_sonnet_v1.py \
    --object-pose cup 0.47,-0.10,0.045 --object-pose scale 0.45,0.15,0.02 --trials 10
```

`agent/generated/` is gitignored, so the loop's `best_skill.py` is committed verbatim as
`agent/skills/cup_on_scale_sonnet_v1.py` and travels with the repo (otherwise `scp` the file to the
NUC by hand). Dry run of the same code path without a robot: add `--fake --auto-score s` (FakeRobot,
no prompts). `--real` without `--robot-run` sets everything up and refuses to connect.
`python agent/runner.py --skill <file> --sim --trials 20` scores a skill in the sim.

Known difference of the Sonnet skill on the real arm: after lifting it re-reads the cup pose to
compute the in-hand offset; with a typed pose that offset is (0, 0, cup_z - 0.22) and the release
height comes out ~17 cm too high. `agent/reference_skill.py` (20/20 in sim) has no such read.

## Running (dry run, no hardware)

```bash
cd ~/franka-stack
.venv/bin/python robot.py --dry-run                 # connect/home/servo/gripper demo on FakeRobot
.venv/bin/python examples/wrist_wiggle.py --dry-run # wrist wiggle on FakeRobot
.venv/bin/python cameras.py --dry-run --frames 5    # synthetic frames
.venv/bin/python cameras.py --list                  # enumerate /dev/video* and RealSense devices
.venv/bin/python tests/test_dry_run.py              # offline unit checks
.venv/bin/python tests/test_teleop.py               # teleop mapping/clamp/debounce checks
.venv/bin/python tests/test_check_mode.py           # axis-map syntax, suggestion, calib file
```

## Running on the arm

Unlock brakes in Desk, activate FCI, stand at the E-stop, then:

```bash
.venv/bin/python examples/wrist_wiggle.py --robot-run            # +0.035 rad on joint 7, ~3 s
.venv/bin/python examples/wrist_wiggle.py --robot-run --delta -0.035
.venv/bin/python robot.py --robot-run                            # full demo incl. home(), gripper
.venv/bin/python cameras.py --frames 30 --save /tmp/frames       # real cameras
```

Notes:

* The global dynamics factor is 0.1 (10 % of velocity/acceleration/jerk limits);
  per-motion factors multiply it, they cannot raise it.
* franky forbids changing control-signal type while in motion: `move_joints()`/`move_ee()` end a
  running impedance tracker themselves; in pose mode call `stop()` or `wait()` before switching.
* Why impedance mode: preempting a `CartesianMotion` every tick restarts Ruckig from franky's
  estimated state. libfranka tolerates a commanded-acceleration jump of jerk x dt = 4.5 m/s^2 (8.5
  rad/s^2) per 1 ms sample, i.e. a velocity mismatch of only 4.5 mm/s at the switch; the mismatch
  grows with speed (clean at `--robot-dyn 0.05`, `cartesian_motion_generator_acceleration_discontinuity`
  at 0.15). The tracking motion is franky 2.0's documented API for online references and has no
  such check. `--robot-dyn` still governs `home()`/`wrist_wiggle` JointMotions.
* Gripper latency: the command itself is non-blocking and fires on the first trigger edge (0.3
  press / 0.2 release on the analog trigger; the 0.3 s debounce only defers repeat toggles). The
  remaining floor is the Franka Hand: its own command reaction (~0.1 s) plus travel at its rated
  finger speed (0.1 m/s is the libfranka example value; the Hand clamps to its maximum), so a full
  80 mm stroke takes on the order of 1 s. Reduce `gripper_open_width` to shorten the stroke.
* Exceptions from asynchronous motions surface on the next `move()`/`wait()`.
  After a reflex, call `recover()`.
* Commanded-torque budget (`--tau-frac`, default 0.5; `--k-trans`/`--k-rot` default 400 N/m / 30 Nm/rad):
  franky's Cartesian impedance controller computes the joint torques inside its C++ control loop and
  exposes no per-joint clamp; `register_callback` only hands Python a read-only copy of `Torques.tau_J`,
  `TorqueSafetyParams` holds the torque *rate* limit (`max_delta_tau`) and the soft joint-limit repulsion,
  and the reaction system has no joint-torque `Measure`. The one amplitude bound the API accepts is
  `force_constraints`, a per-axis box on the Cartesian wrench. `FrankaArm._start_tracking` converts the
  fraction into that box with worst-case FR3 lever arms (`FR3_LEVER_TRANS/ROT` in `robot.py`, sampled from
  the MuJoCo model), so no configuration can demand more than the fraction from any joint. The 12 Nm wrist
  joints bind: 0.5 gives about 5 N / 2.3 Nm per axis with the default gains, below the spring maxima
  (K x clip = 12 N / 5.2 Nm), so the bound rather than the spring limits contact forces; raise `--tau-frac`
  for firmer contact. Not covered: gravity/Coriolis compensation (libfranka adds it after the command) and
  the nullspace posture torque (`--posture-stiffness`). `--tau-monitor` records the real peak |tau_J|.
