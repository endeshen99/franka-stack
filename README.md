# franka-stack

Thin Python adapter for the Franka FR3 at `172.16.0.2`, built on
[franky](https://github.com/TimSchneider42/franky) 2.0.0 (bundles libfranka 0.21.2).
Everything that talks to the arm sits behind `--robot-run`; `--dry-run` swaps in
`FakeRobot` / synthetic cameras so the whole stack runs on a laptop.

> **This code moves a real robot.** Anything behind `--robot-run` drives a Franka FR3 at full authority. Run it
> only with a person at the E-stop, after reading "Running on the arm" below. The remote-session guard assumes
> this repository's own network layout; set `FRANKA_REMOTE_NET` (or `robot.REMOTE_NET`) to yours. The
> simulator, the agent loop and the scan pipeline need no hardware.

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
| `teleop.py` | Meta Quest right-controller teleop driving `FrankaArm`/`FakeRobot` through `servo()`. Clutch on the side grip (relative-on-engage), A = grasp and hold, B = release, joystick click = stop, index trigger held 1 s with the grip released = go HOME (`--home-hold-s`); `--dof 4` (default, orientation locked) or `6`; engage/tracking guards, `--require-home`, alignment check. Fixed stance map (operator beside the robot facing the direction the arm reaches at home, `robot.py` WORKSPACE_YAW). |
| `third_party/oculus_reader/` | jborbik's maintained fork of RAIL's `oculus_reader` (Quest 3 support, OpenXR app). Installed editable into `.venv`. APK fetched from Git LFS, not installed on any headset. |
| `third_party/oculus_reader_rail_berkeley/` | The original RAIL repo DROID pins as a submodule (legacy VrApi APK, Quest 1/2). Reference only. |
| `sim/sim_robot.py` | `SimRobot`: MuJoCo backend with the `FrankaArm` interface (joint position actuators, DLS IK on the EE site, gripper futures). `build_model()` composes the scene. |
| `sim/scenes/table_cup.xml` | FR3 on a table (base = world origin, table top z = 0), cup, flat "scale" target, scene camera. Includes Menagerie's `fr3.xml`. |
| `examples/sim_demo.py` | Viewer / headless pick-up demo on `SimRobot`: home, above the cup, descend, grasp, lift, hold; `--headless` writes `logs/sim_demo.png`. |
| `third_party/mujoco_menagerie/` | MuJoCo Menagerie (git submodule, Apache-2.0): `franka_fr3` arm + `franka_emika_panda/hand.xml` gripper. |
| `tests/test_dry_run.py` | Offline checks of the math helpers and `FakeRobot` behaviour (the franky quaternion check is skipped where franky is absent). |
| `tests/test_sim_robot.py` | `SimRobot`: scene loads, home/move_ee accuracy, grasp lifts the cup, state dict matches `FakeRobot`, servo convergence, realtime mode. |
| `tests/test_teleop.py` | Offline checks of the teleop frame mapping, clamps and gripper debounce. |
| `tests/test_teleop_dof.py` | 4/6-DOF convention, relative-on-engage, engage/tracking guards, `--require-home`, alignment check. |
| `real2sim/calibrate.py` | Hand-eye calibration of both cameras with a ChArUco board (4x3, 50/38 mm, DICT_4X4_50; `--print-board` PDF with a 100 mm ruler, `--ruler-mm` scales): `--wrist` (D405 vs board on the table, 20 scripted poses, Daniilidis + Tsai + Park) -> `T_ee_cam`; `--shoulder` (ZED vs a marker on the gripper) or `--shoulder-from-board` (`--touch` three corners, one ZED frame) -> `T_base_cam`. Writes `real2sim/calibration.json` (DROID format + 4x4 + history), refuses above 5 mm / 1 deg, `--apply-to-sim`, `--fake` synthetic rig. |
| `real2sim/calibration.json` | Written by calibrate.py: `<serial>_left: {pose, timestamp}` (DROID), `matrices`, `history`, `board`, `sim`. |
| `tests/test_calibrate.py` | Hand-eye solvers on synthetic motions, Euler convention, board/marker detection, the fake rig end to end (wrist, shoulder, from-board, touch), residual refusal, calibration.json format/history, `--apply-to-sim`, board PDF. |
| `tests/test_calibrate_mujoco.py` | `--fake --fake-renderer mujoco` (board textured into the MuJoCo scene); needs an OpenGL context, skipped without one. |
| `scripts/cam_stream.py` | Browser preview of both cameras on one page (`:8080`): ZED left | depth and D405 colour | depth as MJPEG streams, `/status` for frame counters. ZED depth via `pyzed` (SDK depth mode `--zed-depth`, default `performance`), with a UVC fallback (no depth) when `pyzed` does not match the installed SDK; picks the best D405 mode the USB link allows. Holds both cameras while it runs. |
| `scripts/quest_awake.sh` | Keeps the Meta Quest awake for a teleop session: `adb devices` check (fails if none usable), the four `adb shell settings`/`am broadcast` commands, then `dumpsys power` must say `mWakefulness=Awake`. |
| `tests/test_gripper_poller.py` | `FrankaArm` gripper thread: `get_state()` < 2 ms with an 80 ms stub width read, commands dispatched off the caller's thread, results cached, clean shutdown; tau_frac 1.5 bounds. |
| `tests/test_teleop_leash_timing.py` | Baked impedance defaults, `--leash-m` hold-back behaviour, the joint-velocity leash, rotation leash, Jacobian joint-limit and wrist-singularity guards, contact leash, wrist-ring detector, clutched posture recovery, per-tick timing columns and stall attribution in the tracking report, `scripts/quest_awake.sh` against a fake `adb`. |
| `tests/test_teleop_home_report.py` | `--home-first` countdown / already-home skip / `--home-confirm` prompt / blocking slow home / exit codes; `--tracking-report` statistics on synthetic arrays and on a FakeRobot servo log. |
| `tests/test_check_mode.py` | Axis-map syntax, axis-map suggestion logic, retired calib file is ignored with a warning. |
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
arm.configure_servo("impedance", translational_stiffness=600, rotational_stiffness=30, tau_frac=1.5)
target = ee_delta_to_pose(st["ee_pose"], dpos=[0, 0, 0.01], drot=[0, 0, 0])
arm.servo(target)
arm.stop()                  # impedance: TorqueStopMotion ramp-down; required before a later JointMotion

fut = arm.gripper_grasp(width=0.03, force=20)   # queued to FrankaArm's gripper thread -> GripperFuture (wait/get)
arm.gripper_move(0.08, speed=0.1)
arm.gripper_width           # cached by that thread (2 Hz poll); never a network read on the caller's thread
arm.gripper_last_result     # outcome of the last completed command (grasp: True = holding)
arm.stop(); arm.recover()
```

`FakeRobot()` exposes the same methods, integrates the targets and prints them.

## Teleop (teleop.py)

```bash
.venv/bin/python teleop.py --dry-run --fake-controller --duration 5   # no hardware at all
.venv/bin/python teleop.py --dry-run                                   # real Quest via adb, FakeRobot
.venv/bin/python teleop.py --robot-run                                 # real Quest, real arm (4-DOF)
.venv/bin/python teleop.py --robot-run --dof 6                         # + relative orientation
.venv/bin/python teleop.py --robot-run --quest-ip 192.168.x.y          # adb over wifi
```

**Stance (fixed, 2026-10-28; default map changed 2026-11-29).** The operator stands *beside* the robot,
parallel to it, facing the direction the arm reaches (robot +x). Hand forward = robot +x, hand left = robot +y,
hand up = robot +z. The headset->base rotation is a fixed axis map. For a headset recentred facing +x it is
`x:-z,y:-x,z:y` (`teleop.BESIDE_AXIS_MAP`: base x = -headset z, base y = -headset x, base z = +headset y). The
station headset's tracking frame turned out to be yawed 180 deg from that (alignment check, 2026-11-29: left
came out as -y, forward as -x), so the **default is the rotated map `x:z,y:x,z:y`**, which passed all three
alignment moves. Nothing per-session is layered on it: the joystick click is ignored and there is no
calibration file (a leftover one from before 2026-10-28 only triggers a startup warning). If the alignment
check fails after the headset was recentred or rebooted, use the map it prints (`--axis-map`, e.g.
`--axis-map x:-z,y:-x,z:y`).

**Control convention.** Everything is relative-on-engage. On each grip press the controller pose and the
measured EE pose are latched as a pair; the target is the latched EE pose plus the mapped controller
*change* since the latch, so the first tick after a latch has zero delta by construction.

* `--dof 4` (default): translation + gripper. Orientation is locked to the EE orientation at the latch
  (intended: the gripper-down home orientation). Controller orientation is never read or applied.
* `--dof 6`: orientation relative-on-engage: only the change of controller orientation since the latch
  is applied (through the axis map, `--rot-scale`, per-tick clamp, smoothing). No absolute yaw or
  orientation frame exists anywhere.

**Guards (all default on).**

* Engage guard: on the first servo tick after a latch the target is compared with the measured EE; more
  than `--engage-max-m 0.05` / `--engage-max-deg 30` of error refuses the clutch, prints the errors and
  commands nothing (release and re-press to try again).
* Controller-jump guard: if the raw controller pose moves more than `--ctrl-jump-m 0.05` / `--ctrl-jump-deg 20`
  between consecutive input ticks (60 Hz, so 5 cm per tick is 3 m/s, unphysical for a hand), Quest tracking
  is treated as lost: the target is frozen where it is, the clutch dropped, the jump printed, and the grip
  must be released and re-pressed (fresh latch at the new pose). The thresholds scale with the elapsed
  input ticks when the input thread was late, so a stalled loop does not look like a glitch. Jumps while
  unclutched are only counted. `ctrl_jump_count` is logged; the tracking report lists every jump. Seen
  2026-10-29 16:40: a 135 mm step between two input ticks mid-clutch (`logs/teleop_dof6_s05_1640.csv`).
* Workspace floor (`--z-min 0.01`, `--no-z-min` disables): the commanded target's z, i.e. the O_T_EE origin
  in the base frame (the fingertip centre with the Hand's default EE frame; the table top is z = 0), is
  clamped to z_min. Like the leash, the raw hand target keeps its value, so lifting the hand works at once.
  A rate-limited one-liner prints while the clamp is active and `zmin_clamp_count` counts clamped ticks.
  **Picking from the table means descending to the floor and closing the gripper, not pressing through it**;
  the 20 N collision reflex stays the backstop if something is in the way (2026-10-29 16:49: the target
  was driven to z = 0.004 with the fingertips on the table, `cartesian_reflex`).
* Reflex auto-recovery (`--auto-recover`, default on): when the robot is in an error state at a grip press
  and the current errors are only soft reflexes (`cartesian_reflex`, `joint_reflex`; rule: any `*_reflex`,
  `robot.SOFT_REFLEXES`), `robot.recover()` is called once, the impedance tracking motion restarts on the
  next command (latched at the current pose) and the cleared errors are printed. Hard faults
  (`robot.HARD_FAULTS`: joint/Cartesian position or velocity limits, `tau_J_range_violation`,
  `communication_constraints_violation`, power limit, motion-generator discontinuities, instability, and
  any name not recognised) are never auto-recovered: the grip is refused with a pointer to Desk. Before
  this, a reflex left the arm in Reflex mode and every re-grip failed with "command not possible in mode
  Reflex". `recover_count` is logged and reported.
* Tracking guard: every tick, if the measured EE is more than `--track-max-m 0.10` / `--track-max-deg 45`
  from the last commanded target, `robot.stop()` is called, the clutch dropped and the grip blocked.
  This is the net against a controller that runs away on its own.
* Leash (`--leash-m 0.03`, 0 disables): the commanded target position may never be more than this far
  ahead of the *measured* EE. The excess is held back, not dropped: the raw hand target keeps the full
  displacement and the commanded target advances as the arm catches up. A loop stall or a fast hand can
  therefore not park the spring reference far from the arm.
* Rotation leash (`--leash-deg 10`, 0 disables): the same for orientation. A 6-DOF wrist turn used to wind the
  reference up to 33 deg ahead of the arm, the spring saturated at its 10 deg clip, and letting go released all
  of it into the arm. All three leashes also keep running after the grip is released (status `clutch=hold`): the
  frozen target still pulls the arm the last few mm / deg, and that settling is leashed too. The third fault on
  2026-11-29 (15:14) was joint 6 creeping into its range end 20 s after a release, unwatched.
* Joint-limit guard (`--qlim-soft-deg 15 --qlim-hard-deg 5 --qlim-push 0.1`; 0 disables): the leashes can only
  stop pulling, they cannot tell which way is out. `robot.fr3_jacobian` (DH kinematics, validated against the
  logged arm poses to 0.06 mm) gives the torque the spring puts on each joint, `tau_j = J[:, j] . K lead`. For
  a joint within the soft margin of a position limit the part of the command that drives it toward the limit
  is scaled down, to nothing at the hard margin; within the hard margin or past the limit the command is
  adjusted so the spring pushes the joint back out with 10 % of its rated torque (1.2 Nm on the wrist, 8.7 Nm on the big joints, both bounded by the spring clip). The fourth fault on 2026-11-29
  (15:24): the hand had been tilted from vertical to 79 deg over the session, which parks joint 6 at its range
  end at table height; the velocity leash held it 121 ticks but it still drifted 6 deg past the limit and a
  0.07 rad/s twitch tripped the reflex. The status shows `tilt=NNdeg` (hand from vertical) and
  `qlim=jN(hold|push)`; the report counts the guard's ticks.
* Wrist-singularity guard (`--sing-soft-deg 12 --sing-hard-deg 6`; 0 disables): the same mechanism keeps
  joint 6 away from 0 and 180 deg, where the axes of joints 5 and 7 line up and the wrist loses a direction. Near
  there the spring's moment pumps a 5-against-7 swing that hardly moves the hand and nothing damps it: on
  2026-11-30 (10:13) at q6 = 158 deg, with the orientation error pinned at the 10 deg clip, the swing grew at
  7 Hz to 3.3 rad/s on joint 7 within half a second and Ende hit the E-stop. Status/log modes `sing-hold` /
  `sing-push`; the message says to untwist the wrist toward its home attitude. Inside the soft margin the rotation
  leash also shrinks, to 30 % of `--leash-deg` (3 deg) at the hard margin, which caps the spring moment that fed the
  swing. The margins are narrow on purpose: with a vertical gripper low and close to the base, joint 6 sits near
  160 deg close to the base and near 168 deg far out on this table; 30/20 held the wrist for 795 ticks of the
  10:27 run and 20/10 for 484 ticks of the 10:39 run, and both times the hand could not be tilted. 12/6 leaves
  those postures alone (hold from 168 deg, push from 174). The two swings happened at 156-158 deg right after a
  push on an object, which no band that still allows work would catch, so that is handled on the contact side.
* Contact leash (`--contact-n 8 --contact-full-n 16`; 0 disables): the arm's external-force estimate is read every
  tick (`f_ext` in the state, `fext_n` in the log and `fext=` in the status). Above 8 N the part of the position
  lead that pushes into the contact is scaled down, to nothing at 16 N, so the hand can touch and press lightly but
  not lean with the spring's full force. Off while the gripper holds something, because the load's weight is in the
  estimate. Both 2026-11-30 wrist swings followed a ~15 N press of the tilted gripper on the kettle's switch and a
  slip (target held 15-30 mm below a hand that did not descend, then joint 7 rolled 40 deg in a second).
* Wrist-ring detector (`--ring-dq 1.0 --ring-reversals 3`; 0 disables): joint 5 or 7 reversing direction three times
  within 0.5 s at more than 1 rad/s is the 7 Hz swing that ended the 10:13 and 10:35 runs. Nothing in the leashes
  stops it once it is going, so it is treated like a guard trip: controller stopped, clutch dropped, grip blocked
  until released; `ring_count` in the log and report. On the 10:35 log it would have fired one tick before the reflex.
* Trigger-home (`--home-hold-s 1.0`; 0 disables): hold the index trigger for 1 s with the grip released and the
  arm goes back to HOME. Hold-to-run: it moves only while the trigger stays pressed, and releasing it stops the
  sequence at any stage (during the joint motion `robot.stop()` ramps it down and the arm stays where it stopped).
  A 2 s countdown runs first, then the hand is lifted 15 cm through the normal impedance path (leashes and guards
  on) so the joint motion does not start with the fingers in the mat, then the tracker is stopped and the same
  JointMotion as `--home-first` runs asynchronously at `--home-dyn 2.0` x `--robot-dyn` (0.2 of full dynamics,
  5-6 s from the table; the 13:36 runs took 22 s at the old 0.5). Refused while the gripper holds something; the
  joystick click and the E-stop stop it too; the next grip re-latches wherever the arm is. Status `clutch=HOMING`, log column `home_count`. This is the reset for a wound-up arm: once
  the 12:58 run was on the swung-base branch nothing short of re-homing could bring the wrist back.
* Clutched posture recovery (`--posture-k 10`; 0 disables): while the grip is held, the impedance controller's
  nullspace posture task pulls joint 6, the wrist hinge, toward its home angle of 90 deg (retuned at runtime through
  franky's `set_nullspace_gains`, torque-capped by the posture share of `--tau-frac`, 3.6 Nm). The hand pose is not
  changed by it: the pull lives in the arm's redundant elbow/wrist swivel, so it only changes how the joints share
  a motion the operator is already commanding. Grip released = damping only, nothing moves on its own (the old weak
  all-joint pull toward the start posture is gone when this is on). Status `posture=j6`, log column `posture_on`.
  2026-11-30 11:46: rolling the hand horizontal with joint 6 at 171 deg wound joint 5 from -118 to -157 deg in 20 s;
  it then sat 10 deg from its stop for 3.5 min with the joint-limit guard active every tick and the hand answering a
  quarter of the commanded rotation. Nothing in the controller pulled it back. The first version pulled joints 5 and
  7 toward home instead; in the 12:58 run that favoured the other branch of the same hand pose (base swung 80 deg,
  wrist unrolled, joint 6 at 170 deg, shoulder on its limit). Joint 6 toward 90 deg is the pull that selects the
  branch where the wrist stays clear of the singularity (sim: from that run's 15 s posture it settles at q6 = 90 with
  28 deg of margin; the 5/7 pull left it at 142 with 20).
* Joint-velocity leash (`--dq-leash-start 0.5 --dq-leash-full 0.8`; 0 disables): every servo tick reads the
  joint positions and velocities and computes each joint's velocity limit in its direction of motion from
  libfranka's FR3 envelope (`robot.fr3_joint_velocity_limits`: nominally 2.62-5.26 rad/s, shrinking to zero at
  a joint position limit). Once the fastest joint passes the start fraction of that limit, the reference's lead
  over the measured pose (translation and rotation) is scaled down linearly, to zero at the full fraction, so
  the spring stops pulling before the `joint_velocity_violation` reflex fires (a hard fault that needs Desk).
  It hit twice at the station on 2026-11-29, both times close in and low, the second with the fastest joint at
  8 % of its nominal limit: the position-dependent limit near a joint's range end was the one violated, which
  is why the leash uses it. The raw hand target is kept and moving away from a limit is never throttled, so
  the arm comes back as soon as the hand does. The status line shows `dq=NN%(jN)` (and `(LEASH)` while held),
  the log has `dq_frac`, `dq_leash_count` and `q1..q7`, and the tracking report prints the held ticks and the
  peak fraction.
* Headset yaw (`--headset-yaw DEG`, default 0): the Quest's tracking frame is whatever it last recentred to, and
  a headset stood at an angle reports hand moves rotated about the vertical (station 2026-11-29 15:39/15:42:
  forward came out at +49 deg, left at +44 deg, up fine, twice, recentring did not change it). When the
  alignment check finds forward and left rotated by the same angle (within 25 deg, at least 10 deg) it applies
  the opposite yaw to the stance map for the session, says so, prints the `--headset-yaw` value to start with
  next time, and re-runs the three moves once to confirm. Nothing is baked into the axis map.
* `--require-home` (default; `--no-require-home` to override): refuse to start unless all joints are
  within `--home-tol-deg 5` of HOME_Q, printing current vs expected joints.
* `--home-first`: after connecting and before the home / alignment checks, print current vs HOME_Q; if the arm
  is already within tolerance nothing moves, otherwise a 3 s countdown (`--home-countdown-s`, Ctrl-C aborts) and
  the homing move: `robot.home()` as a blocking JointMotion at `--home-dyn 2.0` x `--robot-dyn` (0.2 of full
  dynamics by default; 0.5 until 2026-11-30). `--home-confirm` asks instead (Enter to continue, `q` quits with exit code 4,
  nothing moved). The home check that follows is satisfied by it. This moves the arm: hand on the E-stop.
* Tracking wake step: the tracking check now starts by asking you to wave the controller in front of the headset
  until it is tracked (10 cm of tracked travel, then 1.5 s with no tracking jump), and the hold-still step fails
  on a frozen position (less than 0.3 mm of wander: a tracked hand jitters 1-5 mm). An untracked Quest controller
  reports its parked pose with 0.1 mm of jitter, which used to pass the still step as "wandered 0 mm" and then
  fail the sweep the moment tracking locked on; that was the most common stall at startup on 2026-11-30.
* Tracking check (default with a real controller; `--no-tracking-check` skips): before the alignment moves,
  hold the controller still for 2 s (at most 1 cm of wander, a live stream) and sweep it slowly about 20 cm
  and back (must return within 3 cm, no controller-jump trips). oculus_reader gives poses only, no validity
  flag, so this is how a headset that is not tracking is caught: lying on its back or with the lenses covered
  it re-solves its own position and the controller teleports 50-70 cm with the stream still at 30 Hz
  (2026-11-29). On failure it names the cause and the fix (wear the headset, or stand it upright facing you
  with the lenses clear, lights on, wait 10 s after moving it, keep the controller in front of it). Exit code 3. Each
  step gets `--check-attempts` 3 tries (with a hint on a retry); only the last attempt counts. Alignment steps print
  GO, and take their start point, only once the hand has been still for 0.4 s, so a hand still travelling when
  the countdown ends is not measured from mid-move; a timed-out move still feeds the headset-yaw estimate.
* Alignment check (default with a real controller; `--no-align` skips): before the clutch can ever
  engage, move the hand forward / left / up ~10 cm with the grip *not* held. Each displacement mapped
  through the stance map must be dominated by robot +x / +y / +z, i.e. the directions as you experience
  them from beside the robot. Nothing is commanded. A failure prints the measured directions, the map
  that would fit them, and the fix: if up is right but the horizontal axes are rotated the Quest tracking
  frame is yawed, so recenter the headset (hold the Oculus button) while facing the objects (the workspace
  forward direction, 77.5 deg from base +x) and re-run; if up or
  the handedness is wrong the stance map does not match where you stand (`--axis-map`). Exit code 3.

**Session procedure.** Stand beside the robot facing the objects (the arm's home direction, `WORKSPACE_YAW`;
`--workspace-yaw DEG` overrides it). Recenter the headset facing the same way. Start
`teleop.py --robot-run --home-first` (4-DOF); confirm the homing move at the prompt, or home the arm
yourself and start without the flag. Pass the home check, the tracking check and the alignment check. Grip, move a little,
release. Only then work. Add `--tracking-report` to get the tracking statistics printed at exit. `--check --fake-controller` is the longer offline self-test (grip,
forward/left/up through the full clutch path, release, re-grip, A/B gripper, held-B jog, joystick-click stop) on FakeRobot.

Speed caps: `--max-speed-mps 0.6` and `--max-rot-speed-dps 150` bound how fast the *commanded target* may
move. They are applied in the **servo loop** (`Teleop._servo_step`, at `--servo-hz`, after the `--alpha`
smoothing and before the leash), as a per-tick step of speed / servo rate: at the defaults 0.6 m/s / 30 Hz =
20 mm per tick and 150 deg/s / 30 Hz = 5 deg per tick. The input loop (60 Hz) never caps; the arm itself
follows the capped target through the impedance spring, so its speed is at most the target's. The legacy
`--max-step-m` / `--max-step-deg` set the per-tick step directly (same cap, not together with the speed
flags); the start-up line `[teleop] speed caps: ...` prints both forms.

Options: `--pos-scale 0.75 --rot-scale 1.0 --alpha 0.3 --max-speed-mps 0.6 --max-rot-speed-dps 150
--axis-map "x:z,y:x,z:y" --servo-hz 30 --input-hz 60 --collision-nm 20 --collision-n 20
--servo-mode impedance|pose --k-trans 600 --k-rot 30 --tau-frac 1.5 --error-clip-m 0.03 --error-clip-deg 10
--posture-stiffness 2 --gripper-force 30 --open-width 0.08 --gripper-speed 0.1 --gripper-jog-speed 0.010 --gripper-jog-segment-mm 15 --gripper-tap-s 0.15
--engage-max-m 0.05 --engage-max-deg 30
--track-max-m 0.10 --track-max-deg 45 --leash-m 0.03 --leash-deg 10 --qlim-soft-deg 15 --qlim-hard-deg 5 --qlim-push 0.1 --sing-soft-deg 12 --sing-hard-deg 6 --contact-n 8 --contact-full-n 16 --ring-dq 1.0 --ring-reversals 3 --dq-leash-start 0.5 --dq-leash-full 0.8 --ctrl-jump-m 0.05 --ctrl-jump-deg 20 --z-min 0.01
--auto-recover --home-tol-deg 5 --home-dyn 2.0`
(600/30 and posture 2 are the 4-DOF settings proven on the arm 2026-10-29, `logs/teleop_dof4_tau10_k600_1554.csv`,
at tau_frac 1.0; the default was raised to 1.5 the same evening, see "Commanded-torque budget")
(collision thresholds also on `wrist_wiggle.py`; Franka factory 20/20, franky's own default 20/30).
After a servo error or a guard trip the clutch drops and the grip is ignored until released and re-pressed.

Log: every run (normal and `--check`) writes `logs/teleop_YYYYmmdd_HHMMSS.csv` (override with
`--log PATH`), one row per servo tick (30 Hz): `t`, `t_rel`, `step` (check/alignment step id), raw
controller position + quaternion (xyzw, headset frame), buttons (`btn_A/B/RJ/RG/RTr`, analog `trig`,
`grip_analog`, `js_x/y`), `clutch`, `gripper_cmd_closed`, mapped delta in the base frame (`d_x/y/z`,
`drot_x/y/z` rotvec, raw target minus latched EE), smoothed target pose (`tgt_*`), actual EE pose
(`ee_*`), `gripper_width`, `rezero_count` (ignored joystick clicks), `latch_count`, `has_errors`,
`errors` (libfranka error names), then per-tick timing: `dt_ms` (tick start minus the previous tick's
start; > 60 ms is a stall), `tick_ms` (work before the CSV write), `ctrl_read_ms` (slowest controller
read in the input thread since the previous row), `state_read_ms` (`get_state` calls in the tick),
`servo_ms` (`servo()` = `set_reference`), `log_ms` (the previous row's CSV write), `grip_read_ms` (a Franka
Hand width read that completed during this tick on `FrankaArm`'s gripper thread), `leash_held_mm`,
`ctrl_jump_count` (cumulative controller-jump guard trips), `recover_count` (cumulative `robot.recover()`
calls after a soft reflex), `zmin_clamp_count` (cumulative servo ticks whose commanded z was lifted to z_min). `--tracking-report` re-reads this log at exit and prints the mean /
95th-percentile / max target-vs-actual distance while clutched, the lag after the target stops (time until
the EE is within 5 mm, averaged over all stop events, a release while moving included) and the settled
error 2 s after each release, and every controller-jump guard trip with its time and whether it dropped the
clutch, the reflex recoveries with their times, and the number of z-min clamped ticks;
`teleop.TrackingReport.from_csv(path).format()` gives the same report for
any older log, plus tick-spacing statistics and each stall attributed to the call that took the time
(gripper read / state read / set_reference / log write / controller read / unattributed); a stall attributed
to the gripper read is printed as a REGRESSION, because that read no longer runs on the servo path. A franky
exception in the servo loop is printed and releases the
clutch; a robot error state prints `[teleop] ROBOT ERROR: ...` once when it appears.
`FrankaArm` talks to the Franka Hand from one dedicated daemon thread only: it polls the width at 2 Hz into a
cache, dispatches `gripper_move/grasp/open` (queued, returns a `GripperFuture`) and records each command's
outcome (`gripper_last_result`). `get_state()` and `gripper_width` read the cache and never touch the Hand's
network connection. Until 2026-10-29 the poll ran inside whichever thread called `get_state()` first, which
stalled the 30 Hz servo loop by 70-130 ms about once a second (`logs/teleop_dof6_1557.csv`).

### Recording demonstrations (`recorder.py`)

Every way the arm gets driven can record episodes in one format, so teleop demos, LLM-agent runs and VLA rollouts
are all fine-tuning data (a successful agent trial is a demo). The recorder reads `robot.get_state()` and the
cameras at `--record-hz` (30) on its own thread and is told every command (`set_command`): it never touches the
robot. One directory per episode under `data/episodes/` (gitignored): `meta.json` (task, subtask, source,
`start_state` reset|continued, success, note, rates, cameras, git sha), `steps.npz` (measured `q dq ee_pos ee_quat
gripper_width f_ext`; commanded `cmd_ee_pos/quat` or `cmd_q`, `cmd_gripper`, `cmd_grasp`, `cmd_age_s`; per-camera
frame timestamps), `events.jsonl` (gripper commands, robot errors, notes) and one MJPEG `.avi` per camera with one
frame per step. `.venv/bin/python recorder.py [root]` lists what is recorded.

```bash
# teleop (robot venv): --record opens the cameras itself (no robot_server running); episodes from the terminal
.venv/bin/python teleop.py --robot-run --home-first --record --task "pick up the red cube" [--wrist-camera zedmini]
#   r = start, d = done (success), f = failure, x = discard, t <text> = task, u <stage> = subtask, n <text> = note,
#   c = the next episode continues from this state; a trigger-home marks the next episode as a clean reset
# server-side (agents, VLAs): start the server with --record, the harness with -E record=<label>
.venv/bin/python scripts/robot_server.py --backend real --robot-run --record
.venv312/bin/inspect-robots run ... --embodiment franka_joint -E backend=real -E record=pi05 ...
# the proof: replay an episode's commands open-loop through the server (MOVES THE ARM; station only)
.venv/bin/python scripts/replay_episode.py data/episodes/ep_... --verbose
# LeRobot v2.1 dataset for openpi / GR00T (harness venv: pyarrow); 15 Hz, idle ends trimmed, successes only
.venv312/bin/python scripts/episodes_to_lerobot.py data/episodes --out data/lerobot/cube --fps 15 --trim-idle --only-success --gr00t
# ... and with the operator's clutch pauses cut out (recorder clutch column, else the run's logs/teleop_*.csv; keep that dir)
.venv312/bin/python scripts/episodes_to_lerobot.py data/episodes --out data/lerobot/cube_nc --fps 15 --trim-idle --trim-clutch --only-success
# --trim-still additionally cuts clutched standstills >= 0.33 s (not around gripper commands); glitch frames are always repaired
```

**Takeover (correction data for the fine-tuning loop).** `robot_server.py --takeover quest` reads the Quest right
controller inside the server while a policy drives through the bench. Squeeze the side grip and the human has the
arm (the same `teleop.Teleop` clutch, leashes and guards as `teleop.py`, relative-on-engage so nothing jumps at the
switch; A / B grasp / release only while the grip is held); every client motion or gripper command is answered
`{"takeover": true}` and not executed. Release the grip and the policy resumes at once (nothing is held). The
joystick click asks the bench to end the trial. The recorder stamps each step with who was in control (`control`
column: 1 policy, 2 human; `meta.json` `interventions` = the human step ranges) and logs the switches as `control`
events. The bench side (`bench/franka_bench/embodiment.py`) stops sending while the grip is held and, after the
hand-back, drops the policy's buffered actions that were planned before the human moved the arm (targets more than
0.1 rad from the arm) until the next fresh chunk; the harness log shows `takeover` / `takeovers` / `resume_dropped`
in the step info and trials end with `operator_stop` on the joystick click. This is human-gated DAgger with the
clutch as the gate (RaC, Sirius and LeRobot's HIL-SERL all use the same shape); like them, train on the human
segments, not on the policy's own frames: `episodes_to_lerobot.py --frames human` cuts each takeover (>= 1 s) out
as its own dataset episode and converts episodes without a takeover whole. Protocol at the arm: let the policy
run; the moment it heads off, squeeze, first bring the arm back onto the demonstrated path (recovery), then
carry the motion forward (correction), release, repeat; click the joystick to end a trial early. In 4-DOF the
orientation held while you drive is the arm's at the moment you gripped (the policy tilts the wrist; standalone
teleop's hold of the session's first latch would snap it back to vertical on every grip); `--takeover-dof 6` lets
you untwist it. Run `scripts/quest_awake.sh` first (a sleeping headset delivers no grip at all). With `--takeover
quest` the server runs teleop's tracking and alignment checks before it serves (hand moves, nothing commanded; a
yawed headset frame is measured and the correction applied, 2026-12-04: -43 deg); a failed check refuses to start;
`--no-takeover-checks` skips them.

**Phase windows** (`scripts/segment_phases.py`, converter `--windows`): cut demos into five goal phases (reach, grasp,
carry, place, retreat) from the gripper and hand position, then train on the whole episodes plus goal-labelled windows
that end at each phase's goal event and start up to 2 s earlier; see training/README.md section 6.

**Scripted corrections in the simulator** (`scripts/sim_expert.py`): the same takeover with a script instead of
the Quest. `robot_server.py --backend sim --record --takeover script` watches the policy against the privileged
scene and takes over on the failure modes seen on the arm (hovering over the cube or the mark without descending,
a stall, a wrist tilt past 25 deg, leaving the workspace), performs one sub-task the way the 13 demonstrations did
(their heights, speeds, approach radius and creep, sampled per correction from the demos' spread), verifies it with
the sim (cube lifted / cube on the mark; a missed grasp is retried once, then the segment is marked failed and the
converter drops it) and hands back; after 75 s of episode time it completes the task. Frames are labelled
`control = expert` (code 3); `--frames human` converts human and expert segments alike. `scripts/sim_corrections.sh
N [OUT] [POLICY_PORT]` runs N unattended trials with the served policy and converts them. Tests:
`tests/test_sim_expert.py`.

```bash
# station, terminal 1: the arm + cameras + the Quest (adb over USB, or --quest-ip); --takeover-dof 6 for orientation
FRANKA_AT_STATION=1 .venv/bin/python scripts/robot_server.py --backend real --robot-run --record --takeover quest
# terminal 2: the policy trial as usual, recorded (-E record=<label>)
.venv312/bin/inspect-robots run ... --embodiment franka_joint -E backend=real -E record=pi05_r1 ...
# the correction dataset: human segments only, 15 Hz (then merge with the demos on the training box)
.venv312/bin/python scripts/episodes_to_lerobot.py data/episodes --out data/lerobot/cube_r1 --fps 15 --frames human
# plumbing check without hardware: a scripted hand that grips from t = 1 s (the policy is refused from then on)
.venv/bin/python scripts/robot_server.py --backend fake --record --takeover fake
```

The conversion resamples to `--fps`, stores `observation.state` = joints + gripper (DROID convention, 1 = closed)
and `action` = DROID-normalised joint velocity ((q[t+1]-q[t]) / 0.2 rad) + gripper target by default
(`--action joint_position` for absolute targets); every other action form (joint velocity in rad/s, next joint
position, the commanded Cartesian target, Cartesian velocity) is stored under its own column, so the action space
is chosen at training time. Videos are mp4v (OpenCV's only MP4 encoder here); `--ffmpeg` writes H.264 where ffmpeg
exists. `--gr00t` adds `meta/modality.json` and the annotation column. Validate once with `LeRobotDataset` on the
training box (lerobot needs torch, not installed here).

### Camera hand-eye calibration (`real2sim/calibrate.py`)

Cameras: ZED 2i serial 38898172 (shoulder, fixed on the table) and RealSense D405 serial 412622272773 (wrist).
Intrinsics come from the SDKs (ZED left camera, rectified; D405 colour stream = the left imager the depth is
aligned to), nothing is estimated. Board: ChArUco 4x3 squares, 50 mm squares, 38 mm markers, DICT_4X4_50.
`--print-board board.pdf` writes it at 300 dpi with a 100 mm ruler; print at 100 %, measure the ruler, pass
`--ruler-mm <measured>` (scales the board geometry). Board frame: origin at the outer corner of square (0,0)
(top-left of the print), x along the long edge (200 mm), y along the short edge (150 mm), z into the table.

```bash
.venv/bin/python real2sim/calibrate.py --print-board board.pdf
.venv/bin/python real2sim/calibrate.py --wrist --wrist-camera zedmini --robot-run --ruler-mm 99.5   # ZED Mini on the hand (from 2026-12-03); board on the table; Enter before the first move
.venv/bin/python real2sim/calibrate.py --wrist --robot-run                 # same with the RealSense D405 on the hand
.venv/bin/python real2sim/calibrate.py --touch --robot-run                 # fingertip to three board corners -> board_pose.json
.venv/bin/python real2sim/calibrate.py --shoulder-from-board --robot-run   # one ZED frame vs the touched board pose
.venv/bin/python real2sim/calibrate.py --shoulder --robot-run --gripper-marker-id 7 --gripper-marker-mm 40
.venv/bin/python real2sim/calibrate.py --wrist --fake                      # whole pipeline on a synthetic rig, no hardware
.venv/bin/python real2sim/calibrate.py --apply-to-sim-only                 # push the stored result into the sim scene
```

`--wrist`: the arm visits `--n-poses 20` scripted poses over the board (heights 0.25-0.45 m, tilt +-25 deg, yaw
+-20 deg; slow `move_ee` at `--dyn 0.1`, `--pause-s 0.5`), captures a D405 frame and the EE pose each, detects the
board (`cv2.aruco.CharucoDetector`, planar PnP + LM) and solves AX = XB for `T_ee_cam` (cam -> gripper) with
Daniilidis; Tsai and Park are reported for agreement (this OpenCV 5 wheel has the constants but not
`calibrateHandEye`, so the three solvers are implemented in numpy and cross-checked in the tests).
`--shoulder`: the ZED watches a single ArUco marker on the gripper through the same poses; `T_ee_marker` is
solved (same AX = XB, eye-to-hand form) or given with `--marker-offset`, then `T_base_cam` is averaged.
`--shoulder-from-board`: with the board's base-frame pose known (`--board-pose`, from `--touch`), `--frames 5`
ZED frames give `T_base_cam` directly: the per-session quick recalibration.

Poses with no board or fewer than `--min-corners 4` corners are rejected, and so are unreachable scripted
poses (IK failure: logged, skipped) and *ambiguous* views: a planar board seen nearly fronto-parallel has two
tilts that project almost identically (IPPE returns both); a frame whose alternative fits within 3x the chosen
pose's reprojection RMS is rejected as "ambiguous planar pose". The scripted poses therefore keep their tilt
between 40 % and 100 % of `--tilt-deg`. Reported: reprojection RMS [px] per frame and the hand-eye consistency
error (spread of the implied constant transform over poses, RMS/max in mm and deg). Nothing is written when the
consistency RMS exceeds `--max-mm 5` / `--max-deg 1` (exit 4).

Board size matters more than pose count. Only the *inner* chessboard corners are used for the wrist camera
(the most precise features), and a 4x3 board has six of them spanning 100 x 50 mm, so each pose's tilt is
known to about 0.5-1 deg even from a noise-free render; the hand-eye least squares averages this down. On the
MuJoCo rig (640x480 wrist camera, poses 0.25-0.45 m over the board) the recovered camera is within about
5 mm / 0.4 deg of the truth with the default board. `--squares WxH --square-mm --marker-mm` select another
layout, printed on the same sheet: 5x4 at 40 mm squares / 30 mm markers (12 corners) lands at 3 mm / 0.65 deg
and 6x5 at 33 / 25 (20 corners) at 4 mm / 0.2 deg on the same rig; markers under ~20 px in the image stop
being detected, so keep marker size x focal length / distance above that. `--shoulder-from-board` adds the
marker corners to the fit (`use_markers`), because from a metre away the board is small and oblique and
usually shows only four inner corners.
`real2sim/calibration.json`: DROID keys `38898172_left` / `412622272773_left` -> `{"pose": [x,y,z,rx,ry,rz],
"timestamp"}` (R = Rz Ry Rx, scipy "xyz"; wrist = cam -> gripper, shoulder = cam -> base), plus `matrices`
(4x4, residuals, intrinsics, solver table), an append-only `history`, `board`, and `sim`. `--apply-to-sim`
rewrites the `shoulder` camera of `sim/scenes/table_cup.xml` (pos / xyaxes from `T_base_cam`) and stores the
wrist camera's pose in the hand frame under `sim`, which `sim/sim_robot.py:build_model()` uses when present.
Nothing connects to 172.16.0.2 without `--robot-run`; `--fake` renders the board and marker by projective
warping (GL-free) or, with `--fake-renderer mujoco`, as a textured box in the MuJoCo scene (2 mm above the
table top so it does not z-fight the table texture, the scene's cup parked off it, the shoulder camera rendered
at the ZED's HD2K size, and the pinhole principal point at `(w/2 - 0.5, h/2 - 0.5)`: MuJoCo measures it from
the pixel-grid edge, OpenCV from pixel centres, and the half-pixel offset alone costs about a degree of tilt
on a small planar target). The MuJoCo rig's camera poses are offset from the scene's nominal ones by a fixed
14 mm / 3 deg that the calibration has to recover; `tests/test_calibrate_mujoco.py` checks it does.

Quest setup (your step, not automated here): developer mode on the headset, USB debugging
accepted, `adb devices` shows it. Then `scripts/quest_awake.sh` keeps the headset awake for a session:
it fails clearly if `adb devices` lists no usable device, sets `screen_off_timeout 1800000`,
`sleep_timeout -1`, `stay_on_while_plugged_in 3`, broadcasts `com.oculus.vrpowermanager.prox_close`
(fakes the proximity sensor so the headset does not doze when nobody wears it) and checks
`dumpsys power` for `mWakefulness=Awake` (exit 2 if not). The first `OculusReader()` call installs
`third_party/oculus_reader/oculus_reader/APK/teleop-debug.apk` (the fork's OpenXR build) if
the app is missing. Quest 3 / 3S: Meta dropped VrApi support in 2022, and the RAIL APK is a
VrApi (Mobile SDK 1.50) build that users on Quest 3 reported as broken (rail-berkeley issue
5), so use the fork's APK. The fork marks Quest 3 as beta and does not mention the 3S; the
3S runs the same Horizon OS, chipset and Touch Plus controllers as the Quest 3, so expect the
same APK to apply, but it is untested. The original VrApi APK is at
`third_party/oculus_reader_rail_berkeley/oculus_reader/APK/teleop-debug.apk` (fetched from LFS).

### Scanning objects with the wrist camera (`scripts/scan_object.py`)

A table-top object -> RGB-D sweep with the wrist camera through the robot server (`rgbd` op) -> point cloud in the
base frame -> first primitive fit (box / cylinder / sphere) -> scores against the captured views for an agent to
refine (`real2sim/SCAN_AGENT.md`) -> `sim/assets/<name>/<name>.xml` plus a drop/tilt check; `pose` gives the object
pose from one view once the shape is known. Library: `real2sim/scan_pipeline.py`; notes and the station acceptance
test: `notes/scan_pipeline.md`. Against a sim server (`--backend sim`) it needs no hardware:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py place --object red_cube --centre 0.4717 -0.084
MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py capture --name cube --centre 0.4717 -0.084 --noise
MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py fuse --name cube && .venv/bin/python scripts/scan_object.py fit --name cube
MUJOCO_GL=egl .venv/bin/python scripts/scan_object.py score --name cube && .venv/bin/python scripts/scan_object.py emit --name cube --mass-g 30
```

`capture` and `pose` move or read the real arm: station only, `--robot-run`, E-stop in hand.

### Key-pose pick-and-place (`scripts/keypose_run.py`)

A scripted controller from object state: key poses in the object's frame, resolved to the base frame at run time,
executed through the robot server's ops so a sim server and the arm run the same plan (`keypose/`). Grasp
candidates from the object's shape or its parts (a handle tab, a kettle arch), per-step checks, the stage ladder,
one log row per trial, optional episode recording. Object state: the sim's body pose, a known pose, or the scan
stack's primitives.json (file or live). Plans are JSON (`keypose/plans/`: the cube pick-and-place, a press, a
place onto another object, a spiral path) and chain with repeated `--plan`, each stage after the previous one's
goal passed. Notes and the station steps: `notes/keypose_spec.md`.

```bash
.venv/bin/python scripts/robot_server.py --backend sim --no-sim-realtime --record      # one terminal
MUJOCO_GL=egl .venv/bin/python scripts/keypose_run.py run --trials 50 --seed 0 --record kp_sim   # another
MUJOCO_GL=egl .venv/bin/python scripts/keypose_run.py run --plan press_top --trials 5
MUJOCO_GL=egl .venv/bin/python scripts/keypose_run.py plan --plan pick_place_on_object
```

`run --robot-run` on the real server moves the arm: station only, E-stop in hand.

## Simulation (MuJoCo, no hardware)

`sim/sim_robot.py` implements the `FrankaArm` interface on top of MuJoCo, so anything that runs on
`FakeRobot` runs on `SimRobot`. The arm is MuJoCo Menagerie's FR3 with the Panda hand attached at
the flange (Menagerie's `franka_fr3` has no gripper); the EE site reproduces `O_T_EE` (flange +
0.1034 m, hand rotated -45 deg), and at `HOME_Q` it lands on `HOME_POSE`. The robot base frame is
the world origin, so sim and real coordinates agree. The cell (`robot.py`, measured 2026-10-30): the
usable tabletop is x -0.20..0.38, y -0.10..0.60 (`TABLE_X`, `TABLE_Y`; the sim table has the same extents),
and joint 1 at home is turned by `WORKSPACE_YAW` = 77.5 deg so the arm faces that table. Tasks lay their
objects out in the workspace frame (base frame yawed by `WORKSPACE_YAW`; `workspace_to_base()`), chosen by
`scripts/workspace_layout.py` to keep every randomised object >= 8 cm from the table edges.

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

Headless Linux (NUC, nt-box without a display): offscreen rendering (`get_rgbd`, `--headless` PNGs,
the scan validator) needs a GL context; run with `MUJOCO_GL=egl` (NVIDIA) or `MUJOCO_GL=osmesa`.
`tests/conftest.py` and `real2sim/calibrate.py` set `MUJOCO_GL=egl` themselves on Linux when no `DISPLAY`
is set and the variable is unset (on nt-box the NVIDIA EGL device renders fine; MuJoCo's default GLFW
backend cannot without a display). The test suite probes for a context once and skips the rendering test
modules (`test_sim_cameras`, `test_implementor`, `test_trace_jitter`, `test_scan_pipeline`,
`test_calibrate_mujoco`) with a clear reason when none is available. EGL context teardown on the NVIDIA
driver reports an EGL error from the renderer's `__del__` at interpreter exit; it is harmless, and the
probe ignores it.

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

## Benchmark harness (Inspect Robots, `bench/`)

The pour-over baselines run under [Inspect Robots](https://github.com/robocurve/inspect-robots) (MIT), which
needs Python 3.11-3.13, so it lives in a second venv, `.venv312` (uv-managed, gitignored), while the robot code
stays in `.venv`. The two halves meet over localhost:

* `scripts/robot_server.py` (robot venv) holds the arm or the simulator and is the **only** place the guards live:
  Cartesian targets are clamped into a workspace box (`--x/y/z-*`, z floor = table top + 5 mm) and to 5 cm / 15 deg
  per command from the last target; joint targets to the FR3 limits and 0.2 rad per command; the real arm is
  driven through the impedance tracker (`FrankaArm.servo`) and paced to `--hz` (15). Backends: `sim` (MuJoCo,
  `sim/scenes/table_bench.xml`, cube + target marker attached), `fake` (no physics, synthetic cameras), `real`
  (needs `--robot-run`; the remote-session guard applies; `home` MOVES THE ARM).
* `bench/franka_bench` (harness venv, `pip install -e bench`) registers two embodiments on one morphology and the
  tasks: `franka_eef` (7-D absolute pose `x y z rx ry rz grip`, base frame, rotation vector relative to the
  start orientation; the LLM agents' surface) and `franka_joint` (8-D DROID-style joint positions + gripper for
  the VLAs), both 15 Hz, self-paced; `cube_pick` (one scene, `-T trials=N`, `-T scorer=operator|auto`, the
  stage ladder in the rubric text).

```bash
# terminal 1 (robot venv): the simulator
MUJOCO_GL=egl .venv/bin/python scripts/robot_server.py --backend sim
# terminal 2 (harness venv): the Claude agent on the cube, privileged success, no operator prompt
set -a; . ./.env; set +a
.venv312/bin/inspect-robots run --task cube_pick -T scorer=auto -T trials=5 --policy agent \
  --embodiment franka_eef -E backend=sim -E attended=false \
  -P model=anthropic/claude-fable-5-2 -P images=on_demand -P effort=low --no-prompt --store-frames --log-dir logs/bench
.venv312/bin/inspect-robots view logs/bench            # HTML viewer; --transcript on `inspect` shows the agent's conversation
# VLA (item 8): pi05_droid served by openpi on a GPU box, tunnelled to 127.0.0.1:8000; robocurve's adapter
#   (inspect-robots-franka, installed in .venv312) drives our joint interface with DROID camera names:
#   --policy openpi --embodiment franka_joint -E camera_names=exterior_cam,wrist_cam
# GR00T N1.7 DROID: NVIDIA's policy server (Isaac-GR00T run_gr00t_server.py, ZMQ 5555) tunnelled to nt-box; our
#   plugin bench/franka_bench/gr00t.py speaks its protocol (DROID observation: 180x320 images, eef_9d, gripper, joints):
#   --policy gr00t_droid --embodiment franka_joint -E camera_names=exterior_cam,wrist_cam [-P port=5555 -P execution_horizon=15]
# VLA trials: add -E wall_seconds=120 (the harness budget counts control steps; a VLA on the arm makes ~5 steps/s)
#   and -E rotate=wrist=180: our D405 is rolled 180 deg relative to DROID's wrist convention (reach direction goes
#   DOWN in our raw image, UP in DROID's); the pointing tool maps pixels back to the raw frame
# ZED Mini as the wrist camera (DROID's): server --wrist-camera zedmini (served 640x360; the two ZEDs are told apart
#   by model), run with -E wrist_size=640x360; no rotate flag once the Mini is mounted upright in the DROID bracket
# wiring checks without a GPU: scripts/mock_openpi_server.py and scripts/mock_gr00t_server.py
# the other frontier models, same command with (keys OPENAI_API_KEY / GEMINI_API_KEY in .env):
#   -P model=openai/gpt-6-astra -P wire=responses
#   -P model=google/gemini-robotics-er-2-preview
# with the pointing tool (item 6): add -E pointing=true; the agent gets locate(camera, x, y) -> base-frame point
#   (sim: rendered depth; station: D405 aligned depth on the wrist, table-plane intersection on the ZED)
```

Station: `FRANKA_AT_STATION=1 .venv/bin/python scripts/robot_server.py --backend real --robot-run` in terminal 1
(the commandable floor is the measured table plane from `real2sim/station_points.json` + 12 mm; `--table-plane ''`
for a flat `--z-floor`), `-E backend=real -T scorer=operator -T target="black tape mark"` without `--no-prompt` in
terminal 2; the embodiment gates on Enter before each homing and object placement (`q` at the homing gate ends the run
with the log written), and the operator answers y / partial / n with the stage number. `-E pointing=true` adds
the pointing tool on the arm too (the server loads `real2sim/calibration.json` for it).
`.venv312/bin/python -u scripts/agent_tail.py` in a third terminal follows the agent's tool calls and notes live;
`-P transcript_echo=true` prints the same into terminal 2. The task's default layout is the station's taped marks; in sim the objects
are placed there on the (tilted) table, and the sim shoulder/wrist cameras sit at the 2026-11-30 calibrated poses.

Tests: `tests/test_robot_server.py` (robot venv) and `bench/tests` (harness venv; starts the sim server itself);
`tests/test_takeover.py` covers the takeover (server side in the robot venv, bench side and the conversion in the
harness venv).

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
Committed skills: `agent/skills/cup_on_scale_sonnet_v1.py` (privileged run),
`cup_on_scale_sonnet_v2_honest.py` (honest run), `cup_on_scale_implementor_{clean,noisy}.py`
(implementor mode, see below); for `cube_on_target` (the scanned red cube onto a 10 x 10 cm marker
at a typed pose, `tasks/cube_on_target.py`, `TASKS.md`): `cube_on_target_sonnet_honest.py`,
`cube_on_target_implementor_jitter.py` (practised under `--camera-jitter 0.01,1`) and
`cube_on_target_sonnet_zeroshot.py` (written from the prompt alone, never run in sim: `--trials 0`
makes the loop do one model call and save the skill without trials). A task declares the MJCF
fragments it needs (`Task.assets`, attached by loop/runner/replay), the privileged skill shown as the
implementor reference (`Task.reference_skill`) and its failure strings for the feedback prompt
(`Task.failure_reasons`). `cube_on_target` parks the scene's cup and scale under the table at every
reset; `agent/reference_skill_cube.py` is its hand-written reference.

The predicate is trajectory-aware (`Task.observe()` at 60 Hz, `on_release()`): a free cup falling
faster than 0.3 m/s fails with `dropped_from_<h>m`, and `release()` with the cup base more than
1.5 cm from the scale top fails with `released_<h>m_above_scale` (`tasks/TASKS.md`).

**Sim cameras and implementor mode.** The scene has a shoulder camera (ZED 2i stand-in, 640x360,
HFOV 110) and a wrist camera on the hand (D405 stand-in, 640x480, HFOV 87), both at nominal,
uncalibrated poses. `SimRobot.get_rgbd(cam)` returns rgb, metric depth (NaN invalid), K and
T_cam_base (OpenCV convention); `--depth-noise` applies `sim/depth_noise.py` (sigma(z), 2 % holes,
edge bleed, wrist range 0.07-0.50 m). `--mode implementor` (loop, runner, replay) removes
`get_object_pose` from the API and adds `get_rgbd` / `pixel_to_base`, lets the skill `import cv2`,
hands the model `cup_on_scale_sonnet_v2_honest.py` as the privileged reference
(`agent/prompts/implementor.md`), and attaches camera frames from failed trials to the feedback.
`--camera-jitter DPOS_M,DDEG` (runner, loop) perturbs the true shoulder and wrist camera poses at every
reset by up to those bounds while `get_rgbd` keeps reporting the nominal `T_cam_base`, i.e. the skill's
calibration belief is wrong by that much. `--asset <name>.xml` (repeatable) attaches scanned assets to the scene in runner and replay, and
`--asset-pos x,y,z` or `--asset-pos cup+0,0.12,0` (relative to a body after the reset) places each one at
every reset, e.g. as a distractor. `agent/replay.py` infers `--mode implementor` when the skill calls
`get_rgbd`, and `--save-frames` writes the shoulder and wrist RGB + depth PNGs of every `get_rgbd`
call to `logs/replay_<ts>/`. `--trace-api` writes every API call of every trial to
`traces/trace_seedNN.json` and an `audit.md` per run (API call counts, the exact scene-facts text the
agent saw, whether a hard-coded fallback target was executed, which camera was read when, the jitter
applied) under `logs/run_<ts>_<task>/` (runner) or the iteration folder (loop). The loop connects `SimRobot` with a global dynamics factor of 1.0, so the API's `dyn`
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

Safety caps (all backends, defaults on; `--max-move-m 0.45 --reach-tol-m 0.01 --reach-tol-deg 5`): a
`move_ee` target farther than 0.45 m from the current EE is rejected with a message telling the agent to
step, and a blocking move that ends more than 1 cm / 5 deg from its target ends the trial with
`move_not_reached_<dist>`. The cap guards against a runaway single command (wrong units, a typo'd
coordinate), not against a normal home-to-workspace reach, which is 0.33-0.41 m; at 0.30 it rejected the
first move of every practised skill. `agent/reference_skill.py` is the original single-move reference;
`agent/reference_skill_stepped.py` the same skill written for a 0.30 m cap. `move_down_until_contact(max_dist_m, force_n=5, dyn=0.05)` descends in 5 mm
steps until the external vertical force (zeroed at the call; franky `O_F_ext_hat_K` on the arm,
`cfrc_ext` on the hand in sim) exceeds `force_n` or the descent is blocked, and is the recommended way to
place objects. In `--real` mode, pressing Enter during a trial is a **software stop**: `robot.stop()` is
called and the trial is recorded as `operator_stop`. It is not a substitute for the E-stop.

At the station (brakes released, FCI active, `FRANKA_AT_STATION=1` in a terminal opened at the E-stop):

```bash
python agent/runner.py --real --robot-run --skill agent/skills/cup_on_scale_sonnet_v2_honest.py \
    --object-pose cup 0.19,0.37,0.045 --object-pose scale -0.059,0.428,0.02 --trials 10
# the scanned cube onto the marker (poses are base-frame nominals from robot.py's workspace frame)
python agent/runner.py --real --robot-run --task cube_on_target --skill agent/skills/cube_on_target_sonnet_zeroshot.py \
    --object-pose cube 0.185,0.374,0.0145 --object-pose target -0.059,0.428,0.001 --global-dyn 0.1 --trials 5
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

Remote sessions are refused. `FrankaArm.connect()` first looks at `SSH_CONNECTION`: when the session's
*source* address is in the remote-access network (`FRANKA_REMOTE_NET`, default 10.168.0.0/16, i.e. someone
logged in from elsewhere) it raises `robot.RemoteSessionError` before importing franky or sending anything to
172.16.0.2, because nobody is known to be at the E-stop. If a person is standing at the station, that person sets `FRANKA_AT_STATION=1` for the
run (`FRANKA_AT_STATION=1 .venv/bin/python teleop.py --robot-run ...`); exactly "1" is accepted. Sessions
from the lab LAN or the local console, and `FakeRobot` / `SimRobot`, are not gated. `check_at_station()` is
the pure check (environment only) behind it.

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
* Joint targets (VLA policies, `servo_joints`) run on franky's `JointImpedanceTrackingMotion` for the same reason
  (2026-12-01: streamed JointMotions raised `joint_motion_generator_acceleration_discontinuity` at effective
  dynamics 0.1 and 0.05); stiffness `JOINT_SERVO_STIFFNESS` x `--joint-servo-stiffness-scale`, references within
  0.1 rad of the measured joints.
* Gripper (2026-11-29): **tap A** grasps and holds (`--gripper-force`, 30 N; the Hand's range is 30-70 N and it
  applies 30 N even when asked for less; a full kettle wants 40-60), **tap B** releases to `--open-width` (0.08 m,
  the full stroke). That is the way to use it. **Hold A** (longer than `--gripper-tap-s` 0.15) and the fingers
  close slowly (`--gripper-jog-speed` 0.010 m/s) in `--gripper-jog-segment-mm` 15 mm steps for as long as it is
  down; **hold B** and they open the same way; let go of either and the current step finishes, so the width can be
  pre-shaped anywhere between closed and open within one step (a tap of A then clamps from there). The **joystick
  click** is the software stop (A/B used to be; the index trigger used to be a hold-to-close gripper and now does
  nothing). A while holding does nothing; nothing but B ever opens the fingers, not a clutch drop, a guard trip
  or the stop.
  Why steps and not a smooth jog with a stop: measured with `scripts/gripper_probe1-7.py` (2026-11-29, see
  `notes/findings.md`): with the arm connected over FCI nothing interrupts a running Hand command (`stop()`, a
  superseding move and a superseding grasp all queue behind it, 17 of 18 trials; without the arm connection
  `stop()` lands in 0.3-2 s), every move starts 0.24 s after the previous one ends (also when queued; queuing
  deeper makes it worse), speeds of 0.01-0.04 m/s are honoured (~0.065 m/s top), and a move reaches its target
  exactly. So the only controllable jog is short exact moves with the Hand's 0.24 s pause between them; the
  pause share is 0.24 / (segment / speed + 0.24), 14 % at the defaults, and the segment is the release overshoot.
  Franka's maintainers: "the Franka Hand does not support commands in real-time" (libfranka #151, 2025, no
  update as of 2026-03); `stop()` unreliability is libfranka #111 (2021, closed unfixed 2025). DROID and most
  teleop labs use a Robotiq 2F-85 instead.
* Exceptions from asynchronous motions surface on the next `move()`/`wait()`.
  After a reflex, call `recover()` (it also forgets the impedance tracking motion, so the next `servo()` starts a
  fresh one); teleop does this automatically on the next grip press for soft reflexes only, see
  `robot.SOFT_REFLEXES` / `robot.HARD_FAULTS` and `classify_robot_errors()`.
* Commanded-torque budget (`--tau-frac`, default 1.5; `--k-trans`/`--k-rot` default 600 N/m / 30 Nm/rad):
  franky's Cartesian impedance controller computes the joint torques inside its C++ control loop and
  exposes no per-joint clamp on the task torque; `register_callback` only hands Python a read-only copy
  of `Torques.tau_J`, `TorqueSafetyParams` holds the torque *rate* limit (`max_delta_tau`) and the soft
  joint-limit repulsion, and the reaction system has no joint-torque `Measure`. **`force_constraints` is
  not a bound**: franky *replaces* the computed wrench on a constrained axis with that value, i.e. it
  commands a constant force (`src/motion/cartesian_impedance_base.cpp`). Passing it as a "bound" made the
  arm lunge on 2026-10-28 21:51 (commit 00acfa8); never use it for that. What is bounded exactly is the
  spring wrench, by stiffness x error clip per axis, so `FrankaArm._start_tracking` converts the fraction
  into per-axis force/moment bounds with worst-case FR3 lever arms (`FR3_LEVER_TRANS/ROT`, sampled from
  the MuJoCo model) and shrinks the error clips to `F/K` and `M/K`; the nullspace posture task gets
  `PostureTask.max_torque` from a 20 % share of the budget. The 12 Nm wrist joints bind: the defaults
  (1.5, 600/30) give 15.9 N / 4.6 Nm per axis (clips 26.5 mm / 8.8 deg, i.e. a worst-case 14.4 Nm on joint 5
  against its 12 Nm rating); 1.0 gives 10.6 N / 3.1 Nm (17.7 mm / 5.9 deg); `--k-rot 50` at 1.0 shifts it to
  7.7 N / 3.7 Nm (12.9 mm / 4.3 deg); 0.5 with 400/30 gave 4.1 N / 1.8 Nm (10.4 mm / 3.5 deg) and felt
  sluggish. A fraction above 1 (allowed up to 2) means the bound exceeds the rated limit only when every
  lever arm is at its worst case in the same configuration, which the sampled worst cases never are at
  once; libfranka's own `tau_J_range_violation` reflex stays the hard limit. `_start_tracking` prints the
  resulting bounds, the binding joint's worst-case torque against its rating, and this caveat. While the
  error sits beyond the clip the spring pulls with that constant force, so a tracking error pinned at the
  clip value in the log means the arm is force-limited, not stiff-limited.
  Not covered: the damping term
  (dissipative) and libfranka's gravity/Coriolis compensation. `--tau-monitor` records the real peak |tau_J|.

## License

MIT, see `LICENSE`. `third_party/mujoco_menagerie` is a git submodule under Apache-2.0 (Google DeepMind); the
Franka FR3 and Panda hand models in it carry Franka's own notice. The `oculus_reader` checkouts under
`third_party/` are cloned locally (Apache-2.0, RAIL Berkeley) and are not part of this repository.
