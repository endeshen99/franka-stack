# Handover to the Mac dev session (written on nt-box, 2026-12-12)

For a Claude Code session on Ende's Mac M1 Pro that drives nt-box over ssh. Everything the code and `notes/`
already record is left out; this file holds what a fresh checkout cannot tell you.

## The larger goal

A Franka FR3 station (New Theory, shared PC `nt-box`) learning the pour-over task, with a MuJoCo twin kept close
enough to the real cell that it can generate data, evaluate checkpoints and later supply physics (contact force,
friction) that image-only VLAs lack.  Benchmarks of LLM agents and VLAs on a cube pick-and-place came first
(`notes/baselines_plan.md`); pi05 fine-tunes on teleop demos reached 1/7 on the arm (`cube_v3`).  The direction
settled on 2026-12-12: a scripted controller in the twin as teacher, a point-cloud student policy, a tracked twin
on the real arm, and force as an output beside motion.  Push-T is the first task for that stack because nothing is
grasped and the object stays visible.  Stages: 1 scripted Push-T in the twin (Mac), 2 the same controller on the
arm from a tracked twin (station), 3 point-cloud student trained on stage-1 demos (Mac or nt-box GPU), 4 twin
force vs measured force, then a force/stiffness head (station).

## The three most recent implementations (all on main, all with tests and a note)

1. **Sim-gap experiment** (`notes/sim_gap_spec.md`, 2026-12-09).  Question: with the same robot state, how
   differently does pi05 act on twin renders vs real frames, and which sim changes shrink that.  Built on nt-box:
   `scripts/sim_twin_frames.py` (frame pairs + six variants), `training/openpi/eval_offline.py --frames/--images/
   --noise-seed/--embed` (phase B), `scripts/sim_gap_report.py` (phase C), `tests/test_sim_gap.py`.  Sets built:
   tune 320 frames, report 150, under `logs/sim_gap/` on nt-box only (~1.5 GB, git-ignored).  Not run on a GPU
   yet; the Lambda commands are in the spec.  The payoff test (phase D) still says 10 sim trials per checkpoint;
   Ende wants 50 and stage-level scoring: change the spec.  Phase E (black-box tuning of ~15 sim parameters) is
   unbuilt.
2. **Wrist-camera scan stack** (`notes/scan_pipeline.md`, `real2sim/SCAN_AGENT.md`, 2026-12-09).  Object on the
   table -> wrist sweep -> base-frame cloud -> box/cylinder/sphere primitives with scores -> MJCF asset at the
   measured pose; plus a pose-only single-view mode.  `scripts/scan_object.py`, `real2sim/scan_pipeline.py`,
   server op `rgbd`.  Sim results: cube half-size within 0.3 mm, yaw 0.1 deg, IoU 0.85-0.91.  The real acceptance
   test (cube on its mark, read view consistency first) has not run.
3. **Key-pose controller** (`notes/keypose_spec.md`, 2026-12-09/10).  Scripted pick-and-place from object state,
   same code in the twin and on the arm: `keypose/` (state, primitives, grasps, plan, checks, runner),
   `scripts/keypose_run.py`, plans as JSON in `keypose/plans/`, chains of plans, object-relative frames, per-part
   grasps for scanned multi-part objects, waypoint/spiral path primitive.  50/50 in sim; a recorded episode
   replays in the realtime twin at 1.3 mm mean tracking.  Real runs (known pose, scan pose, 20 live trials) not
   done.  Tests: `tests/test_keypose.py` (8), `tests/test_keypose_extend.py` (9).  Missing for pour-over: a scale
   feedback primitive, collision-aware motion beyond the clearance height.

## Facts not in the repo

- **Pre-existing test failures** (about 25 of 340): test_skill_safety, test_teleop_dof, test_trace_jitter,
  test_cube_on_target, test_honest_grasp, test_implementor, test_calibrate, test_calibrate_mujoco,
  test_real_runner, test_robot_server, test_scan_pipeline, test_sim_cameras, test_sim_expert.  Older sim
  assertions, failing before the key-pose work, some flaky.  Not regressions; a separate pass when wanted.
- **Rendering**: nt-box used `MUJOCO_GL=egl`; the sim cameras were verified only under EGL.  Check the Mac render
  path first (`tests/test_sim_cameras.py`, `tests/test_keypose.py`).
- **Pythons**: Mac `.venv` is Homebrew 3.10; nt-box `.venv` is 3.14 (mujoco, cv2, trimesh, PIL, pyarrow, scipy;
  no matplotlib) and `.venv312` (harness, 3.12, no pip: install with
  `.venv/bin/python -m pip --python .venv312/bin/python install <pkg>`).  Keep code compatible with both.
- **Git-ignored data lives only on nt-box**: `data/` (episodes, scans, keypose trials), `logs/` (sim-gap sets),
  `.env` (ANTHROPIC_API_KEY).  Move with rsync/scp over the office LAN, not git.
- **Assets**: the twin `red_cube` is a lumpy phone scan (held width 31 mm vs 35.5 mm real) and not a reference;
  `synthetic_cup` is hollow and unsuitable as a support.  Real cube 38 mm; cube mark at (0.4717, -0.084).
- **nt-box hardware**: RTX 5060 8 GB, 14 GB RAM, 10 cores, RT kernel.  Small training fits; bigger goes to Lambda.
- **Reaching nt-box**: office Wi-Fi 192.168.1.239 (fast); ZeroTier 10.168.209.246 drops several times an hour
  (Wi-Fi power save, admin-only fix), use autossh with ServerAliveInterval=15.  Desk: `ssh -L
  8443:172.16.0.2:443 ende@192.168.1.239`, then https://localhost:8443.
- **Lambda**: A100 40 GB rented per session, terminated when idle.  Filesystem `franka-pour-over` (Virginia, ~187
  GB) holds checkpoints (own_g/1999 = run 3, v3/3000 = cube_v3), datasets, openpi checkout,
  `franka-stack-training/`, HF token at `cache/hf/token`, `RESUME.md` (bring-up, serve, sim bench),
  `terminate.sh`.  Launch with `training/lambda_launch.sh`.  The API key lives on the laptop and on the instance at
  `/home/ubuntu/.lambda_api_key` (mode 600), never on nt-box.  Dashboard launches carry only the laptop key;
  append nt-box's key if nt-box must log in.  No fixed-time terminate: a 20-min check terminates only when all
  stages are done; failed stages get fixed and relaunched, healthy runs are never killed.
- **Shell lesson**: `pkill -f`/`pgrep -f` with a pattern that also appears in the same Bash command kills the
  tool's own shell (exit 144).  Stop by PID or tmux session; never kill and relaunch in one call.

## Rules that must travel (from nt-box's global CLAUDE.md; copy into the Mac CLAUDE.md)

nt-box is shared.  Never modify /home/admin, /etc, network config, kernel, NVIDIA driver, CUDA, ZED SDK, Tailscale,
GRUB, DKMS.  No apt upgrade/dist-upgrade/autoremove; apt install of small tools only after asking; no sudo without
asking.  Work only in /home/ende; ask before changes outside the repo.  The Franka (172.16.0.2 over eno1) and the
two cameras (ZED 2i, RealSense D405, plus the ZED Mini on the wrist) are each held by one process: before opening
one, `pgrep -af 'arc run|franka|zed'` and `ss -tnp | grep 172.16.0.2`; if another user's process holds it, stop and
say so, never kill it.  Never run anything that connects to 172.16.0.2 unless Ende says "robot run".  Anything
that moves the arm: ask first, every time, confirm Ende is at the E-stop; Ende types those commands in a terminal
at the station with `FRANKA_AT_STATION=1`, which only Ende sets.  `FrankaArm.connect()` refuses from a ZeroTier
source (10.168.0.0/16) without that variable; never set it on Ende's behalf or work around the guard.  Over ssh
from the Mac these rules hold unchanged.  Station commands go out as a short numbered list of paste-able lines,
server terminal first, everything else in a second terminal.  Design questions get a prose answer first, edits
only after an explicit go.  Commit trailer `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>` plus the
session link; commit with `-c core.hooksPath=/dev/null`; push after each stage.

## To-dos for the Mac session

First hour:
1. `git pull`; `.venv/bin/python -m pytest -q tests/test_keypose.py tests/test_keypose_extend.py tests/test_sim_cameras.py`
   (expect 17 passes; note what the camera tests do without EGL).
2. `.venv/bin/python scripts/robot_server.py --backend sim --no-sim-realtime` in one terminal, then
   `.venv/bin/python scripts/keypose_run.py plan --plan cube_pick_place` and
   `.venv/bin/python scripts/keypose_run.py run --trials 3 --out data/keypose/mac_smoke` to see the runner work locally.
3. Copy the rules above into the Mac's `~/.claude/CLAUDE.md` (or the project CLAUDE.md) and add: nt-box via
   `ssh ende@192.168.1.239`, same constraints.

Stage 1 (Mac):
4. T-block asset (box primitives through `real2sim/scan_pipeline.emit` or a hand-written MJCF), `--asset` on the server.
5. A push plan: new motion type or a plan with `contact` + `path` steps; the runner's `object` frame already gives
   the T's pose.  Stage ladder for pushing (touched / translated / rotated / within tolerance), goal check
   object_on_target with a yaw tolerance.
6. Random starts, 50 sim trials, stage scoring; log the twin's pusher force (`O_F_ext` equivalent from the sim
   state) per step for stage 4.
7. Vary the shape (other letters) once the T works.

Stage 3 (Mac or nt-box GPU):
8. Point-cloud observation from the twin (sample the T's mesh in the base frame, add tracking noise), recorded
   beside the episode; a DP3-style student on stage-1 episodes; check MPS kernels (farthest point sampling).

Code for stages 2 and 4 against the simulator (Mac), runs on the station (nt-box, Ende at the E-stop):
9. Pose tracker interface for the T (FoundationPose first, GaussTwin fallback) behind the existing `LivePose`
   source in `keypose/state.py`; test against the sim `rgbd` op.
10. Force logging op in the robot server (measured external wrench per step) and the sim equivalent.

Carry-overs unchanged: the sim-gap GPU sessions (spec, 50 trials + stage scoring edit first), the scan and key-pose
real acceptance runs, the Quest correction round and retrain, the scale feedback primitive, mug/dripper scans and a
kettle asset, the stray untracked files on nt-box (`clear`, `gripper`, `ssh`: junk, delete), the pre-existing test
failures.
