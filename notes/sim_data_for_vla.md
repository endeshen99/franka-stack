# Can sim-collected trajectories train pi05 / GR00T for the real cube task? (brief, 2026-12-03)

## The question and why it matters

The 13 teleop episodes of 2026-12-03 (`data/lerobot/cube_v1`, `cube_v1_gr00t`) are about to fine-tune pi05-DROID (LoRA)
and GR00T-N1.7-DROID (projector + head) per `training/README.md`. Teleop costs station time with Ende at the E-stop:
11 episodes took 7 minutes once the rig worked, but the rig took two days. The MuJoCo cell (`sim/scenes/table_bench.xml`)
already has the calibrated shoulder camera, today's ZED Mini wrist pose, the measured table plane, the scanned cube and
the station's taped marks, and every way of driving the sim arm can record episodes in the same format as the arm. If
sim episodes train a policy that works on the arm, or at least cut the number of real episodes needed, the pour-over
subtasks (six of them, each needing demonstrations) become much cheaper. The honest prior from the literature is: sim
data alone rarely transfers for vision policies, sim + real co-training usually helps, and the gain depends on how well
the cameras and the action/dynamics are matched, which is exactly where this cell is already strong.

## What we have

**Real data.** 13 episodes, 4550 frames at 15 Hz (recorded at 30 Hz, idle-trimmed, `--only-success`), cube always at
one spot (grasp (48, -8) cm, place (43, 21) cm), two cameras at 640x360 (`exterior_image_1_left` = ZED 2i shoulder,
`wrist_image_left` = ZED Mini on the rev-5 bracket, tilt 45, left eye on the finger plane). State 8 = joints + DROID
gripper (0 open, 1 closed); action 8 = DROID-normalised joint velocity, (q[t+1] - q[t]) / 0.2 rad, clipped to [-1, 1],
plus the gripper target. The gr00t-droid layout is 17-D (eef_9d + gripper + joints) with the NEXT measured frame as
the action (the teleop command leads the arm by 15-20 mm, 100-190 mm after a latch, so commands as relative actions
would teach a lunge). Every other action form is stored too (`action.joint_position`, `action.cartesian_*`), so the
action space is a training-time choice (`scripts/episodes_to_lerobot.py`).

**Sim.** `scripts/robot_server.py --backend sim` runs the FR3 + Franka Hand in `table_bench.xml`: table top raised and
tilted to the measured plane (sim touch = real touch within 2.5 mm at six points), cube and tape-cross marker at the
station marks, the YCB mug and the parametric V60 from today's branch parked under the table. Cameras: the shoulder from
the 2026-12-02 recalibration (`real2sim/calibration.json` `sim` block, `pos 0.683 0.576 0.517`, fovy 67.9) and the wrist
camera attached to `hand/hand` from the same block, written by `calibrate.py --apply-to-sim`; today's ZED Mini run wrote
`pos=[-0.0532, 0.0166, 0.0604] quat=[0.181, 0.6716, -0.6923, -0.1922]` (main checkout, uncommitted at the time of writing;
the committed block is still the D405's, so the sim wrist view is the D405's until that file is committed). Rendering is
MuJoCo's rasteriser: wood texture on the table, checker ground plane, gradient skybox, two lights, the arm's Menagerie
materials, the scanned cube texture. Dynamics: the Cartesian path is an impedance tracker on the real arm and a stepped
IK servo in sim; the joint path (`franka_joint`, the VLAs) is torque tracking on the arm (stiffness 150 Nm/rad,
targets within 0.1 rad of the measured joints, 0.05 rad per step cap) and the same clamp in sim.

**Recording in sim.** `robot_server.py --backend sim --record` attaches the same `EpisodeRecorder` with
`frames_from_sim` (renders both cameras at the served sizes, 30 Hz requested, 26 Hz effective with two renders per
tick; `notes/baselines_plan.md` 2026-12-02); the harness records every trial with `-E record=<label>`; `teleop.py --sim`
has its own recorder path (`make_recorder` with `frames_from_sim`). The converter does not care which backend an
episode came from (`meta.json` says `backend: sim`). So the data path sim -> LeRobot -> `finetune_pi05.sh` exists end to
end today; the 2026-12-02 entry says it was checked on the MuJoCo backend.

**Demonstrators in sim.** (1) The scripted oracles in `bench/tests/test_bench.py` (`_Oracle` for the cube, driven
through the full harness stack with privileged body positions; `_DripperOracle` on the branch). (2) The skills API and
runner (`agent/runner.py --skill ... --sim --trials N --seed`, randomised resets per seed, `--camera-jitter DPOS,DDEG`,
`--object-pose`), with eight committed skills (`agent/skills/cube_on_target_*.py`, 18-20/20 in sim), but these run on
`SimRobot` directly in `table_cup.xml`, not through the server, so they do not record. (3) Teleop against the sim arm
with the real Quest (`teleop.py --sim`). (4) LLM agents through the harness (Fable, Astra with pointing: 2/2 today in
17-18 calls).

**Conventions that must match.** Camera names and sizes (640x360 both), the wrist roll (the D405 was rolled 180,
`-E rotate=wrist=180`; the Mini is upright, no rotate), the gripper polarity (wire = 1 - DROID), the 15 Hz frame grid,
the 0.2 rad velocity scale, the joint-space start pose (HOME_Q; episodes tagged `reset`), and the cube/mark positions.
All of these are already shared between the sim server and the arm server because they are the same code.

## Why the VLAs flailed, and what that says about more data

The zero-shot record is in `notes/baselines_plan.md` (2026-12-01): pi05 0/3, GR00T 0/3 on the arm, one reflex-aborted
attempt each; in sim pi05 hovered and swept (`logs/bench/vla_sim/cube-pick_3f05f8af.json`), GR00T went to the cube and
hovered with it between the fingers, stage 1 (`cube-pick_73cc55f6.json`). The diagnosis the notes settled on was
observation mismatch, not the adapter: DROID's own controller applies a normalised velocity of 1 as 0.2 rad per 15 Hz
step, which is what our converter and robocurve's `velocity_action_scale` use, and our 0.05 rad/step cap is four times
gentler than a DROID rig. pi05's commanded motion on the arm had 59% of joint-steps at the cap and a direction reversal
every 5 steps (`cube-pick_c8efdcb4.json`, `scripts/vla_trial_stats.py`); GR00T jittered at 0.009 rad/step with a reversal on
46% of steps and drifted to the mats. The two observation causes named: the D405 looked ~6 cm behind the fingertips so
the cube left the wrist frame exactly when the gripper arrived (the Mini bracket fixes this), and the exterior camera
behind the robot with pour-over clutter in frame. One more: pi05 keeps a closed gripper closed (replay diagnostics,
`cube-pick_64b13ef4.json`), so a wrong gripper state at trial start ruins the trial.

Reading for the sim question: the flailing in both domains is a pretrained policy out of distribution on the images,
and fine-tuning on in-domain images is the standard fix; 13 episodes at one cube position will teach the mapping for that
one layout. Sim episodes can add cube positions, lighting and camera jitter cheaply, which is the part the 13 real
episodes cannot give. They cannot fix a mismatch in how the arm responds to the actions (the tracker's 1-3 cm lag and the
~0.13 rad/s pace on the big joints), because those are the same for sim-trained and real-trained policies at deployment;
the sim arm should be made to lag like the real one, not the other way round. So: more data helps the perception side,
which is where the evidence says the failures were; it does not help the action-execution side, which was already shown
to be the adapter working as DROID intended.

## Options to collect sim trajectories

**(a) Scripted oracle through the harness, randomised.** Code exists: `_Oracle` plans from privileged `bodies`, the
harness places objects per the scene `layout` with `-T jitter_m`, the server records with `--record` + `-E record=`. Missing:
the oracle lives in a test file (move it to `bench/franka_bench/oracle.py` and register it as `--policy oracle`, ~40
lines), per-episode variation beyond cube xy (approach height, yaw, speed, a retry branch), and a check that the oracle's
joint trajectory looks like a human's rather than four straight Cartesian segments at constant speed (the velocity
distribution matters: DROID teleop is jerky and slow; a smooth oracle teaches a different action prior). Cost: one
episode is ~20 s of sim at realtime, so 200 episodes is ~1.5 h unattended; non-realtime sim would be faster but the
recorder is wall-clock paced. Realism: low behavioural variety, perfect grasps, no corrections. Best used as the bulk
of a mixture, not alone.

**(b) Teleop in sim.** `teleop.py --sim --record` with the station Quest over adb works today (the alignment check and
the sim arm in realtime). Gives human-like motion, retries and gripper timing identical to the real episodes, through the
same impedance-style servo. Missing: nothing in code; the cost is Ende's time again (but no E-stop, no reflexes, no
homing failures: perhaps 30 episodes in 20 minutes, with cube positions varied by `place`). Realism: high on behaviour,
sim visuals.

**(c) LLM-agent runs as demonstrations.** Fable/Astra with pointing now solve the sim cube in ~17 calls and ~55 s wall,
recorded like any trial (`-E record=astra`). Motion is stepwise (move_to targets, pauses for pictures), which is
unlike teleop and unlike what a 15 Hz policy should output; the recorder stores the measured states so the derived
actions are the tracker's smooth response, not the step commands, which is acceptable. Cost ~$0.30 per episode, slow
(1 min each). Realism: medium; useful as a diversity source (different approach orders), not as the base.

**(d) MimicGen-style augmentation of the 13 real episodes.** Segment each real episode at the grasp and the release,
re-target the segments to new cube/mark positions by transforming the Cartesian targets, replay them in sim through the
server's Cartesian path and record the result. This is what MimicGen does (and what DexMimicGen's real2sim2real loop did
for a 0% -> 90% humanoid result). Code: the Cartesian commands are in `steps.npz` (`cmd_ee_pos/quat`), `scripts/replay_episode.py`
already replays an episode's commands through the server (5 mm mean tracking on the real arm), the scene can be placed
per episode; missing is the segmentation and the per-segment pose transform (~150 lines) and a success filter (the
privileged check). Realism: human timing and corrections preserved, geometry varied. This is the option with the best
evidence behind it and the most reuse of what exists.

## The sim-to-real gap in this cell

* **Visuals.** The sim renders a clean wood texture and a checker floor under a gradient sky; the real shoulder image
  has the station: mats, kettle, mugs, the far wall, people. The real images also have ZED exposure and noise. The
  planar-pushing co-training study found that perfectly rendered sim data can hurt because the policy learns to tell the
  domains apart, and that gains plateau without more real data; REALM found a high-fidelity digital cousin of a DROID
  cell correlates well with real rollouts without texture matching. Levers here: real photos as the table and wall
  textures (a background image behind the table from the ZED's actual view), randomised light position and intensity,
  randomised cube colour within orange, and the existing `--camera-jitter` on both cameras (`SimRobot.set_camera_jitter`,
  1 cm / 1 deg was enough to break the privileged skills in October: `notes/findings.md` 2026-10-29).
* **Camera pose.** Shoulder within 3 / 10 / 3 mm on the tape mark after the 12-01 SDK fix and recalibrated 12-02; wrist
  from today's Mini hand-eye (1.3 mm consistency). This is the part most sim-to-real papers have to fight for and we
  already have; keep the sim block in sync with every recalibration (it is written automatically by `--apply-to-sim`).
* **Dynamics.** Real: impedance tracker lag 1-3 cm on short moves, moves end 1-2 cm short near the floor, gripper
  commands take ~1 s and cannot be interrupted, the joint tracker runs at 0.13 rad/s on the big joints. Sim: the stepped
  IK servo reaches its target within the tick. For the policies this shows up as the state/action pairs: a sim episode's
  q[t+1] - q[t] follows the command exactly, a real one lags. Mitigation: record sim episodes through the same
  `franka_joint` torque-tracker clamp (0.05 rad/step, references within 0.1 rad) so the measured deltas are bounded like
  the arm's; or add a first-order lag to the sim servo matched to the 5 mm mean / 17 mm max replay error.
* **Action representation.** Both layouts are derived from measured states at conversion, so sim and real episodes get
  identical treatment; the only sim-specific risk is the gripper: the sim Hand closes faster than the real one (~1 s with
  the 0.24 s start delay); make the sim gripper timing match or the policy will issue closes too late on the arm.
* **Object.** The scanned red cube is scaled to 3.8 cm; the station cube is orange and 1.5 in. The texture is the scan's.

## Recommended experiment plan

Go/no-go in three steps, all reusing the existing pipeline; real-arm time only in step 3.

1. **Sim data (nt-box, no GPU, ~half a day).** Move `_Oracle` into the plugin as `--policy oracle` with jitter
   parameters (approach height 8-15 cm, descend speed, a 20% retry branch, yaw of the EE within +-15 deg) and record:
   ```
   MUJOCO_GL=egl .venv/bin/python scripts/robot_server.py --backend sim --record data/episodes_sim
   .venv312/bin/inspect-robots run --task cube_pick -T scorer=auto -T trials=200 -T jitter_m=0.04 \
     --policy oracle --embodiment franka_joint -E backend=sim -E record=oracle --no-prompt --log-dir logs/bench/sim_data
   .venv312/bin/python scripts/episodes_to_lerobot.py data/episodes_sim --out data/lerobot/cube_sim_v1 --fps 15 --trim-idle --only-success
   ```
   Use `franka_joint` so the recorded joint steps pass the same 0.05 rad clamp as the arm. Add the two visual levers
   first (camera jitter at reset, light randomisation in `SimRobot.reset`), since they are a few lines each. Target:
   200 episodes, cube within +-4 cm of its mark, ~60k frames. Then 20 episodes of teleop in sim (option b) if Ende has
   20 minutes, as a behaviour-realistic slice.
2. **Three fine-tunes (Lambda A100, from the runbook's numbers: 3000 LoRA steps at batch 32 in about 1.5 h, so ~5 h for
   the set; A10 is not enough for training).** `finetune_pi05.sh` with `DATASET=` pointing at: real-only (`cube_v1`, the
   run already planned), sim-only (`cube_sim_v1`), sim+real concatenated with the real episodes upsampled to about a third
   of the batches (the co-training papers' finding is that the ratio matters and the natural ratio with 13 vs 200 episodes
   starves the real data; a 1:2 real:sim sampling is a sensible first α). Concatenation is one LeRobot dataset with both
   episode sets, or two `repo_id`s if the openpi loader on the box accepts a list; `install_openpi_config.py` adds the
   config. GR00T second, only if pi05 shows a signal (its trainer run is the longer one).
3. **Evaluate.** In sim first, through the harness (`--policy openpi --embodiment franka_joint -E backend=sim`, 20 trials
   each with `-T jitter_m=0.04`, `scorer=auto`): sim-only and sim+real should be well above real-only here, or step 1
   produced data the policy cannot use. Then on the arm, Ende at the E-stop, 10 trials per checkpoint at the training spot
   and 5 displaced by 5-10 cm, 5-minute VLA cap, operator-scored, `-E record=` so the rollouts are data too.
   **Decision rule:** if sim+real beats real-only on the arm by 2 or more successes out of 10 at the displaced positions,
   sim data goes into the pour-over plan (the dripper scene already exists on the branch) and the next real sessions are
   spent on variety, not volume. If sim-only scores 0 and sim+real equals real-only, stop; the real data budget goes to
   teleop variety instead. If sim+real is worse than real-only, the visual gap is the cause: try textures from station
   photos before giving up.

GPU hours: three pi05 LoRA runs ~5 h, sim evaluation on the A10 ~1 h of serving, GR00T if run ~2 h more. Budget one
A100 day.

## Open questions for Ende

* Which mixture first: oracle-only sim (fast, stereotyped) or wait for 20 teleop-in-sim episodes (human-like, needs you)?
* Is a modest visual effort acceptable before the first run (station photos as textures, light randomisation), or run the
  plain render first as the cheapest test?
* The sim wrist camera: commit today's `--apply-to-sim` block (the Mini pose) before recording; it is uncommitted in main.
* Cube positions in the next real session: vary them (the sim will), or keep one spot so real and sim differ only in domain?
* RL later (your RLinf fork): a sim-trained policy is the natural starting point for GRPO in sim, which is the other
  reason to get the sim data path working even if sim-only transfer fails.

## Sources

Repo: `notes/baselines_plan.md` (2026-12-01 VLA entries, 2026-12-02 recorder, 2026-12-03 datasets), `training/README.md`,
`scripts/episodes_to_lerobot.py`, `recorder.py`, `scripts/robot_server.py`, `bench/tests/test_bench.py`, `agent/runner.py`,
`notes/findings.md` (camera jitter, 2026-10-29). External:
[Sim-and-Real Co-Training (Maddukuri et al., RSS 2025)](https://arxiv.org/abs/2503.24361), its follow-up
[Mechanistic Analysis of Sim-and-Real Co-Training](https://arxiv.org/html/2604.13645v1) (natural mixing ratio, camera
alignment), [Empirical Analysis of Sim-and-Real Cotraining for Planar Pushing](https://arxiv.org/html/2503.22634v1)
(2-7x gains, plateau, over-perfect renders hurt), [RoboCasa](https://arxiv.org/pdf/2406.02523) (real Franka on DROID: 13.6%
real-only -> 24.4% with MimicGen sim co-training), [MimicGen](https://arxiv.org/pdf/2310.17596),
[DexMimicGen](https://arxiv.org/abs/2410.24185) (real2sim2real 0% -> 90%), [DynaMimicGen](https://arxiv.org/pdf/2511.16223)
(real Franka policy 26-86%), [KnowDemo](https://arxiv.org/pdf/2609.21229) (pi0.5 fine-tuned on generated sim demos only,
50-70% real), [Learning to Grasp Anything by Playing with Random Toys](https://arxiv.org/pdf/2510.12866) (pi0-FAST on
ManiSkill data, real DROID Franka), [REALM](https://arxiv.org/pdf/2512.19562) (DROID digital cousin, visual gap without
texture matching), [SIMPLER](https://arxiv.org/html/2405.05941v1), [Real-is-Sim](https://arxiv.org/abs/2504.03597),
[NVIDIA GR00T N1 blog](https://developer.nvidia.com/blog/accelerate-generalist-humanoid-robot-development-with-nvidia-isaac-gr00t-n1)
(synthetic + real pretraining, +40%), [GR00T-Mimic pipeline](https://developer.nvidia.com/blog/building-a-synthetic-motion-generation-pipeline-for-humanoid-robot-learning).
