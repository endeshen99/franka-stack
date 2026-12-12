# Push-T from a 3D model: the four stages and what runs where

Goal (2026-12-12): a policy that takes a 3D representation of the object (here the T block's model, consumed
as a point cloud) and outputs the actions, and eventually the force, to complete Push-T; then the same
machinery for lift / scoop / pour steps of the coffee task.  No arm in these experiments: the pusher is a
point that mimics the closed gripper tip (`pusht/sim.py`), so results are about geometry, perception and
physics, not about the FR3.

| Stage | What | Where it runs | Status |
| --- | --- | --- | --- |
| 1 | Scripted teacher in the twin, from exact state | Mac / nt-box, CPU | **done**: 20/20 (seeds 100-119), 8-15 pushes, 18-33 s |
| 2 | Tracked twin: policies read a tracker, not the simulator | sim: Mac; real: nt-box | sim side built (`tracker.py`, shadow/takeover in `student.evaluate --shadow teacher`); real tracker (FoundationPose on the ZED/D405) is station work |
| 3 | Point-cloud diffusion student on teacher episodes | Mac (MPS/CPU) or nt-box | built (`collect.py`, `student.py`); 11/20 alone at 60 s, 15/20 at 90 s, 17/20 with teacher takeover (results below) |
| 4 | Force: twin's pusher force logged; comparison against the arm | sim: Mac; real: nt-box with a wrist sensor | logging + comparison tool built (`force.py`); 2339 pushes: median 0.77 N mean / 1.07 N peak; real trace pending |

## The pieces

- `real2sim/make_tblock.py`: the T as a watertight mesh (two boxes, manifold union) plus the goal outline,
  emitted like scan assets into `sim/assets/tblock`, `sim/assets/tgoal`. Classic 4:1 / 1:3 proportions,
  120 x 30 bar, 30 x 90 stem, 25 mm tall, 95 g, friction 0.7.
- `pusht/geometry.py`: footprint, outline with inward normals, deterministic surface point sampling of the
  mesh, pose error and footprint IoU.  Everything the controller and the student know about the shape.
- `pusht/sim.py`: the twin.  Pusher = cylinder r 10 mm on x/y/z slides, stiff position actuators; contact
  force from `cfrc_ext` and a tip force sensor. `get_ee_pose` / `move_ee` mirror the arm skill API so the
  same controller can later drive `SkillAPI` on the FR3. Top and side cameras, MP4 recording.
- `pusht/teacher.py`: greedy quasi-static pushing. Score every outline point by alignment of its inward
  normal with the desired translation and of its torque with the desired rotation (weights follow which error
  dominates), stand-off behind it, stroke <= 3.5 cm, re-plan from the measured pose.
- `pusht/collect.py`: teacher episodes at 10 Hz: block pose (tracked and true), pusher, force, and the block's
  point cloud placed with the tracked pose.  `--tracker noisy` collects what a real tracker would deliver.
- `pusht/student.py`: DP3-style policy. PointNet encoder over 256 points + pusher state, in the goal frame;
  MLP denoiser, DDPM 100 / DDIM 10; action = next 8 pusher positions (xy deltas + travel/push height bit),
  4 executed before re-planning. `evaluate` runs it closed loop; `--shadow teacher` is the Stage 2 loop:
  the teacher plans alongside and takes over one push when the student stalls.
- `pusht/force.py`: per-push force statistics from episodes; `compare` aligns a sim trace with a real
  `t,fx,fy,fz` CSV by push onset and reports peak/mean ratios and RMS difference (the identification signal).

## Design decisions

- **Pose, not pixels, between perception and control.** The teacher and student consume a pose (from a
  tracker) and the shape model; a tracked twin on the arm needs a pose estimator and nothing else changes.
- **Goal frame for the student.** Points and pusher are expressed relative to the goal pose so one policy
  covers any goal placement; randomising the start covers the rest.
- **Actions are future pusher positions**, like DP3 imitating EE poses, with a height bit so the policy can
  hop over the block as the teacher does. Execution is position control at 8 cm/s; force is read, not
  commanded, until Stage 4 adds a force/stiffness head.
- **The point cloud comes from the model placed at the tracked pose**, i.e. complete and noise-free geometry
  with pose noise, which is exactly what a mesh-based tracker gives. A depth-camera partial cloud is a
  different input and would need the real-side tracker first.
- **The denoiser predicts the clean action chunk (x0), not the noise.** Epsilon prediction never trained on
  this 24-dim target (R^2 < 0 against held-out samples at 4k and 12k steps, 0/20 closed loop); x0 prediction
  with the same network and schedule reaches R^2 0.5 and the numbers below. Direct regression on the same
  encoder reaches R^2 0.6, so the conditioning is fine and the gap to the teacher is the policy head and data.
- **Forces are small.** Pushing a 95 g block at 0.7 friction is 0.5-0.8 N; the FR3's O_F_ext_hat_K will
  not resolve that, so the real Stage 4 needs a wrist sensor or a heavier object (the plan said so and the
  twin now puts a number on it).

## Results (2026-12-12, Mac, 20 trials, seeds 1000-1019, ground-truth tracker unless noted)

| Student (demos) | 60 s limit | 90 s limit | shadow mode (60 s) | noisy tracker (90 s) |
| --- | --- | --- | --- | --- |
| 200 teacher episodes, 12k steps | 5/20 | - | 17/20, 89 takeovers | - |
| 1000 episodes, 20k steps | 8/20 | 15/20 | 15/20, 58 takeovers | - |
| 1000 + 500 recovery episodes (`--near-goal 1.0`), 20k steps | 11/20 | 15/20 | 17/20, 61 takeovers | 8/20 |
| same data, **1D U-Net denoiser** (`--arch unet`, 3.0 M), 20k steps | **15/20** | 16/20 | **20/20, 27 takeovers** | - |

Teacher: 200/200 and 1000/1000 on the same distribution in 18-33 s.  Training from scratch: the MLP (0.26 M)
takes 4-6 min on the Mac's MPS; the U-Net (3.0 M) 20 min on MPS and 288 s on nt-box's RTX 5060 (torch 2.15
cu132 installed in nt-box's `.venv` on 2026-12-12; episodes rsync'd to `data/pusht/` there).  The U-Net student
finishes successful trials in 35-55 s (MLP: 55-60 s); its failures are the block centred but turned ~160-167 deg
(bar on the wrong side), a different and rarer case than the MLP's 120-135 deg stalls.  Failures are mostly the block centred on the goal but rotated 115-135 deg,
which the student resolves slowly (hence 60 s vs 90 s); the five failures left at 90 s are not understood yet.
The noisy tracker (3 mm, 1 deg, 3 ticks latency, 5% dropout) costs a lot because the student saw only clean
poses.  Videos: `logs/pusht/teacher_top.mp4`, `student_top.mp4` (all 20 trials),
`student_seed10{02,12,00}_side_pc.mp4` (side camera + the policy's input point cloud).

### Towards a clean-pose rate near 100% (2026-12-12, afternoon; 100 trials each on nt-box, seeds 2000-2099, 60 s)

Measured properly (20 trials have +-10% noise), then one variable at a time.  All U-Nets, trained from scratch.

| Model | data | horizon | EMA | steps | alone | shadow (takeovers) |
| --- | --- | --- | --- | --- | --- | --- |
| A | base 1000 + recovery 500 | 8 | no | 20k | 74/100 | 96/100 (120) |
| B | + flipped 500 + DAgger set 1 (A's 120 takeovers) | 8 | no | 20k | 71/100 | 90/100 (168) |
| B-60k | same | 8 | no | 60k | OOM-killed (two trainers + evals on 14 GB RAM) | |
| **C** | same as B | **16** | **0.9995** | **40k** | **98/100**; fresh seeds 7000-7099: **92/100** | 96/100 (**23**) |
| C-control | same as B | 8 | 0.9995 | 40k | 89/100 | |
| C test-time | 20 DDIM steps / re-plan every 4 / both | 16 | | | 90 / 86 / 92 on fresh seeds (no gain) | |
| D-40k | + DAgger sets 2 (B, 168) and 3 (C, 23) | 16 | 0.9995 | 40k | 95/100; fresh 92/100 | |
| **D** | same | **16** | **0.9995** | **80k** | **99/100; fresh 97/100** | 98/100 (**7**) |
| **E** | + DAgger set 4 (D, 7) | **16** | **0.9995** | **160k** | **97/100; fresh 100/100; third set 100/100 = 297/300** | |

Findings: open-loop imitation of model A is as good on the unseen flipped starts (cos 0.77) as on its training
sets (0.79-0.87), so the failures were closed-loop (slow rotations, 47 s mean), not unseen states; DAgger data
and the flipped set alone did not move the number at 20k steps.  EMA weights + 40k steps did most of it (74 -> 89 at
horizon 8); doubling the action horizon (1.6 s, execute 0.8 s) adds a few points (92-98 depending on the seed
set) and cuts the teacher takeovers from 120 to 23 per 100 trials.  Training RAM: clouds are now built per batch from the tracked pose (`build_dataset_lazy`), so
several trainers fit beside the evals.  Tools: `scripts/pusht_eval_parallel.sh` (100 trials in ~3 min on 10
cores, `DAGGER_OUT=` for shadow recording), `student.eval --dagger-out/--json/--exec`, `student.train
--arch/--ema/--horizon`.

Training length is the lever that keeps paying (40k -> 80k -> 160k: 92 -> 97 -> 100 on fresh seeds); test-time
knobs do nothing.  **Clean-pose rate reached: model E, 297/300 (99%)**, 25 min to train on nt-box's RTX 5060;
checkpoint `data/pusht/student_unet_r6_h16_ema_160k_all/student.pt` (nt-box and Mac).  Recipe: U-Net denoiser,
x0 prediction, horizon 16 / execute 8, EMA 0.9995, 160k steps, batch 128, on 1000 base + 500 recovery + 500
flipped teacher episodes + four DAgger sets (318 teacher takeovers).  Failures that remain are stochastic (a
failing seed usually succeeds on a rerun with different sampler noise).
**Noisy tracker (3 mm, 1 deg, 3 ticks = 50 ms latency, 5% dropout), model E: 97/100** on the fresh seeds, the three
misses 3-5 cm position near-misses with yaw < 4 deg.  (A first reading of 22/100 was an evaluation bug: the
tracker was ticked once per policy decision instead of once per sim step, so 3 ticks of latency meant 2.4 s;
fixed in 7040664.)  Component diagnostic on E: jitter 3 mm / 1 deg alone 98/100, dropout 5% alone 99/100, so latency is the only
sensitivity.  **Model F** = E's recipe trained on the clean sets + the same three sets collected through the noisy
tracker (`data/pusht/noisy_*`, 2000 episodes) + all DAgger sets, 160k steps (26 min on nt-box):

| 100 trials, fresh seeds 7000-7099 | E (clean demos) | F (clean + noisy demos) |
| --- | --- | --- |
| clean pose | 100 | 99 |
| default noise (3 mm, 1 deg, 50 ms, 5% dropout) | 97 | 99 |
| 2x noise (6 mm, 2 deg, 100 ms, 10% dropout) | 84 | 91 |
| latency only, 0.5 s | 95 | 99 |

F is the Push-T policy to carry forward: `data/pusht/student_unet_r7_noisy_160k/student.pt` (nt-box).  What the real
estimator must deliver for this policy: within about 5 mm, 2 deg and 100 ms, which FoundationPose on the ZED can.

## Commands

```bash
.venv/bin/python -m pusht.sim --trials 5 --video logs/pusht/teacher_top.mp4        # Stage 1 + video
.venv/bin/python -m pusht.collect --episodes 200 --out data/pusht/teacher_gt         # demonstrations
.venv/bin/python -m pusht.student train --data data/pusht/teacher_gt --out data/pusht/student_gt --steps 12000
.venv/bin/python -m pusht.collect --episodes 500 --out data/pusht/teacher_recovery --seed 20000 --near-goal 1.0   # recovery starts
.venv/bin/python -m pusht.student train --data data/pusht/teacher_gt_1k,data/pusht/teacher_recovery --out data/pusht/student_unet_1k_rec --steps 20000 --arch unet   # best so far; 5 min on nt-box
.venv/bin/python -m pusht.student eval --ckpt data/pusht/student_gt/student.pt --trials 20 [--max-time 90] [--tracker noisy] [--shadow teacher] [--video ... --camera side --pointcloud]
.venv/bin/python -m pusht.force summary --data data/pusht/teacher_gt
.venv/bin/python -m pusht.force compare --sim data/pusht/teacher_gt/ep_00000.npz --real <t,fx,fy,fz.csv> --png logs/pusht/force.png
.venv/bin/python -m pytest -q tests/test_pusht.py
```
