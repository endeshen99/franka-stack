# Fine-tuning pi05-DROID and GR00T-N1.7-DROID on the cube pick-and-place (runbook)

Data: 13 teleop episodes of 2026-12-03 (ZED Mini wrist camera on the rev-5 bracket, ZED 2i shoulder, cube always at
the same spot, task "Pick up the small orange cube and place it on the black tape mark."), converted by
`scripts/episodes_to_lerobot.py` into two LeRobot v2.1 datasets, 15 Hz, idle-trimmed, 4550 frames, ~62 MB each:

| dataset | layout | state / action | for |
|---|---|---|---|
| `data/lerobot/cube_v1` | openpi | joints+gripper [8] / DROID joint velocity+gripper [8] | pi05-DROID (`DroidInputs`) |
| `data/lerobot/cube_v1_gr00t` | gr00t-droid | eef_9d+gripper+joints [17] / same, next frame [17] | GR00T-N1.7-DROID (`oxe_droid_relative_eef_relative_joint`) |

Both carry the same videos (`observation.images.exterior_image_1_left`, `observation.images.wrist_image_left`,
640x360, mp4v from nt-box's OpenCV) and every extra column (joint/cartesian/f_ext variants).

Everything below runs on the Lambda box; nothing here needs the robot. Rent the A100 (80 GB if Virginia has one,
40 GB works with the batch split in `finetune_gr00t.sh`) with the `franka-pour-over` filesystem attached. Budget:
~3-4 h including both trainings. Do steps 1-3 before the card is busy, zero-shot baselines on the real robot
(`bench/`, same mount as the data) can run from an A10 any time and do not need to wait for this.

## 1. Ship the data (from nt-box)

```
training/upload_dataset.sh lambda ubuntu@<ip> data/lerobot/cube_v1
training/upload_dataset.sh lambda ubuntu@<ip> data/lerobot/cube_v1_gr00t
rsync -az training/ ubuntu@<ip>:franka-pour-over/franka-stack-training/      # these scripts
# optional, needs HF_TOKEN in .env:  training/upload_dataset.sh hf <user>/franka_cube_v1 data/lerobot/cube_v1
```

## 2. On the box: transcode and validate

```
sudo apt-get install -y ffmpeg                                # instance disk, not the filesystem
cd ~/franka-pour-over && T=franka-stack-training
python3 $T/transcode_h264.py datasets/cube_v1 && python3 $T/transcode_h264.py datasets/cube_v1_gr00t
# load through openpi's lerobot (decodes 50 random samples, checks shapes / NaNs):
cd openpi && uv run python ~/franka-pour-over/$T/validate_lerobot_dataset.py ~/franka-pour-over/datasets/cube_v1 --repo-id local/franka_cube_v1
```

## 3. pi05-DROID, LoRA (`finetune_pi05.sh`)

`openpi/franka_cube_configs.py` (appended to openpi's `config.py` by `openpi/install_config.py`, idempotent) adds a
`FrankaCubeDataConfig` (the DROID transforms `DroidInputs` / `DroidOutputs` behind a repack of our column names
`observation.images.*`, `observation.joint_position`, `observation.gripper_position`, `action`; no exterior camera 2,
which `DroidInputs` never reads) and two TrainConfigs: `pi05_franka_cube_lora` (pi05_droid weights and DROID norm
stats reused, action_dim 32, horizon 15 as served, LoRA variants `gemma_2b_lora` / `gemma_300m_lora` with the
matching freeze filter, no EMA, batch 32, cosine 1.25e-5 -> 1.25e-6 over 3000 steps, the schedule of Ende's earlier
`pi05_libero_lora_moka` run on ~10 trajectories, checkpoints every 500) and `pi05_franka_cube_full` (no LoRA, needs
the 80 GB card). The dataset is reached as repo id `ende/franka_cube_v1` under `HF_LEROBOT_HOME` (symlink made by
the script). LoRA pi05 fits in 24 GB per the openpi README.

```
FS=~/franka-pour-over ~/franka-pour-over/franka-stack-training/finetune_pi05.sh cube_v1_lora
```

The script first loads one sample through the full openpi pipeline (fails fast on a key mismatch), then trains.
Serve a checkpoint with `openpi/serve_finetuned.sh pi05_franka_cube_lora <exp> [step]` (port 8000, same client
plugin as pi05_droid). Pick the checkpoint by rollouts, not by loss: 500 / 1000 / ... are all kept.

## 4. GR00T-N1.7-DROID (`finetune_gr00t.sh`)

N1.7's `launch_finetune.py` has no LoRA; the default tunes the projector + diffusion head with the backbone frozen
(~35 GB at the quick-start batch of 32, so the script uses global batch 16 x 2 accumulation; `GBS=8 ACC=4` on OOM).
Same embodiment tag as the checkpoint, so the DROID normalisation and the relative eef/joint action handling are
the checkpoint's own; our `eef_9d` follows NVIDIA's DROID derivation (flange pose, euler round trip, rotation
correction) so the numbers are in the same convention. `HF_TOKEN` must see the gated `nvidia/Cosmos-Reason2-2B`.

```
export HF_TOKEN=hf_...
FS=~/franka-pour-over ~/franka-pour-over/franka-stack-training/finetune_gr00t.sh cube_v1
```

`gr00t/prepare_dataset.py` runs first: GR00T's own stats generators (`meta/stats.json`, `meta/relative_stats.json`)
and a loader smoke test under the DROID embodiment config, so a layout mistake shows before training. Then 3000
steps, checkpoints every 500 under `$FS/checkpoints/gr00t/<exp>/`. Two assumptions behind our `eef_9d` to question
first if GR00T under-performs: DROID's Polymetis EE link is the flange, and DROID's euler convention is scipy's
lowercase "xyz".
Serve with the filesystem's `serve_groot.sh` pointed at a `checkpoint-NNNN` directory (same ZMQ port 5555, same
`gr00t_droid` plugin on nt-box).

## 5. Evaluate (from nt-box, robot run by Ende at the E-stop)

Tunnel as before (`ssh -f -N -L 8000:127.0.0.1:8000 -L 5555:127.0.0.1:5555 ubuntu@<ip>`), then the bench's VLA
plugins against the real robot: zero-shot pi05_droid and GR00T-N1.7-DROID first (new mount, 10 trials each), then
each fine-tune; cube at the training spot for the first set, then displaced 5-10 cm to see whether 13 episodes at
one position generalise at all (expectation: not much; the next recording batch should vary the cube position).

## 6. Offline replay metric and the experiment variants

The training loss says little about the fit (pi05's flow-matching loss reached 0.004 while the sampled chunks were
still worse than predicting no motion). `training/openpi/eval_offline.py` samples a chunk on recorded frames and
compares it with the recorded actions: the joint displacement after the executed steps (8 at 15 Hz, 3 at 5 Hz), its
direction, and the gripper. `training/openpi/run_eval_offline.sh <step> [args]` wraps it (`CONFIG=`, `EXP=`, `CKPT=`
for a checkpoint outside the exp tree such as the zero-shot base). GR00T checkpoints go through NVIDIA's
`open_loop_eval.py` via `training/gr00t/run_eval_offline.sh <checkpoint-dir> <dataset-dir>` (MSE/MAE over the 17-D
action; comparable between GR00T runs only).

Dataset variants (all from the same 13 episodes, `scripts/episodes_to_lerobot.py ... --episode <dir>` x13):

| dataset | flags | for |
|---|---|---|
| `cube_v1` | `--fps 15 --trim-idle --only-success` | baseline, D |
| `cube_v1_5hz` | `--fps 5 ...` | B (velocities 3x larger, DROID units still) |
| `cube_v1_abs` | `--fps 15 --action joint_position ...` | C (absolute targets; own norm stats, `NORM_STATS=1`) |
| `cube_v1_gr00t` / `cube_v1_gr00t_5hz` | `--layout gr00t-droid [--fps 5]` | A1/A3, A2 |
| `cube_v1_phases` | `--windows data/phases/cube_v1.json` (+ the cube_v1 flags) | H: the 13 whole episodes (indices 0-12, same frames as cube_v1) plus goal-labelled phase windows |

pi05 configs (`training/openpi/franka_cube_configs.py`): `pi05_franka_cube_{lora,d,5hz,5hz_d,abs,abs_d}`. The `_d`
recipe freezes the image encoder, keeps LoRA on the LLM and trains the action expert in full (openpi's LoRA default
trains the image encoder in full and LoRA elsewhere). Serving an `abs` checkpoint needs the bench adapter told the
actions are positions (`-P actions_are_velocity=false`); a 5 Hz checkpoint needs the control rate and scale changed
on the bench side (not done yet).

`training/overnight_queue.sh` runs A1, D, B, C, A2 back to back in tmux, evaluates each, and serves the best pi05;
`~/queue/summary.txt` and `~/queue/results.tsv` on the box hold the outcome.

### Phase windows (H, 2026-12-04)

`scripts/segment_phases.py data/episodes --episodes-from data/lerobot/cube_v1 --out data/phases/cube_v1.json` cuts each
demo into five goal phases from the gripper and the hand position alone (reach = until the hand is over the cube,
grasp = until it lifts off, carry = until it is over the mark, place = until the gripper opens, retreat); the cut table
is reviewable in `data/phases/cube_v1.md`. The converter's `--windows` then emits, after the whole episodes, one dataset
episode per window: every window ends at its phase's goal event and starts at the phase boundary or 0.5 s steps
earlier, up to 2 s back into the previous phase, under the phase's prompt ("Grasp the small orange cube." ...). The
label describes what the window achieves, so an early start is still correct, and the frames just before each
boundary, where the policy hesitates on the arm, are the most repeated. H = F's recipe (`pi05_franka_cube_h`) on this
set. Scoring: `run_eval_offline.sh <step> --episodes 0,6,12` is the same frames F and G were scored on (task prompt);
the clean phase segments of those episodes (`window_offset_s == 0` in `meta/episodes.jsonl`) score the phase prompts.
The eval now also prints predicted / recorded displacement magnitude (1 = as decisive as the demo). Inference-time
sequencing of the phase prompts (state rules, a learned phase classifier, or the model's own subtask prediction as in
pi 0.5) is deferred until the fit says the conditioning helps.

## 7. Correction loop (takeover data)

None of the recipe variants beat the baseline on the 13 demos (replay error 1.03 deg at 2999 steps; D/B/C/E/F all
worse at 2000), so the next data is corrections, not more hyper-parameters. The loop, one round at a time:

1. Serve the current best checkpoint (`openpi/serve_finetuned.sh`), run trials on the arm with the server started
   `--record --takeover quest` (README "Takeover"), squeeze the grip when the policy drifts, recover onto the
   demonstrated path, correct forward, release. ~10 takeovers per round.
2. One conversion call builds the merged dataset: the 13 demos (converted whole: no takeover in them) plus every
   round's takeover episodes (human segments only):
   `scripts/episodes_to_lerobot.py data/episodes --out data/lerobot/cube_v2 --fps 15 --trim-idle --frames human
   --episode <demo dir> x13 --episode <round dir> ...` (no `--only-success`: takeover episodes carry no score). Keep two
   or three demos out for the replay metric. rsync to `$FS/datasets/`, transcode (section 2).
3. Train on the merged set (not the corrections alone: the policy forgets the clean behaviour), warm-started from the
   previous checkpoint: `FRANKA_CUBE_INIT=$FS/openpi/checkpoints/pi05_franka_cube_lora/cube_v1_lora/2999/params
   FRANKA_CUBE_DATASET=cube_v2 CONFIG=pi05_franka_cube_warm DATASET=cube_v2 ./finetune_pi05.sh cube_v2_r1` (1000 steps,
   50-step warmup, checkpoints every 250; the env variables are read when openpi's config module imports, so set them
   on the training command and on the eval / serve commands of that run). Replay-evaluate (section 6) on the held-out
   demos, then serve and go again.

Each round is ~25 min of training on the A100 for 500 steps, so with a separate serving box the round time is set
by the recording, not the GPU.

**Sim corrections (2026-12-04).** The policy fails the same way in the simulator as on the arm (hover over the cube,
no descent), so the loop also runs unattended: `scripts/sim_corrections.sh 100 data/sim_corr_r1 8000` (README
"Scripted corrections in the simulator") records 100 trials with the scripted expert correcting the served policy
and leaves `data/sim_corr_r1/lerobot` (correction frames only). Co-train, never replace: the sim images are a
different domain, the real demos stay in every run. The experiment that settles whether sim corrections transfer is
three warm starts from the same checkpoint, scored by the replay metric and three arm trials each:
real corrections + demos; sim corrections + demos; all three. Merge with `--episode` lists as above (the sim
episodes live under `data/sim_corr_r1/episodes`).

## Known gaps

- The GR00T flag spelling (hyphen vs underscore) follows the N1.7 docs; `--help` settles it if tyro rejects one.
- Whether GR00T's trainer tolerates `codebase_version` v2.1 metadata is undocumented (its docs say "LeRobot v2");
  the layout is the v2.0 one plus `episodes_stats.jsonl`, which it ignores.
- No HF token on nt-box yet: the Hub upload is optional; rsync is the primary path.
- The box already has a Hugging Face token in `$FS/cache/hf/token` (from the December 1 serving), which covers the gated backbone.
