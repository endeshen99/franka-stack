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

Config `pi05_droid_franka_cube_lora` (`openpi_franka_cube_config.py`, inserted by `install_openpi_config.py`):
upstream `pi05_droid_finetune` (pi05_droid weights, DROID norm stats reused, action_dim 32, horizon 16) with the
LoRA variants `gemma_2b_lora` / `gemma_300m_lora`, the matching freeze filter, no EMA, batch 32, cosine 1.25e-5 ->
1.25e-6 over 3000 steps (the schedule of the user's earlier `pi05_libero_lora_moka` run on ~10 trajectories),
checkpoints every 500. The installer also rewrites `LeRobotDROIDDataConfig`'s repack to our column names
(`observation.images.*`, `observation.joint_position`, `observation.gripper_position`, `action`) and drops the
unrecorded exterior camera 2, which `DroidInputs` never reads. LoRA pi05 fits in 24 GB per the openpi README.

```
FS=~/franka-pour-over ~/franka-pour-over/franka-stack-training/finetune_pi05.sh cube_v1_lora
```

The script first loads one sample through the full openpi pipeline (fails fast on a key mismatch), then trains and
prints the serve command: `serve_policy.py policy:checkpoint --policy.config=pi05_droid_franka_cube_lora
--policy.dir=checkpoints/pi05_droid_franka_cube_lora/<exp>/3000` (port 8000, same client plugin as pi05_droid).
Pick the checkpoint by rollouts, not by loss: 500 / 1000 / ... are all kept.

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

Stats (`gr00t/data/stats.py`) run first; 3000 steps, checkpoints every 500 under `$FS/checkpoints/gr00t/<exp>/`.
Serve with the filesystem's `serve_groot.sh` pointed at a `checkpoint-NNNN` directory (same ZMQ port 5555, same
`gr00t_droid` plugin on nt-box).

## 5. Evaluate (from nt-box, robot run by Ende at the E-stop)

Tunnel as before (`ssh -f -N -L 8000:127.0.0.1:8000 -L 5555:127.0.0.1:5555 ubuntu@<ip>`), then the bench's VLA
plugins against the real robot: zero-shot pi05_droid and GR00T-N1.7-DROID first (new mount, 10 trials each), then
each fine-tune; cube at the training spot for the first set, then displaced 5-10 cm to see whether 13 episodes at
one position generalise at all (expectation: not much; the next recording batch should vary the cube position).

## Known gaps

- The GR00T flag spelling (hyphen vs underscore) follows the N1.7 docs; `--help` settles it if tyro rejects one.
- Whether GR00T's trainer tolerates `codebase_version` v2.1 metadata is undocumented (its docs say "LeRobot v2");
  the layout is the v2.0 one plus `episodes_stats.jsonl`, which it ignores.
- No HF token on nt-box yet: the Hub upload is optional; rsync is the primary path.
