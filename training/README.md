# Fine-tuning the VLAs on our teleop data

State on 2026-12-03: 13 successful cube episodes recorded on the ZED Mini wrist mount (`data/episodes/ep_20261203_*`,
all with the cube at one start position), converted twice:

| dataset | layout | for | state / action |
|---|---|---|---|
| `data/lerobot/cube_v1` | `openpi` | pi05-DROID (openpi) | 8 = joints + gripper / 8 = DROID joint velocity + gripper |
| `data/lerobot/cube_v1_gr00t` | `gr00t-droid` | GR00T-N1.7-DROID | 17 = eef_9d + gripper + joints / same, absolute targets |

Both: LeRobot v2.1, 15 Hz, idle trimmed, 4550 frames, two mpeg4 videos per episode (`exterior_image_1_left` =
shoulder ZED 2i, `wrist_image_left` = ZED Mini left eye), task text = the VLA prompt. Rebuild with
`scripts/episodes_to_lerobot.py ... --layout openpi|gr00t-droid --only-success --trim-idle --episode <dir> ...`.
`data/` is gitignored; the datasets travel with `upload_dataset.sh`.

## Recipes

**pi05: LoRA** (Ende's call), through openpi's own DROID path. `openpi/franka_cube_configs.py` adds two
`TrainConfig`s to openpi: `pi05_franka_cube_lora` (PaliGemma + action expert LoRA, `ema_decay=None`, 3000 steps at
batch 32, saves every 500) and `pi05_franka_cube_full` (no LoRA, needs the 80 GB card). Both start from the
`pi05_droid` checkpoint and reuse its DROID norm stats (`AssetsConfig(asset_id="droid")`), since our actions are
already in DROID's normalised joint-velocity space. Data pipeline = `DroidInputs`/`DroidOutputs` with a repack of our
column names (`observation.images.*`, `observation.joint_position`, `observation.gripper_position`, `action`).
Installed by `openpi/install_config.py` (idempotent append to `config.py`).

**GR00T: no LoRA exists** in Isaac-GR00T. Its standard fine-tune (`launch_finetune.py`) trains the projector
(state/action encoders + decoder) and the diffusion action head and keeps the LLM and the vision encoder frozen,
which is the light option anyway. We fine-tune `nvidia/GR00T-N1.7-DROID` under its own embodiment tag
`OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT`, so the dataset must present DROID's 17-D state/action with `eef_9d` =
flange xyz + the first two rows of the rotation matrix in NVIDIA's DROID frame (see the converter docstring for the
exact chain: our O_T_EE minus the Hand's F_T_EE, DROID's `as_euler("xyz")`, GR00T's `compute_eef_9d`). The
processor turns the absolute eef/joint targets into relative ones. Two assumptions to keep in mind if GR00T
under-performs: DROID's Polymetis EE link is the flange, and DROID's euler convention is scipy's lowercase "xyz".

## The GPU session (A100 40 GB, us-east-1, filesystem `franka-pour-over` attached)

Do not start the instance before step 1 is done; it bills from boot. Budget 4-5 h.

1. **From nt-box** (no GPU needed): datasets and these scripts to the filesystem
   ```
   training/upload_dataset.sh lambda ubuntu@<ip> data/lerobot/cube_v1
   training/upload_dataset.sh lambda ubuntu@<ip> data/lerobot/cube_v1_gr00t
   rsync -az training/ ubuntu@<ip>:franka-pour-over/franka-stack-training/
   ```
   Optional mirror on the Hub: `training/upload_dataset.sh hf <user>/franka_cube_v1 data/lerobot/cube_v1` (private;
   needs `HF_TOKEN=hf_...` in `.env`).
2. **On the box**: venvs on the instance disk as before (`serve_pi05.sh` / `serve_groot.sh` recipes in the filesystem
   README; GR00T needs `git lfs pull` before `uv sync`, and the gated Cosmos backbone needs `huggingface-cli login`).
   Then `bash ~/franka-pour-over/franka-stack-training/lambda_setup.sh` (dataset symlink for openpi, config install;
   `TRANSCODE=1` re-encodes the videos to H.264 if a loader refuses mpeg4).
3. **Validate before training** (minutes): in the openpi venv
   `uv run python ~/franka-pour-over/franka-stack-training/validate_lerobot_dataset.py ~/franka-pour-over/datasets/cube_v1`
   and `uv run python -c "from openpi.training import config as c; print(c.get_config('pi05_franka_cube_lora').data)"`;
   in the GR00T venv `prepare_dataset.py` runs as part of `gr00t/finetune.sh` (stats + loader smoke test).
4. **Zero-shot baselines on the new mount** (Ende at the station, the usual tunnel): serve `pi05_droid`, 3 trials of
   the bench cube task; then GR00T-N1.7-DROID, 3 trials. ~1 h. These are the numbers the fine-tunes are compared with.
5. **pi05 LoRA**: `training/openpi/run_finetune.sh` (~1 h for 3000 steps; checkpoints every 500 under
   `openpi/checkpoints/pi05_franka_cube_lora/cube_v1_lora/`). The card is busy: GR00T waits.
6. **GR00T**: `training/gr00t/finetune.sh` (~1 h for 2000 steps, batch 16 x 2).
7. **Evaluate**: `training/openpi/serve_finetuned.sh` (port 8000, the bench's pi05 plugin unchanged), 5 trials at the
   trained cube position and 2-3 at new positions; then the GR00T inference service pointed at
   `checkpoints/gr00t_cube_v1/checkpoint-2000` with the same embodiment tag (serve_groot.sh with the model path
   swapped), same trials. Record in `notes/baselines_plan.md`.

Expectations with 13 episodes of one configuration: pi05 LoRA should reproduce the pick-and-place at that position;
generalisation to other positions is the open question and the reason the next recording batch moves the cube.
