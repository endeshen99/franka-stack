#!/usr/bin/env bash
# LoRA fine-tune of pi05-DROID on cube_v1, on the Lambda box (A100 40/80 GB) with the franka-pour-over filesystem.
#   training/finetune_pi05.sh [exp_name]            (defaults: see the variables; override with env vars)
# Prereqs on the box: the openpi checkout + venv as set up by serve_pi05.sh (venv on instance disk, not NFS), the
# dataset rsynced to $DATASETS/cube_v1 (training/upload_dataset.sh lambda ...) and transcoded to H.264
# (training/transcode_h264.py). Steps: install the TrainConfig, expose the dataset under HF_LEROBOT_HOME as
# local/franka_cube_v1, train 3000 steps (checkpoints every 500 under $OPENPI/checkpoints/<config>/<exp>/).
set -euo pipefail
FS=${FS:-$HOME/franka-pour-over}                 # persistent filesystem
OPENPI=${OPENPI:-$FS/openpi}                     # checkout (upstream main or endeshen99/openpi main both work)
DATASETS=${DATASETS:-$FS/datasets}
DATASET=${DATASET:-cube_v1}
EXP=${1:-${EXP:-cube_v1_lora_$(date +%m%d)}}
CONFIG=pi05_droid_franka_cube_lora
HERE=$(cd "$(dirname "$0")" && pwd)

export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$FS/cache/openpi}     # pi05_droid params + DROID norm stats already cached here
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-$FS/lerobot}             # openpi's lerobot pin resolves repo_id under this root
mkdir -p "$HF_LEROBOT_HOME/local"
ln -sfn "$DATASETS/$DATASET" "$HF_LEROBOT_HOME/local/franka_cube_v1"
[ -f "$HF_LEROBOT_HOME/local/franka_cube_v1/meta/info.json" ] || { echo "dataset missing: $DATASETS/$DATASET"; exit 1; }
grep -q '"video.codec": "h264"' "$DATASETS/$DATASET/meta/info.json" || echo "WARNING: videos are not H.264 yet (python $HERE/transcode_h264.py $DATASETS/$DATASET)"

python3 "$HERE/install_openpi_config.py" "$OPENPI"
cd "$OPENPI"
# sanity: the config resolves and the dataset loads one batch worth of samples (no GPU work)
uv run python - <<'PY'
import openpi.training.config as c, openpi.training.data_loader as dl
cfg = c.get_config("pi05_droid_franka_cube_lora")
ds = dl.create_torch_dataset(cfg.data.create(cfg.assets_dirs, cfg.model), cfg.model.action_horizon, cfg.model)
x = ds[0]; print("dataset ok:", len(ds), "frames; keys:", sorted(k for k in x if not k.startswith("observation.images")))
PY
echo "=== training $CONFIG / $EXP (log: $OPENPI/checkpoints/$CONFIG/$EXP/train.log)"
mkdir -p "checkpoints/$CONFIG/$EXP"
XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9} \
  uv run scripts/train.py "$CONFIG" --exp-name="$EXP" --overwrite 2>&1 | tee "checkpoints/$CONFIG/$EXP/train.log"
echo "=== done. serve with:"
echo "  cd $OPENPI && uv run scripts/serve_policy.py --port 8000 policy:checkpoint --policy.config=$CONFIG --policy.dir=checkpoints/$CONFIG/$EXP/3000"
