#!/usr/bin/env bash
# LoRA fine-tune of pi05-DROID on cube_v1, on the Lambda box (A100 40/80 GB) with the franka-pour-over filesystem.
#   training/finetune_pi05.sh [exp_name]            (defaults: see the variables; override with env vars)
# Config: training/openpi/franka_cube_configs.py (installed by openpi/install_config.py). Prereqs on the box: the
# openpi checkout + venv as set up by serve_pi05.sh (venv on instance disk, not NFS), the
# dataset rsynced to $DATASETS/cube_v1 (training/upload_dataset.sh lambda ...) and transcoded to H.264
# (training/transcode_h264.py). Steps: install the TrainConfigs, expose the dataset under HF_LEROBOT_HOME as
# ende/franka_cube_v1, load one sample through the pipeline, train 3000 steps (checkpoints every 500 under $OPENPI/checkpoints/<config>/<exp>/).
set -euo pipefail
FS=${FS:-$HOME/franka-pour-over}                 # persistent filesystem
OPENPI=${OPENPI:-$FS/openpi}                     # checkout (upstream main or endeshen99/openpi main both work)
DATASETS=${DATASETS:-$FS/datasets}
DATASET=${DATASET:-cube_v1}
EXP=${1:-${EXP:-cube_v1_lora_$(date +%m%d)}}; [ $# -ge 1 ] && shift     # remaining args go to train.py (e.g. --num-train-steps=20)
CONFIG=${CONFIG:-pi05_franka_cube_lora}            # training/openpi/franka_cube_configs.py: pi05_franka_cube_{lora,d,5hz,5hz_d,abs,abs_d,full}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$FS/env.sh" ] && source "$FS/env.sh"                    # filesystem convention: caches on NFS, venv on the instance disk
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/openpi} GIT_LFS_SKIP_SMUDGE=1
[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ] || { echo "no venv at $UV_PROJECT_ENVIRONMENT; build it like serve_pi05.sh (uv sync)"; exit 1; }

export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$FS/cache/openpi}     # pi05_droid params + DROID norm stats already cached here
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-$FS/lerobot_home}        # openpi's lerobot pin resolves repo_id under this root
unset LEROBOT_HOME                                                 # the pinned lerobot raises if the deprecated name is set
mkdir -p "$HF_LEROBOT_HOME/ende"
ln -sfn "$DATASETS/$DATASET" "$HF_LEROBOT_HOME/ende/franka_$DATASET"  # repo_id "ende/franka_<dataset>" in the configs
[ -f "$HF_LEROBOT_HOME/ende/franka_$DATASET/meta/info.json" ] || { echo "dataset missing: $DATASETS/$DATASET"; exit 1; }
grep -q '"video.codec": "h264"' "$DATASETS/$DATASET/meta/info.json" || echo "WARNING: videos are not H.264 yet (python $HERE/transcode_h264.py $DATASETS/$DATASET)"

python3 "$HERE/openpi/install_config.py" "$OPENPI"
cd "$OPENPI"
# sanity: the config resolves and the dataset loads one batch worth of samples (no GPU work)
CONFIG=$CONFIG uv run python - <<'PY'
import os, openpi.training.config as c, openpi.training.data_loader as dl
cfg = c.get_config(os.environ["CONFIG"])
ds = dl.create_torch_dataset(cfg.data.create(cfg.assets_dirs, cfg.model), cfg.model.action_horizon, cfg.model)
x = ds[0]; print("dataset ok:", len(ds), "frames; keys:", sorted(k for k in x if not k.startswith("observation.images")))
PY
if [ -n "${NORM_STATS:-}" ]; then                 # configs with own norm stats (absolute joint targets): compute them once
  echo "=== norm stats for $CONFIG"; uv run scripts/compute_norm_stats.py --config-name "$CONFIG"
fi
mkdir -p checkpoints
LOG="checkpoints/${CONFIG}_${EXP}.log"           # PYTHONUNBUFFERED: the "Step N: loss=..." lines go to stdout through a pipe. NOT inside the checkpoint dir: --overwrite rmtree's it (an open file there breaks that on NFS)
MODE=--overwrite; [ -n "${RESUME:-}" ] && MODE=--resume     # RESUME=1: continue from the last checkpoint of this exp
echo "=== training $CONFIG / $EXP ($MODE; log: $OPENPI/$LOG)"
PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9} \
  uv run scripts/train.py "$CONFIG" --exp-name="$EXP" "$MODE" "$@" 2>&1 | tee -a "$LOG"
echo "=== done. serve with: $HERE/openpi/serve_finetuned.sh $CONFIG $EXP [step]"
