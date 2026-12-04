#!/usr/bin/env bash
# Open-loop replay metric for a checkpoint step (see eval_offline.py). Runs on CPU when the GPU is busy training.
#   training/openpi/run_eval_offline.sh <step> [extra eval_offline.py args, e.g. --episodes 0,6,12 --cpu]
set -euo pipefail
step=$1; shift
FS=${FS:-$HOME/franka-pour-over}
[ -f "$FS/env.sh" ] && source "$FS/env.sh"
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/openpi} GIT_LFS_SKIP_SMUDGE=1 HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-$FS/lerobot_home}
unset LEROBOT_HOME
config=${CONFIG:-pi05_franka_cube_lora}; exp=${EXP:-cube_v1_lora}
cd "$FS/openpi"
ckpt=${CKPT:-checkpoints/$config/$exp/$step}            # CKPT=<dir> for a checkpoint outside the exp tree (e.g. the zero-shot base)
exec uv run python "$(dirname "$(readlink -f "$0")")/eval_offline.py" --config "$config" --ckpt "$ckpt" "$@"
