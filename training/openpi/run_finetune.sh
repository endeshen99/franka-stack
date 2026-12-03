#!/usr/bin/env bash
# pi05 LoRA fine-tune on the training box (A100 40 GB is enough for the LoRA config).
#   training/openpi/run_finetune.sh [config=pi05_franka_cube_lora] [exp=cube_v1_lora]
# Expects: openpi checkout at $OPENPI (default ~/franka-pour-over/openpi) with its venv built (serve_pi05.sh recipe),
# the dataset at $LEROBOT_HOME/ende/franka_cube_v1 (training/lambda_setup.sh does the symlink), the config installed.
set -euo pipefail
config=${1:-pi05_franka_cube_lora}; exp=${2:-cube_v1_lora}
export OPENPI=${OPENPI:-$HOME/franka-pour-over/openpi}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$HOME/franka-pour-over/cache/openpi}    # pi05_droid params + assets cache
export LEROBOT_HOME=${LEROBOT_HOME:-$HOME/franka-pour-over/lerobot_home}             # openpi's pinned lerobot reads this
export HF_LEROBOT_HOME=$LEROBOT_HOME                                                  # newer lerobot reads this one
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
cd "$OPENPI"
mkdir -p checkpoints
# norm stats come from the pi05_droid assets (AssetsConfig in the config): no compute_norm_stats step
uv run scripts/train.py "$config" --exp-name "$exp" --overwrite 2>&1 | tee "checkpoints/${config}_${exp}.log"
echo "checkpoints: $OPENPI/checkpoints/$config/$exp/<step>/  (serve with training/openpi/serve_finetuned.sh)"
