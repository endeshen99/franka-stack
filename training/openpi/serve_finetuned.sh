#!/usr/bin/env bash
# Serve a fine-tuned pi05 checkpoint on port 8000 (the bench's pi05 plugin talks to it through the usual tunnel).
#   training/openpi/serve_finetuned.sh [config=pi05_franka_cube_lora] [exp=cube_v1_lora] [step=2999]
set -euo pipefail
config=${1:-pi05_franka_cube_lora}; exp=${2:-cube_v1_lora}; step=${3:-}
export OPENPI=${OPENPI:-$HOME/franka-pour-over/openpi}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$HOME/franka-pour-over/cache/openpi}
cd "$OPENPI"
dir="checkpoints/$config/$exp"
[ -n "$step" ] || step=$(ls "$dir" | grep -E '^[0-9]+$' | sort -n | tail -1)
echo "serving $dir/$step"
uv run scripts/serve_policy.py --env DROID policy:checkpoint --policy.config="$config" --policy.dir="$dir/$step"
