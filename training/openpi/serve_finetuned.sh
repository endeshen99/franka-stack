#!/usr/bin/env bash
# Serve a fine-tuned pi05 checkpoint on port 8000 (the bench's pi05 plugin talks to it through the usual tunnel).
# Default: serve_jpeg.py (accepts JPEG images from the bench's openpi_jpeg policy; raw images still work).
#   training/openpi/serve_finetuned.sh [config=pi05_franka_cube_lora] [exp=cube_v1_lora] [step=2999]
set -euo pipefail
config=${1:-pi05_franka_cube_lora}; exp=${2:-cube_v1_lora}; step=${3:-}
export OPENPI=${OPENPI:-$HOME/franka-pour-over/openpi}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$HOME/franka-pour-over/cache/openpi}
[ -f "$HOME/franka-pour-over/env.sh" ] && source "$HOME/franka-pour-over/env.sh"
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/openpi} GIT_LFS_SKIP_SMUDGE=1   # venv on the instance disk, like serve_pi05.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.40}
cd "$OPENPI"
dir="checkpoints/$config/$exp"
[ -n "$step" ] || step=$(ls "$dir" | grep -E '^[0-9]+$' | sort -n | tail -1)
echo "serving $dir/$step"
if [ "${JPEG:-1}" = 1 ]; then      # JPEG=0: openpi's stock server (raw images only)
  uv run python "$(dirname "$(readlink -f "$0")")/serve_jpeg.py" --config "$config" --dir "$dir/$step" --port "${PORT:-8000}"
else
  uv run scripts/serve_policy.py --env DROID policy:checkpoint --policy.config="$config" --policy.dir="$dir/$step"
fi
