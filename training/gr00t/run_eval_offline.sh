#!/usr/bin/env bash
# Open-loop replay of a GR00T checkpoint on recorded episodes (NVIDIA's gr00t/eval/open_loop_eval.py, in-process):
#   training/gr00t/run_eval_offline.sh <checkpoint-dir> <dataset-dir> [--traj-ids 0 6 12 --steps 150 --execution-horizon 8]
# Prints the unnormalised action MSE/MAE per trajectory (all 17 dims: eef_9d in m / rot6d, gripper, joints in rad), so
# it compares GR00T checkpoints with each other, not with the pi05 numbers.
set -euo pipefail
ckpt=$1; ds=$2; shift 2
FS=${FS:-$HOME/franka-pour-over}
[ -f "$FS/env.sh" ] && source "$FS/env.sh"
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/groot}
cd "$FS/Isaac-GR00T"
out=${OUT:-$HOME/gr00t_eval/$(basename "$(dirname "$ckpt")")_$(basename "$ckpt")}; mkdir -p "$out"
exec uv run python gr00t/eval/open_loop_eval.py --model-path "$ckpt" --dataset-path "$ds" \
  --embodiment-tag oxe_droid_relative_eef_relative_joint --save-plot-path "$out/traj.jpeg" "$@"
