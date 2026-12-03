#!/usr/bin/env bash
# GR00T-N1.7-DROID fine-tune on our cube data (Isaac-GR00T has no LoRA: the default tunes the projector + the diffusion
# action head and keeps the Qwen/Cosmos backbone and the vision encoder frozen; NVIDIA quotes ~35 GB peak at
# global batch 32, so on the 40 GB A100 we run batch 16 x 2 accumulation).
#   training/gr00t/finetune.sh [dataset=~/franka-pour-over/datasets/cube_v1_gr00t] [out=~/franka-pour-over/checkpoints/gr00t_cube_v1]
set -euo pipefail
ds=${1:-$HOME/franka-pour-over/datasets/cube_v1_gr00t}; out=${2:-$HOME/franka-pour-over/checkpoints/gr00t_cube_v1}
export GR00T=${GR00T:-$HOME/franka-pour-over/Isaac-GR00T}
export HF_HOME=${HF_HOME:-$HOME/franka-pour-over/cache/hf}        # GR00T-N1.7-DROID + the gated Cosmos-Reason2-2B backbone live here
cd "$GR00T"
uv run python "$(dirname "$0")/prepare_dataset.py" "$ds"
CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-N1.7-DROID \
    --dataset-path "$ds" \
    --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT \
    --num-gpus 1 \
    --output-dir "$out" \
    --max-steps 2000 --save-steps 500 --save-total-limit 3 \
    --global-batch-size 16 --gradient-accumulation-steps 2 \
    --learning-rate 1e-4 --warmup-ratio 0.05 \
    --dataloader-num-workers 4 2>&1 | tee "$out.log"
echo "checkpoints under $out (serve: the inference service with --model-path $out/checkpoint-<step> and the same embodiment tag)"
