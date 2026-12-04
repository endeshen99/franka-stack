#!/usr/bin/env bash
# Fine-tune GR00T-N1.7-DROID on cube_v1_gr00t (Lambda A100; GR00T N1.7 has no LoRA path: the projector and the
# diffusion head train, the Cosmos backbone and the vision tower stay frozen; NVIDIA quotes ~35 GB for that, so on a
# 40 GB card the global batch is split by gradient accumulation).
#   training/finetune_gr00t.sh [exp_name]
# Prereqs: Isaac-GR00T checkout + venv from serve_groot.sh (git lfs pull before uv sync), HF_TOKEN with access to the
# gated nvidia/Cosmos-Reason2-2B (the base model loads it), dataset rsynced to $DATASETS/cube_v1_gr00t and transcoded
# to H.264 (torchcodec, GR00T's only video backend, documents H.264/HEVC/AV1 but not mp4v).
set -euo pipefail
FS=${FS:-$HOME/franka-pour-over}
GROOT=${GROOT:-$FS/Isaac-GR00T}
DATASETS=${DATASETS:-$FS/datasets}
DATASET=${DATASET:-cube_v1_gr00t}
EXP=${1:-${EXP:-cube_v1_$(date +%m%d)}}; [ $# -ge 1 ] && shift     # remaining args go to launch_finetune.py
TAG=oxe_droid_relative_eef_relative_joint          # the N1.7-DROID checkpoint's embodiment: eef_9d / gripper_position / joint_position
BASE=${BASE:-nvidia/GR00T-N1.7-DROID}
OUTROOT=${OUTROOT:-$FS/checkpoints/gr00t}; OUT=$OUTROOT/$EXP   # the launcher writes to <output-dir>/<experiment-name>
GBS=${GBS:-16}; ACC=${ACC:-2}                      # effective batch 32; 40 GB: try GBS=8 ACC=4 on OOM
STEPS=${STEPS:-3000}; SAVE=${SAVE:-500}                 # STEPS=20 SAVE=10 for a smoke test
LLM_FLAG=--no-tune-llm; [ -n "${TUNE_LLM:-}" ] && LLM_FLAG=--tune-llm   # TUNE_LLM=1: train the 1.7B language model too (GBS=8 ACC=4)
[ -f "$FS/env.sh" ] && source "$FS/env.sh"
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/venvs/groot}
[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ] || { echo "no venv at $UV_PROJECT_ENVIRONMENT; build it like serve_groot.sh (uv sync --python 3.12)"; exit 1; }
export HF_HOME=${HF_HOME:-$FS/cache/hf}
[ -n "${HF_TOKEN:-}" ] || [ -f "$HF_HOME/token" ] || { echo "no Hugging Face token: export HF_TOKEN or hf auth login (Cosmos-Reason2-2B is gated)"; exit 1; }
[ -f "$DATASETS/$DATASET/meta/modality.json" ] || { echo "dataset missing: $DATASETS/$DATASET"; exit 1; }
grep -q '"video.codec": "h264"' "$DATASETS/$DATASET/meta/info.json" || { echo "videos are not H.264; run training/transcode_h264.py $DATASETS/$DATASET first"; exit 1; }

cd "$GROOT"
if [ ! -f gr00t/experiment/launch_finetune.py ]; then
  echo "this checkout has no gr00t/experiment/launch_finetune.py (N1.7 entry point); git pull, then git lfs pull && uv sync"; exit 1
fi
HERE=$(cd "$(dirname "$0")" && pwd)
echo "=== dataset stats + loader smoke test (training/gr00t/prepare_dataset.py)"
uv run python "$HERE/gr00t/prepare_dataset.py" "$DATASETS/$DATASET"
echo "=== fine-tune -> $OUT (flags: tyro; run 'uv run python gr00t/experiment/launch_finetune.py --help' if a name is rejected)"
mkdir -p "$OUT"
uv run python gr00t/experiment/launch_finetune.py \
  --base-model-path "$BASE" \
  --dataset-path "$DATASETS/$DATASET" \
  --embodiment-tag "$TAG" \
  --output-dir "$OUTROOT" --experiment-name "$EXP" \
  --global-batch-size "$GBS" --gradient-accumulation-steps "$ACC" \
  --max-steps "$STEPS" --save-steps "$SAVE" --save-total-limit 6 \
  --learning-rate 1e-4 --warmup-ratio 0.05 --weight-decay 1e-5 \
  --num-gpus 1 --dataloader-num-workers 4 \
  --tune-projector --tune-diffusion-model "$LLM_FLAG" --no-tune-visual "$@" \
  2>&1 | tee "$OUT/train.log"
echo "=== done. serve the last checkpoint with serve_groot.sh pointed at: $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1)"
