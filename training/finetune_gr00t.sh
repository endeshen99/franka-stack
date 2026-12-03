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
EXP=${1:-${EXP:-cube_v1_$(date +%m%d)}}
TAG=oxe_droid_relative_eef_relative_joint          # the N1.7-DROID checkpoint's embodiment: eef_9d / gripper_position / joint_position
BASE=${BASE:-nvidia/GR00T-N1.7-DROID}
OUT=${OUT:-$FS/checkpoints/gr00t/$EXP}
GBS=${GBS:-16}; ACC=${ACC:-2}                      # effective batch 32; 40 GB: try GBS=8 ACC=4 on OOM
STEPS=${STEPS:-3000}
export HF_HOME=${HF_HOME:-$FS/cache/hf}
: "${HF_TOKEN:?set HF_TOKEN (Cosmos-Reason2-2B is gated)}"
[ -f "$DATASETS/$DATASET/meta/modality.json" ] || { echo "dataset missing: $DATASETS/$DATASET"; exit 1; }
grep -q '"video.codec": "h264"' "$DATASETS/$DATASET/meta/info.json" || { echo "videos are not H.264; run training/transcode_h264.py $DATASETS/$DATASET first"; exit 1; }

cd "$GROOT"
if [ ! -f gr00t/experiment/launch_finetune.py ]; then
  echo "this checkout has no gr00t/experiment/launch_finetune.py (N1.7 entry point); git pull, then git lfs pull && uv sync"; exit 1
fi
echo "=== dataset stats (meta/stats.json, meta/relative_stats.json)"
uv run python gr00t/data/stats.py --dataset-path "$DATASETS/$DATASET" --embodiment-tag "$TAG"
echo "=== fine-tune -> $OUT (flags: tyro; run 'uv run python gr00t/experiment/launch_finetune.py --help' if a name is rejected)"
mkdir -p "$OUT"
uv run python gr00t/experiment/launch_finetune.py \
  --base-model-path "$BASE" \
  --dataset-path "$DATASETS/$DATASET" \
  --embodiment-tag "$TAG" \
  --output-dir "$OUT" --experiment-name "$EXP" \
  --global-batch-size "$GBS" --gradient-accumulation-steps "$ACC" \
  --max-steps "$STEPS" --save-steps 500 --save-total-limit 6 \
  --learning-rate 1e-4 --warmup-ratio 0.05 --weight-decay 1e-5 \
  --num-gpus 1 --dataloader-num-workers 4 \
  --tune-projector --tune-diffusion-model --no-tune-llm --no-tune-visual \
  2>&1 | tee "$OUT/train.log"
echo "=== done. serve the last checkpoint with serve_groot.sh pointed at: $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1)"
