#!/usr/bin/env bash
# Ship a converted LeRobot dataset to the training box and/or the Hugging Face Hub.
#   training/upload_dataset.sh lambda ubuntu@<ip> data/lerobot/cube_v1        # rsync to ~/franka-pour-over/datasets/
#   training/upload_dataset.sh hf <user>/franka_cube_v1 data/lerobot/cube_v1  # private dataset repo (needs HF_TOKEN in .env)
set -euo pipefail
mode=$1; target=$2; src=${3:-data/lerobot/cube_v1}; name=$(basename "$src")
case "$mode" in
  lambda)
    ssh "$target" "mkdir -p franka-pour-over/datasets"
    rsync -az --info=progress2 "$src/" "$target:franka-pour-over/datasets/$name/"
    echo "on the box: $target:~/franka-pour-over/datasets/$name" ;;
  hf)
    set -a; source .env; set +a
    : "${HF_TOKEN:?put HF_TOKEN=hf_... in .env (a write token from https://huggingface.co/settings/tokens)}"
    .venv312/bin/hf repos create "$target" --type dataset --private 2>/dev/null || true
    .venv312/bin/hf upload "$target" "$src" . --repo-type dataset --commit-message "$name from nt-box $(date -I)"
    echo "https://huggingface.co/datasets/$target (private)" ;;
  *) echo "mode must be lambda or hf"; exit 2 ;;
esac
