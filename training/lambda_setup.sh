#!/usr/bin/env bash
# One-time per instance, after the datasets were rsynced with training/upload_dataset.sh lambda ...:
#   bash ~/franka-pour-over/franka-stack-training/lambda_setup.sh
# - exposes the openpi-layout dataset under $LEROBOT_HOME/ende/franka_cube_v1 (openpi loads LeRobot datasets by repo id)
# - installs the franka-stack TrainConfigs into the openpi checkout
# - optional: transcodes the mpeg4 videos to H.264 if ffmpeg is present (both loaders decode mpeg4 through ffmpeg;
#   H.264 is the format they are tested with) - set TRANSCODE=1
set -euo pipefail
FS=${FS:-$HOME/franka-pour-over}
export LEROBOT_HOME=${LEROBOT_HOME:-$FS/lerobot_home}
mkdir -p "$LEROBOT_HOME/ende"
ln -sfn "$FS/datasets/cube_v1" "$LEROBOT_HOME/ende/franka_cube_v1"
echo "LEROBOT_HOME=$LEROBOT_HOME -> $(readlink -f $LEROBOT_HOME/ende/franka_cube_v1)"
python3 "$(dirname "$0")/openpi/install_config.py" "$FS/openpi"
if [ "${TRANSCODE:-0}" = 1 ] && command -v ffmpeg >/dev/null; then
  for ds in "$FS/datasets/cube_v1" "$FS/datasets/cube_v1_gr00t"; do
    find "$ds/videos" -name '*.mp4' | while read -r f; do
      ffmpeg -y -loglevel error -i "$f" -c:v libx264 -pix_fmt yuv420p -g 2 -crf 18 "$f.h264.mp4" && mv "$f.h264.mp4" "$f"
    done
    python3 - "$ds" <<'PY'
import json, sys; p = sys.argv[1] + "/meta/info.json"; info = json.load(open(p))
for k, v in info["features"].items():
    if v["dtype"] == "video": v["info"]["video.codec"] = "h264"
json.dump(info, open(p, "w"), indent=1); print("codec -> h264 in", p)
PY
  done
fi
echo "next: training/openpi/run_finetune.sh  |  training/gr00t/finetune.sh"
