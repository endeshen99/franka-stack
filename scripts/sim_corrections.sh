#!/bin/bash
# Unattended sim correction data: the served policy runs the cube task in the simulator with the scripted expert
# correcting it (robot_server --takeover script); every trial is recorded with the expert's frames labelled, and the
# correction segments are converted into a LeRobot dataset at the end.
#
#   scripts/sim_corrections.sh N [OUT_DIR] [POLICY_PORT]      e.g. scripts/sim_corrections.sh 100 data/sim_corr_r1 8000
#
# Needs the policy server tunnelled to 127.0.0.1:POLICY_PORT (F on 8000). Takes ~N x 100 s. Leaves the dataset in
# OUT_DIR/lerobot (correction frames only, 15 Hz) and the episodes in OUT_DIR/episodes.
set -euo pipefail
N=${1:?number of trials}
OUT=${2:-data/sim_corrections}
PORT=${3:-8000}
cd "$(dirname "$0")/.."
mkdir -p "$OUT" logs/bench/sim_corrections
if ss -tln | grep -q ":7447 "; then echo "port 7447 is taken: another robot server is running" >&2; exit 1; fi
MUJOCO_GL=egl .venv/bin/python scripts/robot_server.py --backend sim --record "$OUT/episodes" --record-hz 15 --takeover script > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until grep -q "ready on" "$OUT/server.log"; do sleep 1; if ! kill -0 $SERVER 2>/dev/null; then echo "server died:"; tail -5 "$OUT/server.log"; exit 1; fi; done
sleep 5
.venv312/bin/inspect-robots run --task cube_pick -T trials="$N" -T scorer=auto -T jitter_m=0.02 \
  --policy openpi -P port="$PORT" -P replan_interval=4 --embodiment franka_joint -E backend=sim -E attended=false \
  -E record=simcorr -E camera_names=exterior_cam,wrist_cam -E wrist_size=640x360 -E wall_seconds=160 \
  --no-prompt --log-dir logs/bench/sim_corrections 2>&1 | grep -E "placed|outcome|log:|Error|Traceback" || true
kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true
echo "expert summary:"; grep -c "correction .* ok" "$OUT/server.log" | sed 's/^/  ok: /'; grep -c "FAILED" "$OUT/server.log" | sed 's/^/  failed: /'
.venv312/bin/python scripts/episodes_to_lerobot.py "$OUT/episodes" --out "$OUT/lerobot" --fps 15 --frames human 2>&1 | grep -v libEGL | tail -3
