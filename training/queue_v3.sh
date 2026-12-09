#!/usr/bin/env bash
# 2026-12-09 night queue on the training box (A100 40 GB, filesystem franka-pour-over):
#   0  run 3 (own_g/1999, the best checkpoint so far) replayed on the 4 held-out demos of the new collection (cube_v3_eval)
#   1  pi05_franka_cube_v3        63 demos + corrections, clutch + still trimmed, 4000 steps; replay at 1000/2000/3000/3999
#   2  pi05_franka_cube_v3_marker 49 marker-spot demos + corrections, 3000 steps; replay at 1000/2000/2999
#   then: summary table and the line 'QUEUE DONE'. The instance is terminated by the 20-min check from nt-box once
#   everything is done (or by this script with TERMINATE=1 and both stages ok). Run:  tmux new -d -s queue ~/franka-pour-over/franka-stack-training/queue_v3.sh
# Prereqs: datasets cube_v3, cube_v3_marker, cube_v3_eval under $FS/datasets (transcoded to H.264), the openpi venv,
# ~/.lambda_api_key + ~/terminate.sh.
set -uo pipefail
T=${T:-$HOME/franka-pour-over/franka-stack-training}
FS=${FS:-$HOME/franka-pour-over}; source "$FS/env.sh"
Q=${Q:-$HOME/queue_v3}; mkdir -p "$Q"; S=$Q/summary.txt
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-$FS/lerobot_home}; mkdir -p "$HF_LEROBOT_HOME/ende"
for d in cube_v3 cube_v3_marker cube_v3_eval; do ln -sfn "$FS/datasets/$d" "$HF_LEROBOT_HOME/ende/franka_$d"; done
EVAL_ARGS=(--dataset cube_v3_eval --frames-per-episode 10)
log() { echo "=== $(date -u '+%m-%d %H:%M') $*" | tee -a "$S"; }
stage() {                                   # stage <name> <cmd...>: run, record ok/FAIL, never abort the queue
  local name=$1; shift; log "start $name"
  if "$@" > "$Q/$name.log" 2>&1; then log "end $name: ok"; return 0; else log "end $name: FAIL (see $Q/$name.log)"; return 1; fi
}
replay() {                                  # replay <config> <exp> <step>: held-out replay numbers -> summary + results.tsv
  local config=$1 exp=$2 step=$3; local f="$Q/eval_${exp}_$step.log"
  CONFIG=$config EXP=$exp "$T/openpi/run_eval_offline.sh" "$step" "${EVAL_ARGS[@]}" > "$f" 2>&1
  local d c m; d=$(grep -oE "displacement error mean [0-9.]+" "$f" | awk '{print $4}')
  c=$(grep -oE "direction cosine .* mean [+-][0-9.]+" "$f" | grep -oE "[+-][0-9.]+$")
  m=$(grep -oE "magnitude median [0-9.]+" "$f" | awk '{print $3}')
  log "replay $exp/$step on cube_v3_eval: displacement ${d:-FAIL} deg, direction ${c:-?}, magnitude ${m:-?}"
  grep -E "^  ep +[0-9]+:" "$f" | sed 's/^/      /' | tee -a "$S"
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$exp" "$config" "$step" "${d:-999}" "${c:-0}" "${m:-0}" >> "$Q/results.tsv"
}
log "queue start on $(hostname); GPU $(nvidia-smi --query-gpu=name --format=csv,noheader)"
printf "exp\tconfig\tstep\tdisp_deg\tcos\tmag\n" > "$Q/results.tsv"
for d in cube_v3 cube_v3_marker cube_v3_eval; do
  log "$d: $(python3 -c "import json;i=json.load(open('$FS/datasets/$d/meta/info.json'));print(i['total_episodes'],'episodes',i['total_frames'],'frames, codec',i['features']['observation.images.wrist_image_left']['info'].get('video.codec','?'))" 2>/dev/null || echo MISSING)"
done

# 0  run 3 on the held-out demos (ep 0,1 marker; 2,3 varied)
replay pi05_franka_cube_own_g own_g 1999

# 1  main run
OK1=0
stage train_v3 env CONFIG=pi05_franka_cube_v3 DATASET=cube_v3 NORM_STATS=1 "$T/finetune_pi05.sh" v3 \
  && { OK1=1; for s in 1000 2000 3000 3999; do replay pi05_franka_cube_v3 v3 $s; done; }

# 2  marker-only hedge
OK2=0
stage train_v3_marker env CONFIG=pi05_franka_cube_v3_marker DATASET=cube_v3_marker NORM_STATS=1 "$T/finetune_pi05.sh" v3m \
  && { OK2=1; for s in 1000 2000 2999; do replay pi05_franka_cube_v3_marker v3m $s; done; }

log "results (held-out replay; lower displacement, higher cosine, magnitude near 1 = better):"
column -t -s $'\t' "$Q/results.tsv" | tee -a "$S"
BEST=$(awk -F'\t' 'NR>1 && $1!="own_g" && $4<999 {print $4"\t"$1"\t"$3}' "$Q/results.tsv" | sort -n | head -1)
log "best new checkpoint by displacement: ${BEST:-none}"
cp "$S" "$Q/results.tsv" "$FS/queue_logs/" 2>/dev/null; cp "$Q"/*.log "$FS/queue_logs/" 2>/dev/null
log "QUEUE DONE: train_v3 ok=$OK1 train_v3_marker ok=$OK2"
if [ "${TERMINATE:-0}" = 1 ] && [ $OK1 = 1 ] && [ $OK2 = 1 ]; then      # TERMINATE=1: self-terminate; default: the 20-min check from nt-box decides
  log "TERMINATE=1 and both stages ok: terminating this instance in 5 min"; sleep 300; ~/terminate.sh | tee -a "$S"
fi
