#!/usr/bin/env bash
# Follow-on to overnight_queue.sh: E = pi05 at 5 Hz with absolute joint targets (replaces A3, which does not fit on 40 GB).
# Waits for the tmux session "queue" to end, picks the freeze recipe the way the queue did (D vs baseline), trains,
# evaluates, appends to ~/queue/results.tsv and re-serves the best pi05.   tmux new -d -s queue_e ~/franka-pour-over/franka-stack-training/queue_e.sh
set -uo pipefail
T=${T:-$HOME/franka-pour-over/franka-stack-training}; FS=${FS:-$HOME/franka-pour-over}; source "$FS/env.sh"
Q=${Q:-$HOME/queue}; S=$Q/summary.txt; STEPS=${STEPS:-2000}; LAST=$((STEPS - 1))
log() { echo "=== $(date '+%m-%d %H:%M') $*" | tee -a "$S"; }
while tmux has-session -t =queue 2>/dev/null; do sleep 60; done   # =name: exact match (tmux otherwise matches prefixes, e.g. queue_f)
log "queue_e start (queue session ended)"
BASELINE_DISP=$(awk -F'\t' '$1=="baseline"{print $4}' "$Q/results.tsv"); D_DISP=$(awk -F'\t' '$1=="d" && $3=="'"$LAST"'" {print $4}' "$Q/results.tsv")
SUFFIX=""; if [ -n "${D_DISP:-}" ] && awk "BEGIN{exit !($D_DISP < $BASELINE_DISP)}"; then SUFFIX="_d"; fi
CONFIG=pi05_franka_cube_5hz_abs$SUFFIX
log "E uses $CONFIG"
tmux kill-session -t serve 2>/dev/null; sleep 5                       # the queue served the best pi05; the GPU is needed
if env CONFIG=$CONFIG DATASET=cube_v1_5hz_abs NORM_STATS=1 "$T/finetune_pi05.sh" e5abs --num-train-steps="$STEPS" > "$Q/E.log" 2>&1; then
  log "end E: ok"
  for step in 1000 $LAST; do
    CONFIG=$CONFIG EXP=e5abs "$T/openpi/run_eval_offline.sh" "$step" --episodes 0,6,12 --frames-per-episode 6 --absolute --exec-steps 3 > "$Q/eval_e5abs_$step.log" 2>&1
    d=$(grep -oE "displacement error mean [0-9.]+" "$Q/eval_e5abs_$step.log" | awk '{print $4}'); c=$(grep -oE "direction cosine .* mean [+-][0-9.]+" "$Q/eval_e5abs_$step.log" | grep -oE "[+-][0-9.]+$")
    log "replay e5abs/$step: displacement ${d:-FAIL} deg, direction ${c:-?}"; printf "e5abs\t%s\t%s\t%s\t%s\n" "$CONFIG" "$step" "${d:-999}" "${c:-0}" >> "$Q/results.tsv"
  done
else log "end E: FAIL (see $Q/E.log)"; fi
best=$(awk -F'\t' '$3=="2999" || $3=="'"$LAST"'"' "$Q/results.tsv" | sort -t$'\t' -k4,4g | head -1)
exp=$(echo "$best" | cut -f1); config=$(echo "$best" | cut -f2); step=$(echo "$best" | cut -f3); disp=$(echo "$best" | cut -f4); [ "$exp" = baseline ] && exp=cube_v1_lora
log "best pi05: $config/$exp step $step ($disp deg) -> serving on :8000"
tmux new -d -s serve "$T/openpi/serve_finetuned.sh $config $exp $step 2>&1 | tee $Q/serve.log"
log "queue_e done"; cat "$Q/results.tsv" | tee -a "$S"
