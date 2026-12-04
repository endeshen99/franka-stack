#!/usr/bin/env bash
# Second follow-on: waits for queue_e, evaluates A1's intermediate GR00T checkpoints (learning curve), trains F =
# baseline recipe at double the learning rate (pi05_franka_cube_lr2x), evaluates, re-serves the best pi05.
set -uo pipefail
T=${T:-$HOME/franka-pour-over/franka-stack-training}; FS=${FS:-$HOME/franka-pour-over}; source "$FS/env.sh"
Q=${Q:-$HOME/queue}; S=$Q/summary.txt; STEPS=${STEPS:-2000}; LAST=$((STEPS - 1))
log() { echo "=== $(date '+%m-%d %H:%M') $*" | tee -a "$S"; }
while tmux has-session -t =queue 2>/dev/null || tmux has-session -t =queue_e 2>/dev/null; do sleep 60; done
log "queue_f start"
tmux kill-session -t serve 2>/dev/null; sleep 5
for c in 500 1000 1500; do
  "$T/gr00t/run_eval_offline.sh" "$FS/checkpoints/gr00t/a1_g15/checkpoint-$c" "$FS/datasets/cube_v1_gr00t" --traj-ids 0 6 12 --steps 150 --execution-horizon 8 > "$Q/eval_a1_g15_$c.log" 2>&1
  log "gr00t a1_g15/$c: $(grep -oE "(MSE|MAE)[^:]*: [0-9.e+-]+" "$Q/eval_a1_g15_$c.log" | tail -2 | tr '\n' ' ')"
done
CONFIG=pi05_franka_cube_lr2x
if env CONFIG=$CONFIG DATASET=cube_v1 "$T/finetune_pi05.sh" flr2x --num-train-steps="$STEPS" > "$Q/F.log" 2>&1; then
  log "end F: ok"
  for step in 1000 $LAST; do
    CONFIG=$CONFIG EXP=flr2x "$T/openpi/run_eval_offline.sh" "$step" --episodes 0,6,12 --frames-per-episode 6 > "$Q/eval_flr2x_$step.log" 2>&1
    d=$(grep -oE "displacement error mean [0-9.]+" "$Q/eval_flr2x_$step.log" | awk '{print $4}'); c=$(grep -oE "direction cosine .* mean [+-][0-9.]+" "$Q/eval_flr2x_$step.log" | grep -oE "[+-][0-9.]+$")
    log "replay flr2x/$step: displacement ${d:-FAIL} deg, direction ${c:-?}"; printf "flr2x\t%s\t%s\t%s\t%s\n" "$CONFIG" "$step" "${d:-999}" "${c:-0}" >> "$Q/results.tsv"
  done
else log "end F: FAIL (see $Q/F.log)"; fi
best=$(awk -F'\t' '$3=="2999" || $3=="'"$LAST"'"' "$Q/results.tsv" | sort -t$'\t' -k4,4g | head -1)
exp=$(echo "$best" | cut -f1); config=$(echo "$best" | cut -f2); step=$(echo "$best" | cut -f3); disp=$(echo "$best" | cut -f4); [ "$exp" = baseline ] && exp=cube_v1_lora
log "best pi05: $config/$exp step $step ($disp deg) -> serving on :8000"
tmux new -d -s serve "$T/openpi/serve_finetuned.sh $config $exp $step 2>&1 | tee $Q/serve.log"
log "queue_f done"; cat "$Q/results.tsv" | tee -a "$S"
