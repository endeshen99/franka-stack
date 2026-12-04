#!/usr/bin/env bash
# Overnight experiment queue on the training box (2026-12-04 plan; see training/README.md "Overnight queue"):
#   D  pi05 freeze order fixed (img frozen, LLM LoRA, action expert full), 15 Hz velocities
#   A1 GR00T baseline (projector + head, backbone frozen), 15 Hz
#   B  pi05 at 5 Hz            } on D's freeze recipe if D beat the baseline's replay error, else on openpi's
#   C  pi05 absolute targets   }
#   A3 GR00T with the language model unfrozen (GBS 8 x ACC 4; retried at the end with 4 x 8 on failure)
#   A2 GR00T at 5 Hz
# Every stage continues past failures; each pi05 run gets the replay numbers, each GR00T run NVIDIA's open-loop MSE;
# the best pi05 by replay error is served at the end. Run it in tmux:  tmux new -d -s queue ~/franka-pour-over/franka-stack-training/overnight_queue.sh
set -uo pipefail
T=${T:-$HOME/franka-pour-over/franka-stack-training}
FS=${FS:-$HOME/franka-pour-over}; source "$FS/env.sh"
Q=${Q:-$HOME/queue}; mkdir -p "$Q"; S=$Q/summary.txt
STEPS=${STEPS:-2000}; LAST=$((STEPS - 1))                      # openpi names the final checkpoint <steps-1>
BASELINE_DISP=${BASELINE_DISP:-$(grep -oE "displacement error mean [0-9.]+" ~/eval2999.log 2>/dev/null | awk '{print $4}')}
BASELINE_DISP=${BASELINE_DISP:-1.03}
log() { echo "=== $(date '+%m-%d %H:%M') $*" | tee -a "$S"; }
stage() {                                   # stage <name> <cmd...>: run, record ok/FAIL, never abort the queue
  local name=$1; shift; log "start $name"
  if "$@" > "$Q/$name.log" 2>&1; then log "end $name: ok"; return 0; else log "end $name: FAIL (see $Q/$name.log)"; return 1; fi
}
pi05_eval() {                               # pi05_eval <config> <exp> <step> [eval args]: replay numbers -> summary + results.tsv
  local config=$1 exp=$2 step=$3; shift 3
  CONFIG=$config EXP=$exp "$T/openpi/run_eval_offline.sh" "$step" --episodes 0,6,12 --frames-per-episode 6 "$@" > "$Q/eval_${exp}_$step.log" 2>&1
  local d; d=$(grep -oE "displacement error mean [0-9.]+" "$Q/eval_${exp}_$step.log" | awk '{print $4}')
  local c; c=$(grep -oE "direction cosine .* mean [+-][0-9.]+" "$Q/eval_${exp}_$step.log" | grep -oE "[+-][0-9.]+$")
  log "replay $exp/$step: displacement ${d:-FAIL} deg, direction ${c:-?}"
  printf "%s\t%s\t%s\t%s\t%s\n" "$exp" "$config" "$step" "${d:-999}" "${c:-0}" >> "$Q/results.tsv"
}
gr00t_eval() {                              # gr00t_eval <exp> <dataset> [args]: NVIDIA open-loop MSE/MAE on 3 trajectories
  local exp=$1 ds=$2; shift 2
  local ckpt; ckpt=$(ls -d "$FS/checkpoints/gr00t/$exp"/checkpoint-* 2>/dev/null | sort -V | tail -1)
  [ -n "$ckpt" ] || { log "gr00t eval $exp: no checkpoint"; return 1; }
  "$T/gr00t/run_eval_offline.sh" "$ckpt" "$FS/datasets/$ds" --traj-ids 0 6 12 --steps 150 "$@" > "$Q/eval_$exp.log" 2>&1
  log "gr00t $exp: $(grep -oE "(MSE|MAE)[^:]*: [0-9.e+-]+" "$Q/eval_$exp.log" | tail -2 | tr '\n' ' ')"
}
log "queue start; baseline replay error $BASELINE_DISP deg; steps $STEPS"
printf "baseline\tpi05_franka_cube_lora\t2999\t%s\t0.73\n" "$BASELINE_DISP" > "$Q/results.tsv"

# D
stage D env CONFIG=pi05_franka_cube_d DATASET=cube_v1 STEPS=$STEPS "$T/finetune_pi05.sh" d --num-train-steps="$STEPS" \
  && { pi05_eval pi05_franka_cube_d d 1000; pi05_eval pi05_franka_cube_d d "$LAST"; }
D_DISP=$(awk -F'\t' '$1=="d" && $3=="'"$LAST"'" {print $4}' "$Q/results.tsv")
SUFFIX=""; if [ -n "${D_DISP:-}" ] && awk "BEGIN{exit !($D_DISP < $BASELINE_DISP)}"; then SUFFIX="_d"; fi
log "D replay ${D_DISP:-FAIL} vs baseline $BASELINE_DISP -> B and C use recipe '${SUFFIX:-openpi}'"

# A1
stage A1 env STEPS=$STEPS DATASET=cube_v1_gr00t "$T/finetune_gr00t.sh" a1_g15 && gr00t_eval a1_g15 cube_v1_gr00t --execution-horizon 8

# B (5 Hz): 3 executed steps = 0.6 s, close to the baseline's 8 steps at 15 Hz
stage B env CONFIG=pi05_franka_cube_5hz$SUFFIX DATASET=cube_v1_5hz "$T/finetune_pi05.sh" b5hz --num-train-steps="$STEPS" \
  && { pi05_eval pi05_franka_cube_5hz$SUFFIX b5hz 1000 --exec-steps 3; pi05_eval pi05_franka_cube_5hz$SUFFIX b5hz "$LAST" --exec-steps 3; }

# C (absolute targets, own norm stats)
stage C env CONFIG=pi05_franka_cube_abs$SUFFIX DATASET=cube_v1_abs NORM_STATS=1 "$T/finetune_pi05.sh" cabs --num-train-steps="$STEPS" \
  && { pi05_eval pi05_franka_cube_abs$SUFFIX cabs 1000 --absolute; pi05_eval pi05_franka_cube_abs$SUFFIX cabs "$LAST" --absolute; }

# A3 (language model unfrozen)
A3_OK=0
stage A3 env STEPS=$STEPS DATASET=cube_v1_gr00t TUNE_LLM=1 GBS=8 ACC=4 "$T/finetune_gr00t.sh" a3_llm && { A3_OK=1; gr00t_eval a3_llm cube_v1_gr00t --execution-horizon 8; }

# A2 (GR00T at 5 Hz)
stage A2 env STEPS=$STEPS DATASET=cube_v1_gr00t_5hz "$T/finetune_gr00t.sh" a2_g5 && gr00t_eval a2_g5 cube_v1_gr00t_5hz --execution-horizon 3

# A3 retry with the smaller split
if [ "$A3_OK" = 0 ]; then
  stage A3_retry env STEPS=$STEPS DATASET=cube_v1_gr00t TUNE_LLM=1 GBS=4 ACC=8 "$T/finetune_gr00t.sh" a3_llm && gr00t_eval a3_llm cube_v1_gr00t --execution-horizon 8
fi

# serve the best pi05 (lowest replay error over the final checkpoints, baseline included)
best=$(awk -F'\t' '$3=="2999" || $3=="'"$LAST"'"' "$Q/results.tsv" | sort -t$'\t' -k4,4g | head -1)
exp=$(echo "$best" | cut -f1); config=$(echo "$best" | cut -f2); step=$(echo "$best" | cut -f3); disp=$(echo "$best" | cut -f4)
[ "$exp" = baseline ] && exp=cube_v1_lora
log "best pi05: $config/$exp step $step ($disp deg) -> serving on :8000"
tmux kill-session -t serve 2>/dev/null; sleep 5
tmux new -d -s serve "$T/openpi/serve_finetuned.sh $config $exp $step 2>&1 | tee $Q/serve.log"
log "queue done"; cat "$Q/results.tsv" | tee -a "$S"
