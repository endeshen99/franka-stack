#!/usr/bin/env bash
# Evaluate a Push-T student over many seeds in parallel processes and aggregate.
#   scripts/pusht_eval_parallel.sh <ckpt> <out_dir> [trials=100] [workers=10] [seed0=2000] [extra eval args...]
# DAGGER_OUT=<dir>: run in shadow mode and record teacher-labelled takeovers, one sub-directory per worker
# (train on them with --data <dir>/w0,<dir>/w1,...).
set -euo pipefail
CKPT=$1; OUT=$2; TRIALS=${3:-100}; WORKERS=${4:-10}; SEED0=${5:-2000}; shift 5 2>/dev/null || shift $#
EXTRA=("$@")
PY=${PY:-.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1   # one thread per worker; the policy is tiny, MuJoCo is the cost
mkdir -p "$OUT"
PER=$(( (TRIALS + WORKERS - 1) / WORKERS ))
pids=()
for w in $(seq 0 $((WORKERS - 1))); do
  s=$((SEED0 + w * PER)); n=$PER
  [ $((w * PER + n)) -gt $TRIALS ] && n=$((TRIALS - w * PER))
  [ $n -le 0 ] && break
  DG=(); [ -n "${DAGGER_OUT:-}" ] && DG=(--shadow teacher --dagger-out "$DAGGER_OUT/w$w")
  $PY -m pusht.student eval --ckpt "$CKPT" --trials $n --seed $s --json "$OUT/part_$w.json" "${DG[@]}" "${EXTRA[@]}" > "$OUT/part_$w.log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
$PY - "$OUT" <<'PY'
import json, sys, glob, os
out = sys.argv[1]; trials = []
for f in sorted(glob.glob(os.path.join(out, "part_*.json"))):
    trials += json.load(open(f))["trials"]
n = len(trials); ok = sum(t["success"] for t in trials); tk = sum(t["takeovers"] for t in trials)
fails = [t for t in trials if not t["success"]]
summary = {"n": n, "successes": ok, "rate": round(ok / max(1, n), 3), "takeovers": tk,
           "mean_time_ok": round(sum(t["sim_time"] for t in trials if t["success"]) / max(1, ok), 1),
           "failures": [{k: t[k] for k in ("seed", "reason", "pos_err_m", "yaw_err_deg")} for t in fails]}
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
print(f"{ok}/{n} succeeded ({summary['rate']:.1%}), {tk} takeovers, mean time of successes {summary['mean_time_ok']} s")
for t in fails:
    print(f"  FAIL seed {t['seed']} pos {t['pos_err_m']*100:5.1f} cm yaw {t['yaw_err_deg']:6.1f} deg")
PY
