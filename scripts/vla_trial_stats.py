#!/usr/bin/env python3
"""Per-trial motion statistics of a VLA run from its EvalLog + action log (harness venv).

    .venv312/bin/python scripts/vla_trial_stats.py logs/bench/cube-pick_c8efdcb4.json [more logs...]

Prints, per trial: steps, inferences and mean latency, guard events, termination, operator verdict/note, and from
the executed 8-D joint actions: mean |dq| per step, the share of joint-steps at the harness cap (0.05 rad), the
direction-reversal rate (sign flips of consecutive deltas: a flailing policy reverses every few steps, a purposeful
one rarely), per-joint travel, gripper close commands, and the wall-clock pace from the stored frames.
"""
import glob
import json
import os
import sys

import numpy as np

CAP = 0.05


def trial_stats(log_path: str) -> None:
    d = json.load(open(log_path))
    base = os.path.dirname(log_path)
    ev_info = d.get("eval", {})
    print(f"{log_path}: policy {ev_info.get('policy')} status {d.get('status')}")
    for i, s in enumerate(d.get("samples", [])):
        ev = s["events"][0] if s.get("events") and isinstance(s["events"][0], list) else s.get("events", [])
        steps = [e for e in ev if e.get("kind") == "step"]
        inf = [e for e in ev if e.get("kind") == "inference"]
        gu = [e for e in ev if e.get("kind") == "guard"]
        lat = [e["data"].get("latency_s") for e in inf if e.get("data", {}).get("latency_s")]
        print(f"  trial {i}: steps {len(steps)}, inferences {len(inf)} (mean {np.mean(lat) if lat else 0:.2f} s), guard events {len(gu)}, "
              f"termination {s.get('termination_reasons')}, operator {s.get('operator_judgements')} {s.get('operator_notes')}")
        meta = s.get("trial_metadata") or []
        rel = next((m["actions"] for m in meta if isinstance(m, dict) and "actions" in m), None)
        if not rel:
            continue
        a_path = os.path.join(base, rel)
        if not os.path.exists(a_path):
            print(f"    (no action log at {a_path})")
            continue
        rows = [json.loads(l) for l in open(a_path)][1:]
        A = np.array([r["action"] for r in rows if "action" in r], dtype=float)
        if len(A) < 3:
            continue
        dq = np.diff(A[:, :7], axis=0)
        sat = float((np.abs(dq) > CAP - 0.001).mean())
        rev = float(((np.sign(dq[1:]) * np.sign(dq[:-1])) < 0).mean())
        closes = int(((A[1:, 7] <= 0.5) & (A[:-1, 7] > 0.5)).sum()) if A.shape[1] > 7 else 0
        print(f"    motion: mean |dq| {np.abs(dq).mean():.3f} rad/step, at the {CAP} cap {100 * sat:.0f}% of joint-steps, "
              f"reversal rate {100 * rev:.0f}%, travel {np.round(A[:, :7].max(0) - A[:, :7].min(0), 1).tolist()}, gripper closes {closes}")
        run_id = os.path.basename(os.path.dirname(a_path))
        fs = sorted(glob.glob(os.path.join(base, "frames", run_id, f"*e{i}~*exterior*_*.npy")), key=os.path.getmtime)
        if len(fs) > 2:
            t = np.array([os.path.getmtime(f) for f in fs])
            print(f"    pace: {len(t)} frames over {t[-1] - t[0]:.0f} s wall = {len(t) / (t[-1] - t[0]):.1f} steps/s")


if __name__ == "__main__":
    for p in sys.argv[1:] or sorted(glob.glob("logs/bench/cube-pick_*.json"), key=os.path.getmtime)[-1:]:
        trial_stats(p)
