"""Per-run audit of what a skill actually did: API call counts, the exact scene facts the agent saw,
hard-coded fallback detection, and a camera-read timeline. Written by runner --trace-api and loop --trace-api."""
from __future__ import annotations

import ast
import collections
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LITERAL_TOL_M = 0.002


def scene_facts_text(task, mode: str) -> str:
    """Exactly what the prompt builder shows the agent for this mode."""
    if mode == "implementor" and hasattr(task, "implementor_facts"):
        from agent.loop import render_facts
        return render_facts(task.implementor_facts())
    return task.scene_facts()


def numeric_literals(src: str) -> List[Tuple[float, ...]]:
    """2- and 3-tuples/lists of numeric literals in the source (candidate hard-coded positions)."""
    out: List[Tuple[float, ...]] = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and 2 <= len(node.elts) <= 3:
            vals = []
            for e in node.elts:
                if isinstance(e, ast.Constant) and isinstance(e.value, (int, float)) and not isinstance(e.value, bool):
                    vals.append(float(e.value))
                elif isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) and isinstance(e.operand, ast.Constant):
                    vals.append(-float(e.operand.value))
                else:
                    break
            else:
                if any(abs(v) > 1e-9 for v in vals) and set(vals) - {0.0, 1.0, -1.0}:   # skip quats/axes
                    out.append(tuple(vals))
    return out


def fallback_hits(trials: Sequence[Dict[str, Any]], literals: Sequence[Tuple[float, ...]]) -> Dict[str, Any]:
    """Moves whose target xy coincides (2 mm) with a numeric literal from the source = a hard-coded target
    was used instead of a perceived one. Heuristic: a perceived coordinate equalling a literal is unlikely."""
    hits: List[Dict[str, Any]] = []
    for t in trials:
        for c in t.get("trace", []):
            if c["call"] != "move_ee" or not isinstance(c["args"].get("pos"), list):
                continue
            pos = np.array(c["args"]["pos"][:2], dtype=float)
            for lit in literals:
                if len(lit) >= 2 and np.linalg.norm(pos - np.array(lit[:2])) < LITERAL_TOL_M:
                    hits.append({"seed": t["seed"], "t": c["t"], "pos": c["args"]["pos"], "literal": list(lit)})
    return {"n_hits": len(hits), "trials_with_hits": sorted({h["seed"] for h in hits}), "hits": hits[:20]}


def camera_timeline(trials: Sequence[Dict[str, Any]]) -> List[str]:
    lines = []
    for t in trials:
        reads = []
        last_move = "before any move"
        for c in t.get("trace", []):
            if c["call"] in ("move_ee", "move_ee_relative"):
                pos = c["args"].get("pos") or c["result"]
                last_move = f"after move to {pos}"
            elif c["call"] == "grasp":
                last_move = "after grasp"
            elif c["call"] == "release":
                last_move = "after release"
            elif c["call"] == "get_rgbd":
                reads.append(f"{c['args'].get('cam')}@{c['t']}s ({last_move})")
        lines.append(f"- seed {t['seed']} [{'OK' if t['success'] else 'FAIL ' + t['reason']}]: " + ("; ".join(reads) or "no camera reads"))
    return lines


def write_run_artifacts(run_dir: str, results: Dict[str, Any], skill_src: str, task, mode: str) -> str:
    """Write trace_seedNN.json for every trial and audit.md; return the audit path."""
    os.makedirs(run_dir, exist_ok=True)
    tdir = os.path.join(run_dir, "traces")
    os.makedirs(tdir, exist_ok=True)
    counts: collections.Counter = collections.Counter()
    for t in results["trials"]:
        with open(os.path.join(tdir, f"trace_seed{t['seed']:02d}.json"), "w") as f:
            json.dump({"seed": t["seed"], "success": t["success"], "reason": t["reason"], "sim_time": t["sim_time"],
                       "camera_jitter": t.get("camera_jitter"), "calls": t.get("trace", [])}, f, indent=1)
        counts.update(c["call"] for c in t.get("trace", []))
    literals = numeric_literals(skill_src)
    fb = fallback_hits(results["trials"], literals)
    facts = scene_facts_text(task, mode)
    full = all(t["n_calls"] == len(t.get("trace", [])) for t in results["trials"])
    lines = [f"# Audit: {results.get('task')} ({mode} mode)", "",
             f"Trials: {results['n']}, successes {results['successes']}, failure modes {results['failure_modes'] or '-'}.  "
             f"depth_noise={results.get('depth_noise')}, honest_grasp={results.get('honest_grasp')}, "
             f"camera_jitter={results.get('camera_jitter')}.  "
             f"Traces are {'complete' if full else 'TRUNCATED to the last calls (run with --trace-api for full traces)'}.", "",
             "## API functions used (calls over all trials)", ""]
    lines += [f"- `{k}`: {v}" for k, v in counts.most_common()] or ["- (none)"]
    lines += ["", "## Hard-coded fallback check", "",
              f"Numeric 2/3-tuples in the skill source: {[list(l) for l in literals] or 'none'}.",
              f"move_ee targets within {LITERAL_TOL_M * 1000:.0f} mm (xy) of one of them: **{fb['n_hits']}** "
              f"in trials {fb['trials_with_hits'] or 'none'}."
              + (" A hard-coded position was executed instead of a perceived one." if fb["n_hits"] else
                 " No fallback branch executed (heuristic: perceived coordinates never coincide with source literals).")]
    for h in fb["hits"]:
        lines.append(f"  - seed {h['seed']} t={h['t']}s move_ee {h['pos']} ~ literal {h['literal']}")
    lines += ["", "## Camera reads (which camera, when)", ""] + camera_timeline(results["trials"])
    if results.get("camera_jitter"):
        lines += ["", "## Camera jitter applied (true pose minus the nominal pose the skill was told)", ""]
        for t in results["trials"]:
            j = t.get("camera_jitter") or {}
            lines.append(f"- seed {t['seed']}: " + ", ".join(f"{c}: {v['dpos_m'] * 1000:.1f} mm / {v['ddeg']:.2f} deg" for c, v in j.items()))
    lines += ["", "## Scene facts shown to the agent (verbatim)", "", "```", facts.rstrip(), "```", ""]
    path = os.path.join(run_dir, "audit.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path
