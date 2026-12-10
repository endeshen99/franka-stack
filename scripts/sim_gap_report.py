#!/usr/bin/env python
"""Phase C of notes/sim_gap_spec.md: compare the policy's action chunks across image columns.

Inputs are the .npz dumps of ``training/openpi/eval_offline.py --frames ... --dump`` (one per column spec, same
frames, same noise seed) plus the frame manifest for the phases.  The first ``--chunks`` entry is the reference
(real images, seed 0); ``--noise`` is the same real images with another seed (the floor below which a difference
means nothing).  For every other dump the report gives, per phase:

  gap      mean |EE displacement(ref) - EE displacement(col)| over the first --exec-steps rows, in cm, via FK of
           the joint targets through the MuJoCo model (DROID velocity x 0.2 rad per step, as the adapter executes)
  bias     mean signed (col - ref) EE displacement, x/y/z cm: a consistent pull in one direction
  gripper  fraction of executed rows whose snapped open/close differs
  embed    1 - cosine between the pooled vision-encoder embeddings per camera, when both dumps carry them

Columns named like real@shift=dx,dy get a slope: cm of EE bias per px of image shift.

  .venv/bin/python scripts/sim_gap_report.py --frames logs/sim_gap/tune --chunks chunks/real_s0.npz --noise chunks/real_s1.npz \
      --chunks chunks/sim_base.npz chunks/sim_cam.npz ... --out notes/sim_gap_results.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np  # noqa: E402

PHASES = ("approach", "pregrasp", "carry", "prerelease")
VEL_SCALE = 0.2


class FK:
    def __init__(self) -> None:
        import mujoco
        from sim.sim_robot import SimRobot
        import robot_server as rs
        self.mujoco = mujoco
        self.robot = SimRobot(scene_path=rs.BENCH_SCENE, extra_assets=rs.BENCH_ASSETS, realtime=False, verbose=False)

    def ee(self, q: np.ndarray) -> np.ndarray:
        r = self.robot
        r.data.qpos[r.arm_qadr] = np.asarray(q, dtype=float).reshape(7)
        self.mujoco.mj_kinematics(r.model, r.data)
        return r.data.site_xpos[r.ee_site].copy()


def ee_displacements(fk: FK, state: np.ndarray, actions: np.ndarray, k: int) -> np.ndarray:
    """(N, 3) EE displacement in m after the first k rows of each chunk, from the recorded joints."""
    out = np.zeros((len(state), 3))
    for i in range(len(state)):
        q0 = state[i, :7]
        dq = VEL_SCALE * actions[i, :k, :7].sum(axis=0)
        out[i] = fk.ee(q0 + dq) - fk.ee(q0)
    return out


def load(path: str) -> Dict[str, np.ndarray]:
    d = np.load(path)
    info_path = os.path.splitext(path)[0] + ".json"
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    return {k: d[k] for k in d.files} | {"_info": info, "_name": info.get("images") or os.path.basename(path)}


def align(ref: Dict[str, np.ndarray], other: Dict[str, np.ndarray]) -> np.ndarray:
    """Indices into ``other`` for each ref id (the dumps may differ in frame order or count)."""
    pos = {str(i): k for k, i in enumerate(other["ids"])}
    idx = [pos.get(str(i), -1) for i in ref["ids"]]
    if any(i < 0 for i in idx):
        missing = [str(i) for i, j in zip(ref["ids"], idx) if j < 0]
        raise SystemExit(f"{other['_name']}: {len(missing)} reference frames missing (e.g. {missing[:3]})")
    return np.asarray(idx)


def embed_distance(ref: Dict[str, np.ndarray], other: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    out = {}
    for cam in ("shoulder", "wrist"):
        key = f"embed_mean_{cam}"
        if key in ref and key in other:
            a, b = ref[key].astype(np.float64), other[key][idx].astype(np.float64)
            cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
            out[cam] = 1.0 - cos
        gkey = f"embed_grid_{cam}"
        if gkey in ref and gkey in other:
            a, b = ref[gkey].astype(np.float64), other[gkey][idx].astype(np.float64)
            cos = (a * b).sum(axis=2) / (np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2) + 1e-9)
            out[cam + "_grid"] = 1.0 - cos.mean(axis=1)
    return out


def summarise(ref: Dict[str, np.ndarray], other: Dict[str, np.ndarray], fk: FK, k: int) -> Dict[str, Dict[str, float]]:
    idx = align(ref, other)
    d_ref = ee_displacements(fk, ref["state"], ref["actions"], k)
    d_oth = ee_displacements(fk, ref["state"], other["actions"][idx], k)
    g_ref = (ref["actions"][:, :k, 7] >= 0.5)
    g_oth = (other["actions"][idx][:, :k, 7] >= 0.5)
    emb = embed_distance(ref, other, idx)
    phases = ref["phase"].astype(str)
    rows = {}
    for ph in ("all",) + PHASES:
        sel = np.ones(len(phases), bool) if ph == "all" else phases == ph
        if not sel.any():
            continue
        diff = d_oth[sel] - d_ref[sel]
        row = {"n": int(sel.sum()), "gap_cm": float(np.linalg.norm(diff, axis=1).mean() * 100),
               "bias_cm": (diff.mean(axis=0) * 100).round(2).tolist(),
               "motion_ref_cm": float(np.linalg.norm(d_ref[sel], axis=1).mean() * 100),
               "gripper_disagree": float((g_ref[sel] != g_oth[sel]).mean())}
        for cam, v in emb.items():
            row[f"embed_{cam}"] = float(v[sel].mean())
        rows[ph] = row
    return rows


def fmt(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="the sim_twin_frames.py output dir (for meta)")
    ap.add_argument("--chunks", nargs="+", action="extend", required=True, help="dumps; the first is the reference")
    ap.add_argument("--noise", default=None, help="the reference images with another seed: the noise floor")
    ap.add_argument("--exec-steps", type=int, default=8)
    ap.add_argument("--out", default=None, help="markdown report (default: stdout only)")
    ap.add_argument("--json", default=None, help="also write the numbers")
    a = ap.parse_args()

    fk = FK()
    ref = load(a.chunks[0])
    meta = json.load(open(os.path.join(a.frames, "meta.json")))
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    if a.noise:
        results["noise floor"] = summarise(ref, load(a.noise), fk, a.exec_steps)
    for p in a.chunks[1:]:
        o = load(p)
        results[o["_name"]] = summarise(ref, o, fk, a.exec_steps)

    lines = [f"# sim gap report: {os.path.basename(os.path.abspath(a.frames))} ({meta.get('dataset')}, {ref['_info'].get('n', len(ref['ids']))} frames, "
             f"ref {ref['_name']} seed {ref['_info'].get('noise_seed')}, ckpt {ref['_info'].get('ckpt')})", "",
             f"EE displacement over the first {a.exec_steps} rows; gap = mean |col - ref| cm; bias = mean (col - ref) x/y/z cm; "
             f"gripper = snapped open/close disagreement; embed = 1 - cos of the pooled vision tokens (shoulder / wrist).", ""]
    has_embed = any("embed_shoulder" in r.get("all", {}) for r in results.values())
    head = "| column | phase | n | motion (ref) cm | gap cm | bias x y z cm | gripper |" + (" embed sh / wr |" if has_embed else "")
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for name, rows in results.items():
        for ph, r in rows.items():
            emb = ""
            if has_embed:
                emb = f" {fmt(r.get('embed_shoulder', float('nan')), 3)} / {fmt(r.get('embed_wrist', float('nan')), 3)} |"
            lines.append(f"| {name if ph == 'all' else ''} | {ph} | {r['n']} | {fmt(r['motion_ref_cm'])} | {fmt(r['gap_cm'])} | "
                         f"{' '.join(f'{v:+.2f}' for v in r['bias_cm'])} | {fmt(r['gripper_disagree'])} |" + emb)
    # pixel-shift slope: bias per px, from the shift columns against the reference
    shifts = [(name, re.search(r"shift=(-?\d+),(-?\d+)", name)) for name in results]
    shifts = [(n, int(m.group(1)), int(m.group(2))) for n, m in shifts if m]
    if shifts:
        lines += ["", "Pixel-shift control (real shoulder image moved by dx, dy px): EE bias of the chunk, all phases.", "",
                  "| dx px | dy px | bias x y z cm | gap cm |", "|---|---|---|---|"]
        for n, dx, dy in sorted(shifts, key=lambda t: (t[1], t[2])):
            r = results[n]["all"]
            lines.append(f"| {dx:+d} | {dy:+d} | {' '.join(f'{v:+.2f}' for v in r['bias_cm'])} | {fmt(r['gap_cm'])} |")
        xs = [(dx, results[n]["all"]["bias_cm"]) for n, dx, dy in shifts if dy == 0 and dx != 0]
        if len(xs) >= 2:
            X = np.array([x for x, _ in xs], float)
            B = np.array([b for _, b in xs], float)
            slope = (X[:, None] * B).sum(axis=0) / (X ** 2).sum()
            lines.append(f"\nslope per px of horizontal shift: x {slope[0]:+.3f} y {slope[1]:+.3f} z {slope[2]:+.3f} cm/px")
    floor = results.get("noise floor", {}).get("all", {}).get("gap_cm")
    if floor is not None:
        lines += ["", f"Noise floor (same real images, another seed): gap {floor:.2f} cm. Columns within it show no measurable gap."]
    text = "\n".join(lines)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w").write(text + "\n")
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
