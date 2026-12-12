"""Stage 4: pusher contact force from the twin, and the sim-vs-real comparison nobody publishes.

Sim side: every collected episode carries ``force`` (external force on the pusher at the data rate) and the
pusher trajectory, so pushes can be segmented (|F| above a threshold while the pusher is at pushing height)
and summarised: per-push mean/peak magnitude, impulse, direction relative to the stroke.

Real side: a CSV with columns ``t,fx,fy,fz`` in the base frame, e.g. from the arm's ``ext_force()``
(``O_F_ext_hat_K``) or a wrist sensor, logged during a scripted push of the real T.  ``compare`` aligns the
two by push onset, removes each trace's bias, and reports the ratio of peak and mean push force and the
RMS difference over the push window, which is the physics-gap signal for friction / mass identification.

    .venv/bin/python -m pusht.force summary --data data/pusht/teacher_gt
    .venv/bin/python -m pusht.force compare --sim data/pusht/teacher_gt/ep_00000.npz --real logs/pusht/real_push.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

PUSH_THRESH_N = 0.15      # |F| above this while at pushing height = in contact
HEIGHT_THRESH = 0.03      # pusher z below this = pushing height (standalone twin: PUSHER_Z 0.017, travel 0.077)


def segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i)); start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def push_stats(t: np.ndarray, force: np.ndarray, ee: np.ndarray, min_len: int = 2) -> List[Dict[str, float]]:
    """Per-push statistics from one episode's traces (force in N, base frame)."""
    mag = np.linalg.norm(force[:, :2], axis=1)                       # planar push force
    contact = (mag > PUSH_THRESH_N) & (ee[:, 2] < HEIGHT_THRESH)
    out = []
    for a, b in segments(contact):
        if b - a < min_len:
            continue
        dt = np.diff(t[a:b + 1] if b < len(t) else t[a:b]).mean() if b - a > 1 else (t[1] - t[0] if len(t) > 1 else 0.1)
        f = force[a:b, :2]
        stroke = ee[min(b, len(ee) - 1), :2] - ee[a, :2]
        s_hat = stroke / (np.linalg.norm(stroke) + 1e-9)
        along = f @ s_hat                                              # force on the pusher is OPPOSITE the stroke
        out.append({"t_start": float(t[a]), "t_end": float(t[min(b, len(t) - 1)]), "n": int(b - a),
                    "mean_N": float(mag[a:b].mean()), "peak_N": float(mag[a:b].max()),
                    "impulse_Ns": float(mag[a:b].sum() * dt), "stroke_m": float(np.linalg.norm(stroke)),
                    "along_stroke_mean_N": float(-along.mean())})
    return out


def dataset_summary(root: str, max_eps: Optional[int] = None) -> Dict[str, Any]:
    from pusht.collect import load_episodes
    eps = load_episodes(root, successes_only=False)
    if max_eps:
        eps = eps[:max_eps]
    pushes = [p for ep in eps for p in push_stats(ep["t"], ep["force"], ep["ee"])]
    if not pushes:
        return {"episodes": len(eps), "pushes": 0}
    means = np.array([p["mean_N"] for p in pushes]); peaks = np.array([p["peak_N"] for p in pushes])
    return {"episodes": len(eps), "pushes": len(pushes), "mean_N": {"median": float(np.median(means)), "p90": float(np.percentile(means, 90))},
            "peak_N": {"median": float(np.median(peaks)), "max": float(peaks.max())},
            "impulse_Ns_median": float(np.median([p["impulse_Ns"] for p in pushes])),
            "note": f"mass {0.095} kg, mu 0.7 -> sliding friction ~{0.095 * 9.81 * 0.7:.2f} N; forces above that are inertial/rotational"}


def load_real_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.genfromtxt(path, delimiter=",", names=True)
    t = np.asarray(arr["t"], dtype=float)
    f = np.column_stack([arr["fx"], arr["fy"], arr["fz"]]).astype(float)
    return t, f


def compare(sim_t: np.ndarray, sim_f: np.ndarray, real_t: np.ndarray, real_f: np.ndarray, onset_N: float = PUSH_THRESH_N) -> Dict[str, Any]:
    """Align by first push onset, remove pre-onset bias, compare planar magnitudes over the overlapping window."""
    def prep(t, f):
        mag = np.linalg.norm(f[:, :2], axis=1)
        idx = np.argmax(mag > onset_N) if (mag > onset_N).any() else 0
        bias = f[:max(1, idx)].mean(axis=0)
        f2 = f - bias
        return t - t[idx], np.linalg.norm(f2[:, :2], axis=1)
    ts, ms = prep(sim_t, sim_f)
    tr, mr = prep(real_t, real_f)
    t0, t1 = max(ts[0], tr[0]), min(ts[-1], tr[-1])
    grid = np.arange(t0, t1, 0.02)
    if len(grid) < 3:
        return {"error": "no overlapping window after alignment"}
    a, b = np.interp(grid, ts, ms), np.interp(grid, tr, mr)
    return {"window_s": [float(t0), float(t1)], "sim_peak_N": float(a.max()), "real_peak_N": float(b.max()),
            "peak_ratio_real_over_sim": float(b.max() / (a.max() + 1e-9)),
            "sim_mean_N": float(a.mean()), "real_mean_N": float(b.mean()), "mean_ratio_real_over_sim": float(b.mean() / (a.mean() + 1e-9)),
            "rms_diff_N": float(np.sqrt(((a - b) ** 2).mean())),
            "reading": "ratio > 1: the real block resists more (higher friction or mass) than the twin assumes; scale mu*m by the mean ratio as a first identification step"}


def plot_png(path: str, traces: Dict[str, Tuple[np.ndarray, np.ndarray]], width: int = 900, height: int = 320) -> str:
    """Minimal line plot of |F| vs t with Pillow (no matplotlib in this venv)."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (width, height), "white")
    dr = ImageDraw.Draw(img)
    tmax = max(float(t[-1]) for t, _ in traces.values()) or 1.0
    fmax = max(float(np.max(f)) for _, f in traces.values()) or 1.0
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for k, (name, (t, f)) in enumerate(traces.items()):
        pts = [(40 + (x / tmax) * (width - 60), height - 30 - (y / fmax) * (height - 60)) for x, y in zip(t, f)]
        if len(pts) > 1:
            dr.line(pts, fill=colors[k % 3], width=2)
        dr.text((50, 10 + 14 * k), f"{name}  (max {float(np.max(f)):.2f} N)", fill=colors[k % 3])
    dr.line([(40, height - 30), (width - 20, height - 30)], fill="black"); dr.line([(40, 20), (40, height - 30)], fill="black")
    dr.text((width - 90, height - 25), f"t = {tmax:.1f} s", fill="black"); dr.text((2, 20), f"{fmax:.1f} N", fill="black")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    img.save(path)
    return path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary"); s.add_argument("--data", required=True); s.add_argument("--max-eps", type=int, default=None)
    c = sub.add_parser("compare"); c.add_argument("--sim", required=True); c.add_argument("--real", required=True); c.add_argument("--png", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        print(json.dumps(dataset_summary(a.data, a.max_eps), indent=1))
    else:
        with np.load(a.sim) as z:
            st, sf = z["t"], z["force"]
        rt, rf = load_real_csv(a.real)
        res = compare(st, sf, rt, rf)
        print(json.dumps(res, indent=1))
        if a.png:
            print(plot_png(a.png, {"sim |F|": (st, np.linalg.norm(sf[:, :2], axis=1)), "real |F|": (rt, np.linalg.norm(rf[:, :2], axis=1))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
