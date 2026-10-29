"""Run CoACD in a child process: its C++ asserts abort the interpreter, so the parent must survive.

    python -m real2sim.coacd_runner in.obj out.npz '{"threshold": 0.02, "max_convex_hull": 16, ...}'
"""
from __future__ import annotations

import inspect
import json
import sys

import numpy as np
import trimesh


def main(argv) -> int:
    in_path, out_path, params = argv[0], argv[1], json.loads(argv[2] if len(argv) > 2 else "{}")
    import coacd

    coacd.set_log_level("error")
    mesh = trimesh.load(in_path, force="mesh", process=False)
    cm = coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64))
    sig = inspect.signature(coacd.run_coacd).parameters
    kwargs = {k: v for k, v in params.items() if k in sig}
    parts = coacd.run_coacd(cm, **kwargs)
    out = {}
    for i, (v, f) in enumerate(parts):
        out[f"v{i}"] = np.asarray(v, dtype=np.float64)
        out[f"f{i}"] = np.asarray(f, dtype=np.int64)
    np.savez(out_path, n=np.array(len(parts)), **out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
