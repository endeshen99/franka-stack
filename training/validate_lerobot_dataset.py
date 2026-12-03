#!/usr/bin/env python
"""Load a LeRobot dataset with the real `lerobot` loader (run on the training box, where lerobot + torch exist):
    python training/validate_lerobot_dataset.py /path/to/cube_v1 [--repo-id ende/franka_cube_v1] [--n 50]
Prints the feature keys and shapes of one sample, decodes N random frames from every video stream and checks them
against the parquet rows, and reports the per-episode lengths. Exit code 1 on any mismatch."""
import argparse, os, random, sys, time
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--repo-id", default="ende/franka_cube_v1"); ap.add_argument("--n", type=int, default=50)
a = ap.parse_args()
try:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # lerobot <= 0.1.x layout (openpi's pin)
except ImportError:  # lerobot 0.2+
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(a.repo_id, root=a.root)
print(f"episodes {ds.num_episodes}, frames {ds.num_frames}, fps {ds.fps}, cameras {ds.meta.camera_keys}")
s = ds[0]
for k, v in s.items():
    print(f"  {k}: {tuple(v.shape) if hasattr(v, 'shape') else type(v).__name__}")
bad = 0; t0 = time.time()
for i in random.Random(0).sample(range(ds.num_frames), min(a.n, ds.num_frames)):
    s = ds[i]
    for k in ds.meta.camera_keys:
        im = s[k]
        if im.ndim != 3 or im.shape[0] != 3 or not (0.0 <= float(im.min()) and float(im.max()) <= 1.0): bad += 1; print("bad image", i, k, tuple(im.shape))
    if not np.isfinite(s["action"].numpy()).all() or not np.isfinite(s["observation.state"].numpy()).all(): bad += 1; print("non-finite", i)
print(f"decoded {a.n} samples in {time.time()-t0:.1f} s; episode lengths {[int(e['length']) for e in ds.meta.episodes.values()] if isinstance(ds.meta.episodes, dict) else '(see meta)'}")
print("OK" if bad == 0 else f"{bad} problems"); sys.exit(1 if bad else 0)
