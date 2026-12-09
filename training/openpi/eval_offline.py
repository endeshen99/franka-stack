#!/usr/bin/env python3
"""Open-loop evaluation of a pi05 checkpoint on recorded frames (no robot): how far the sampled action chunk is from
the recorded actions. Run inside the openpi venv on the training box:

    cd $FS/openpi && uv run python $FS/franka-stack-training/openpi/eval_offline.py \
        --config pi05_franka_cube_lora --ckpt checkpoints/pi05_franka_cube_lora/cube_v1_lora/1500 \
        [--episodes 0,5,12] [--frames-per-episode 12] [--cpu]

Reads the dataset the config points at (through openpi's own loader + repack, so the policy sees exactly what training
saw), picks frames spread over each episode, samples one chunk per frame and reports, in the adapter's units (DROID
velocity x 0.2 rad per 15 Hz step), the per-step joint error, the error of the 15-step displacement (what the arm
actually does before the next replan at 8 steps: first 8 rows), and the gripper error - against a "zero motion"
baseline. With --cpu it runs beside a training job (JAX_PLATFORMS=cpu; ~30-60 s per frame on 30 cores).
The flow-matching training loss says little about this: it is the metric to compare checkpoints with, and from the
next data batch on, the held-out episodes go through it."""
from __future__ import annotations

import argparse
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_franka_cube_lora")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", default=None, help="comma-separated episode indices (default: all)")
    ap.add_argument("--frames-per-episode", type=int, default=8)
    ap.add_argument("--exec-steps", type=int, default=8, help="steps executed before the next replan (adapter: 8)")
    ap.add_argument("--vel-scale", type=float, default=0.2, help="rad per step per unit of DROID velocity (adapter)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--absolute", action="store_true", help="the action column holds absolute joint targets (q[t+1]), not DROID velocities")
    ap.add_argument("--dataset", default=None,
                    help="score on this dataset (name under $DATASETS, e.g. cube_v3_eval: held-out demos) instead of the one the config "
                         "trained on; the checkpoint's own norm stats are kept")
    a = ap.parse_args()
    if a.cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np
    import openpi.training.config as _config
    import openpi.training.data_loader as _dl
    from openpi.policies import policy_config as _pc

    cfg = _config.get_config(a.config)
    if a.dataset:
        import dataclasses
        asset_id = cfg.data.assets.asset_id or cfg.data.repo_id          # the stats the checkpoint was trained with
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(
            cfg.data, repo_id=f"ende/franka_{a.dataset}",
            assets=dataclasses.replace(cfg.data.assets, asset_id=asset_id)))
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    ds = _dl.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    H = cfg.model.action_horizon
    # episode boundaries from the LeRobot column (cheap). The fallback walks every frame through ds[i], which decodes
    # the videos: minutes on the 13-episode set, 12+ minutes on the 278-episode phase set, so it is a last resort.
    hf = getattr(ds, "_dataset", None) or getattr(ds, "dataset", None)
    try:
        ep_col = np.asarray(hf.hf_dataset["episode_index"])
    except Exception:  # noqa: BLE001
        ep_col = np.asarray([int(ds[i]["episode_index"]) for i in range(len(ds))])
    episodes = sorted(set(int(e) for e in ep_col))
    if a.episodes:
        episodes = [int(e) for e in a.episodes.split(",")]
    print(f"config {a.config}, checkpoint {a.ckpt}, dataset {cfg.data.repo_id}, horizon {H}, episodes {episodes}, {a.frames_per_episode} frames each, "
          f"{'absolute targets' if a.absolute else f'velocities x {a.vel_scale}'}, {a.exec_steps} executed steps")
    policy = _pc.create_trained_policy(cfg, a.ckpt, repack_transforms=dc.repack_transforms)

    rows = []
    t0 = time.time()
    for e in episodes:
        idx = np.where(ep_col == e)[0]
        picks = np.linspace(idx[0], idx[-1] - H, a.frames_per_episode).astype(int)
        for i in picks:
            item = ds[int(i)]
            gt = np.asarray(item["action"], dtype=np.float64)[:H]          # (H, 8): DROID velocity x7, gripper
            obs = dict(item)                                                   # the repack wants "action" present too; the policy ignores it
            out = policy.infer(obs)
            pred = np.asarray(out["actions"], dtype=np.float64)[:H, :8]
            k = a.exec_steps
            q = np.asarray(item["observation.joint_position"], dtype=np.float64).reshape(-1)[:7]
            # cumulative joint displacement after each step, in rad, for both conventions
            if a.absolute:
                disp_p, disp_g = pred[:, :7] - q, gt[:, :7] - q
            else:
                disp_p, disp_g = a.vel_scale * np.cumsum(pred[:, :7], axis=0), a.vel_scale * np.cumsum(gt[:, :7], axis=0)
            inc_p, inc_g = np.diff(disp_p, axis=0, prepend=0.0), np.diff(disp_g, axis=0, prepend=0.0)
            step_err = np.abs(inc_p - inc_g).mean()                                    # rad per step
            disp_err = np.abs(disp_p[k - 1] - disp_g[k - 1])                               # rad over the executed steps
            disp_zero = np.abs(disp_g[k - 1])                                             # zero-motion baseline
            grip_err = np.abs(pred[:k, 7] - gt[:k, 7]).mean()
            cos = float(np.dot(disp_p[k - 1], disp_g[k - 1]) / (np.linalg.norm(disp_p[k - 1]) * np.linalg.norm(disp_g[k - 1]) + 1e-9))
            mag = float(np.linalg.norm(disp_p[k - 1]) / (np.linalg.norm(disp_g[k - 1]) + 1e-9))   # predicted / recorded motion size
            rows.append((e, int(i) - int(idx[0]), step_err, disp_err.mean(), disp_err.max(), disp_zero.mean(), grip_err, cos, mag))
            print(f"ep {e:2d} f {int(i) - int(idx[0]):4d}: step err {np.degrees(step_err):5.2f} deg/step | {k}-step displacement err mean {np.degrees(disp_err.mean()):5.2f} "
                  f"max {np.degrees(disp_err.max()):5.2f} deg (zero-motion {np.degrees(disp_zero.mean()):5.2f}) | direction cos {cos:+.2f} | gripper err {grip_err:.2f}", flush=True)
    R = np.array(rows)
    print("=" * 100)
    print(f"{len(R)} frames in {time.time() - t0:.0f} s")
    print(f"per-step joint error        mean {np.degrees(R[:, 2].mean()):.2f} deg/step")
    print(f"{a.exec_steps}-step displacement error mean {np.degrees(R[:, 3].mean()):.2f} deg (max over joints, mean {np.degrees(R[:, 4].mean()):.2f});  zero-motion baseline {np.degrees(R[:, 5].mean()):.2f} deg")
    print(f"direction cosine (pred vs recorded displacement) mean {R[:, 7].mean():+.2f}  (1 = same direction, 0 = unrelated)")
    print(f"gripper error mean {R[:, 6].mean():.3f}")
    print(f"predicted / recorded displacement magnitude median {np.median(R[:, 8]):.2f}  (1 = as decisive as the demo; < 1 = timid)")
    for e in episodes:
        Re = R[R[:, 0] == e]
        print(f"  ep {e:3d}: displacement err {np.degrees(Re[:, 3].mean()):5.2f} deg  cos {Re[:, 7].mean():+.2f}  magnitude {np.median(Re[:, 8]):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
