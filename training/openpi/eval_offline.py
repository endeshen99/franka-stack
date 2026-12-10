#!/usr/bin/env python3
"""Open-loop evaluation of a pi05 checkpoint on recorded frames (no robot): how far the sampled action chunk is from
the recorded actions. Run inside the openpi venv on the training box:

    cd $FS/openpi && uv run python $FS/franka-stack-training/openpi/eval_offline.py \
        --config pi05_franka_cube_lora --ckpt checkpoints/pi05_franka_cube_lora/cube_v1_lora/1500 \
        [--episodes 0,5,12] [--frames-per-episode 12] [--cpu]

Manifest mode (--frames <dir> --images <column> --dump <npz>): the sim-vs-real frame pairs instead of the dataset;
see run_manifest below.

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


# ------------------------------------------------------------------------------------------ manifest mode (sim gap)
# notes/sim_gap_spec.md phase B: run the policy on the frame pairs built by scripts/sim_twin_frames.py, any image
# column per camera, the recorded state and the task prompt, with fixed diffusion noise, and dump the chunks (and
# the vision-encoder embeddings) for scripts/sim_gap_report.py.
#
#   --frames logs/sim_gap/tune --images real --dump chunks/real_s0.npz --noise-seed 0
#   --frames logs/sim_gap/tune --images real@shift=-4,0 --dump chunks/real_shift_m4_0.npz      (pixel-shift control)
#   --frames logs/sim_gap/tune --images real+sim_base --dump chunks/swap_wrist.npz             (shoulder real, wrist sim)
#
# A column spec is "<col>" for both cameras or "<shoulder col>+<wrist col>"; "<col>@shift=dx,dy" shifts that
# camera's image by whole pixels (edge replicated).  --stub runs without openpi (a zero policy) to exercise the path.
CAMERA_KEYS = {"shoulder": "observation.images.exterior_image_1_left", "wrist": "observation.images.wrist_image_left"}
DEFAULT_PROMPT = "Pick up the small orange cube and place it on the black tape mark."


def parse_images(spec: str):
    """'real' | 'real+sim_base' | 'real@shift=-4,0+sim_base' -> {cam: (column, (dx, dy))}."""
    parts = spec.split("+")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2:
        raise SystemExit(f"--images: one column or '<shoulder>+<wrist>', got {spec!r}")
    out = {}
    for cam, part in zip(("shoulder", "wrist"), parts):
        col, shift = part, (0, 0)
        if "@shift=" in part:
            col, s = part.split("@shift=", 1)
            dx, dy = s.split(",")
            shift = (int(dx), int(dy))
        out[cam] = (col, shift)
    return out


def shifted(img, dx: int, dy: int):
    import numpy as np
    if dx == 0 and dy == 0:
        return img
    h, w = img.shape[:2]
    pad = np.pad(img, ((abs(dy), abs(dy)), (abs(dx), abs(dx)), (0, 0)), mode="edge")
    y0, x0 = abs(dy) - dy, abs(dx) - dx                      # positive dx moves the content right
    return pad[y0:y0 + h, x0:x0 + w]


def load_frames(frames_dir: str, limit: int = 0, phases: str = ""):
    import json
    rows = [json.loads(l) for l in open(os.path.join(frames_dir, "frames.jsonl"))]
    if phases:
        keep = set(phases.split(","))
        rows = [r for r in rows if r["phase"] in keep]
    return rows[:limit] if limit else rows


def build_obs(frames_dir: str, row, images, horizon: int, prompt: str):
    """The LeRobot-keyed observation the config's repack expects (same keys the torch dataset yields)."""
    import cv2
    import numpy as np
    obs = {}
    for cam, (col, shift) in images.items():
        path = os.path.join(frames_dir, row["images"][col][cam])
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(path)
        obs[CAMERA_KEYS[cam]] = shifted(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), *shift)
    obs["observation.joint_position"] = np.asarray(row["q"], dtype=np.float32)
    obs["observation.gripper_position"] = np.asarray([row["gripper_position"]], dtype=np.float32)
    obs["action"] = np.zeros((horizon, 8), dtype=np.float32)       # the repack maps it; the policy ignores it
    obs["prompt"] = prompt
    return obs


class _StubPolicy:
    """No openpi: zero actions plus a deterministic hash of the images as the 'embedding', to exercise the path."""
    def __init__(self, horizon: int) -> None:
        self.horizon = horizon

    def infer(self, obs, noise=None):
        """Small actions seeded by the image bytes, so different columns give different (but repeatable) chunks."""
        import zlib
        import numpy as np
        seed = zlib.crc32(obs[CAMERA_KEYS["shoulder"]].tobytes()) ^ zlib.crc32(obs[CAMERA_KEYS["wrist"]].tobytes())
        act = 0.3 * np.random.default_rng(seed).standard_normal((self.horizon, 32)).astype(np.float32)
        act[:, 7] = (act[:, 7] > 0).astype(np.float32)
        return {"actions": act}

    def embed(self, obs):
        import numpy as np
        out = {}
        for cam, key in CAMERA_KEYS.items():
            img = obs[key].astype(np.float32)
            small = img.reshape(4, img.shape[0] // 4, 4, img.shape[1] // 4, 3).mean(axis=(1, 3)).reshape(16, 3)
            out[cam] = {"mean": small.mean(axis=0), "grid": small}
        return out


def _policy_embeddings(policy, obs):
    """Pooled SigLIP tokens per camera through the policy's own input transform: {cam: {mean (D,), grid (16, D)}}."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from openpi.models import model as _model
    inputs = policy._input_transform(obs)
    inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
    observation = _model.Observation.from_dict(inputs)
    model = policy._model
    names = {"base_0_rgb": "shoulder", "left_wrist_0_rgb": "wrist"}
    out = {}
    for key, image in observation.images.items():
        if key not in names or not bool(np.asarray(observation.image_masks[key])[0]):
            continue
        tokens = np.asarray(model.PaliGemma.img(image, train=False), dtype=np.float32)[0]      # (n_tokens, D)
        n = int(round(tokens.shape[0] ** 0.5))
        grid = tokens.reshape(n, n, -1)
        g = n // 4
        pooled = grid[: g * 4, : g * 4].reshape(4, g, 4, g, -1).mean(axis=(1, 3)).reshape(16, -1)
        out[names[key]] = {"mean": tokens.mean(axis=0), "grid": pooled}
    return out


def run_manifest(a) -> int:
    import json
    import numpy as np
    images = parse_images(a.images)
    rows = load_frames(a.frames, a.limit, a.phases)
    meta = json.load(open(os.path.join(a.frames, "meta.json")))
    H = 15
    noise_mode = "none"
    if a.stub:
        policy, action_dim = _StubPolicy(H), 32
    else:
        import openpi.training.config as _config
        from openpi.policies import policy_config as _pc
        cfg = _config.get_config(a.config)
        dc = cfg.data.create(cfg.assets_dirs, cfg.model)
        H, action_dim = cfg.model.action_horizon, cfg.model.action_dim
        policy = _pc.create_trained_policy(cfg, a.ckpt, repack_transforms=dc.repack_transforms)
    import inspect
    takes_noise = "noise" in inspect.signature(policy.infer).parameters
    if a.noise_seed is not None:
        noise_mode = "infer(noise=)" if takes_noise else "policy._rng reseeded per frame"
    print(f"manifest {a.frames}: {len(rows)} frames, images {images}, horizon {H}, noise seed {a.noise_seed} ({noise_mode}), "
          f"embeddings {'on' if a.embed else 'off'}", flush=True)

    ids, actions, states, embeds = [], [], [], {}
    t0 = time.time()
    for k, row in enumerate(rows):
        obs = build_obs(a.frames, row, images, H, a.prompt)
        kwargs = {}
        if a.noise_seed is not None:
            seed = a.noise_seed * 1_000_003 + k                       # one fixed sample per (seed, frame)
            if takes_noise:
                kwargs["noise"] = np.random.default_rng(seed).standard_normal((H, action_dim)).astype(np.float32)
            else:
                import jax
                policy._rng = jax.random.key(seed)
        out = policy.infer(obs, **kwargs)
        act = np.asarray(out["actions"], dtype=np.float32)[:H, :8]
        ids.append(row["id"])
        actions.append(act)
        states.append(np.concatenate([row["q"], [row["gripper_position"]]]).astype(np.float32))
        if a.embed:
            try:
                emb = policy.embed(obs) if hasattr(policy, "embed") else _policy_embeddings(policy, obs)
                for cam, e in emb.items():
                    embeds.setdefault(f"embed_mean_{cam}", []).append(e["mean"].astype(np.float32))
                    embeds.setdefault(f"embed_grid_{cam}", []).append(e["grid"].astype(np.float16))
            except Exception as exc:  # noqa: BLE001 - the chunks are the main product; say why the embeddings are missing
                print(f"embeddings failed on {row['id']}: {exc!r}; --embed disabled", flush=True)
                a.embed, embeds = False, {}
        if k % 25 == 0:
            print(f"  {k + 1}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.dump)), exist_ok=True)
    np.savez_compressed(a.dump, ids=np.asarray(ids), actions=np.stack(actions), state=np.stack(states),
                        phase=np.asarray([r["phase"] for r in rows]), episode=np.asarray([r["episode"] for r in rows]),
                        frame=np.asarray([r["frame"] for r in rows]), **{k2: np.stack(v) for k2, v in embeds.items()})
    info = {"frames": os.path.abspath(a.frames), "images": a.images, "config": a.config, "ckpt": a.ckpt, "noise_seed": a.noise_seed,
            "noise_mode": noise_mode, "horizon": H, "n": len(ids), "embed": bool(embeds), "stub": a.stub,
            "frames_meta_built": meta.get("built"), "seconds": round(time.time() - t0, 1)}
    json.dump(info, open(os.path.splitext(a.dump)[0] + ".json", "w"), indent=1)
    print(f"wrote {a.dump}: {len(ids)} chunks ({time.time() - t0:.0f} s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_franka_cube_lora")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--episodes", default=None, help="comma-separated episode indices (default: all)")
    ap.add_argument("--frames-per-episode", type=int, default=8)
    ap.add_argument("--exec-steps", type=int, default=8, help="steps executed before the next replan (adapter: 8)")
    ap.add_argument("--vel-scale", type=float, default=0.2, help="rad per step per unit of DROID velocity (adapter)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--absolute", action="store_true", help="the action column holds absolute joint targets (q[t+1]), not DROID velocities")
    ap.add_argument("--dataset", default=None,
                    help="score on this dataset (name under $DATASETS, e.g. cube_v3_eval: held-out demos) instead of the one the config "
                         "trained on; the checkpoint's own norm stats are kept")
    ap.add_argument("--frames", default=None, help="manifest mode: a scripts/sim_twin_frames.py output dir (notes/sim_gap_spec.md B)")
    ap.add_argument("--images", default="real", help="manifest mode: image column(s), e.g. real, sim_base, real+sim_base, real@shift=-4,0")
    ap.add_argument("--dump", default=None, help="manifest mode: .npz for the per-frame chunks (+ .json run info)")
    ap.add_argument("--noise-seed", type=int, default=None, help="manifest mode: fixed diffusion noise per frame (same across columns)")
    ap.add_argument("--embed", action="store_true", help="manifest mode: also dump the pooled vision-encoder tokens per camera")
    ap.add_argument("--limit", type=int, default=0, help="manifest mode: first N frames only (smoke)")
    ap.add_argument("--phases", default="", help="manifest mode: comma-separated phases to keep")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--stub", action="store_true", help="manifest mode without openpi: zero actions, to exercise the path")
    a = ap.parse_args()
    if a.cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    if a.frames:
        if not a.dump:
            ap.error("--frames needs --dump")
        return run_manifest(a)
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
