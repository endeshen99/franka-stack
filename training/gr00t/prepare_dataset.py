#!/usr/bin/env python
"""GR00T side of the dataset (run inside the Isaac-GR00T venv on the training box):
    cd ~/franka-pour-over/Isaac-GR00T && uv run python ~/franka-pour-over/franka-stack-training/gr00t/prepare_dataset.py \
        ~/franka-pour-over/datasets/cube_v1_gr00t
1. writes meta/stats.json and meta/relative_stats.json with GR00T's own generators (the loader asserts stats.json
   exists; the fine-tune regenerates stale entries anyway),
2. opens the dataset with GR00T's LeRobot episode loader under the DROID embodiment config and prints one sample's
   keys/shapes, so a layout mistake shows here and not 10 minutes into training.
The dataset comes from scripts/episodes_to_lerobot.py --layout gr00t-droid (state/action 17 = eef_9d + gripper + joints)."""
import sys, json, os
root = sys.argv[1]
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.stats import generate_rel_stats, generate_stats
tag = EmbodimentTag.OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT
generate_stats(root)
generate_rel_stats(root, tag)
print("stats:", sorted(json.load(open(os.path.join(root, "meta", "stats.json"))).keys())[:6], "...")
print("relative_stats:", list(json.load(open(os.path.join(root, "meta", "relative_stats.json"))).keys()))
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS          # N1.7 (main of 2026-11-17)
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
cfg = MODALITY_CONFIGS[tag.value]
loader = LeRobotEpisodeLoader(root, modality_configs=cfg)                    # parses + validates modality.json against the config
print("loader ok: episodes", len(loader))
for getter in ("__getitem__", "get_episode", "load_episode"):
    fn = getattr(loader, getter, None)
    if fn is None:
        continue
    try:
        ep = fn(0)
    except Exception as exc:  # noqa: BLE001
        print(f"  {getter}(0): {type(exc).__name__}: {str(exc)[:160]}")
        continue
    if isinstance(ep, dict):
        print("  episode 0 keys:", {k: (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in list(ep.items())[:12]})
    else:
        print("  episode 0:", type(ep).__name__, getattr(ep, "shape", "") or (len(ep) if hasattr(ep, "__len__") else ""))
    break
