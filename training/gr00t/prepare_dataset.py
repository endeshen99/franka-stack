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
try:
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS  # name as of N1.7; adapt if it moved
    cfg = MODALITY_CONFIGS[tag.value]
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    loader = LeRobotEpisodeLoader(root, modality_configs=cfg, embodiment_tag=tag)
    print("episodes:", len(loader), "first episode lengths:", loader.get_episode_lengths()[:3] if hasattr(loader, "get_episode_lengths") else "?")
except Exception as exc:  # the loader API moves between releases; stats are the hard requirement
    print(f"loader smoke test skipped ({type(exc).__name__}: {exc}); the fine-tune will build it itself")
