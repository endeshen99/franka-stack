#!/usr/bin/env python3
"""Append franka-stack's TrainConfigs to an openpi checkout (idempotent; re-run after `git pull` in openpi).
    python training/openpi/install_config.py ~/franka-pour-over/openpi
Appends training/openpi/franka_cube_configs.py to <openpi>/src/openpi/training/config.py after the `_CONFIGS_DICT`
line (the block extends `_CONFIGS` / `_CONFIGS_DICT`, so `scripts/train.py pi05_franka_cube_lora` and
`serve_policy.py policy:checkpoint --policy.config=pi05_franka_cube_lora` find it). Checks the names it relies on exist."""
import os, re, sys
openpi = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/franka-pour-over/openpi")
cfg = os.path.join(openpi, "src", "openpi", "training", "config.py")
block = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_cube_configs.py")).read()
src = open(cfg).read()
marker = "# ---- franka-stack: pi05 fine-tuning configs"
if marker in src:
    start, end = src.index(marker), src.index("# ---- end franka-stack ----") + len("# ---- end franka-stack ----\n")
    src = src[:start] + src[end:]
    print("replaced the earlier franka-stack block")
for name in ("class DataConfigFactory", "class AssetsConfig", "class ModelTransformFactory", "droid_policy", "weight_loaders",
             "pi0_config", "_optimizer", "_CONFIGS_DICT = {config.name: config for config in _CONFIGS}", "def get_config"):
    if name not in src:
        sys.exit(f"{cfg}: expected to find {name!r}; openpi changed, adapt franka_cube_configs.py")
anchor = "_CONFIGS_DICT = {config.name: config for config in _CONFIGS}\n"
src = src.replace(anchor, anchor + "\n\n" + block + "\n", 1)
open(cfg, "w").write(src)
print(f"installed into {cfg}; check with: cd {openpi} && uv run python -c \"from openpi.training import config as c; print(c.get_config('pi05_franka_cube_lora').data)\"")
