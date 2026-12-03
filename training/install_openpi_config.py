#!/usr/bin/env python3
"""Insert training/openpi_franka_cube_config.py into an openpi checkout's src/openpi/training/config.py.

    python training/install_openpi_config.py /path/to/openpi

Also rewrites the DROID repack so our LeRobot column names are found (upstream's LeRobotDROIDDataConfig expects the
flat keys of examples/droid/convert_droid_data_to_lerobot.py: exterior_image_1_left, joint_position, actions, ...;
scripts/episodes_to_lerobot.py writes the LeRobot-standard observation.images.* / observation.* / action). The
patched repack also drops exterior_image_2_left, which DroidInputs never reads and which we do not record. Idempotent.
"""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK_SRC = os.path.join(HERE, "openpi_franka_cube_config.py")
NAME = "pi05_droid_franka_cube_lora"

OLD_REPACK = '''                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )'''
NEW_REPACK = '''                _transforms.RepackTransform(
                    # franka-stack (scripts/episodes_to_lerobot.py): LeRobot-standard column names; the keys DroidInputs
                    # reads are exterior_image_1_left, wrist_image_left, joint_position, gripper_position (no exterior 2)
                    {
                        "observation/exterior_image_1_left": "observation.images.exterior_image_1_left",
                        "observation/wrist_image_left": "observation.images.wrist_image_left",
                        "observation/joint_position": "observation.joint_position",
                        "observation/gripper_position": "observation.gripper_position",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )'''


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    cfg = os.path.join(sys.argv[1], "src", "openpi", "training", "config.py")
    src = open(cfg).read()
    block = "".join(l for l in open(BLOCK_SRC).read().splitlines(keepends=True) if not l.startswith("#"))
    changed = False
    if OLD_REPACK in src:
        src = src.replace(OLD_REPACK, NEW_REPACK)
        changed = True
        print("repack: LeRobotDROIDDataConfig now reads franka-stack's column names")
    elif NEW_REPACK not in src:
        print("WARNING: LeRobotDROIDDataConfig's repack does not match upstream; edit it by hand (see NEW_REPACK)")
    if f'name="{NAME}"' in src:
        print(f"{NAME} already present")
    else:
        # right after the pi05_droid_finetune TrainConfig(...) entry: find its name, then the closing "    ),\n"
        m = re.search(r'name="pi05_droid_finetune"', src)
        if not m:
            print("ERROR: no pi05_droid_finetune entry; is this openpi main?")
            return 1
        end = src.index("\n    ),\n", m.end()) + len("\n    ),\n")
        src = src[:end] + block + src[end:]
        changed = True
        print(f"inserted {NAME} after pi05_droid_finetune")
    if changed:
        open(cfg, "w").write(src)
    print(f"ok: {cfg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
