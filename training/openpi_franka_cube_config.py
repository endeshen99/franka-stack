# openpi TrainConfig for LoRA fine-tuning pi05-DROID on franka-stack's cube_v1 LeRobot dataset.
#
# Paste this block into src/openpi/training/config.py inside the `_CONFIGS = [ ... ]` list (training/install_openpi_config.py
# does it, right after the upstream "pi05_droid_finetune" entry; works on upstream main and on endeshen99/openpi main).
# Lineage: upstream pi05_droid_finetune (model, weights, DROID norm stats) + the LoRA recipe of upstream
# pi0_libero_low_mem_finetune (lora variants, freeze filter, no EMA) + the schedule that worked for the user's
# pi05_libero_lora_moka (endeshen99/openpi: 2k steps, cosine 1.25e-5 -> 1.25e-6, clip 1.0, 10-trajectory-scale data).
#
# Dataset: data/lerobot/cube_v1 as written by scripts/episodes_to_lerobot.py (layout "openpi"): LeRobot v2.1, 15 Hz,
# observation.images.{exterior_image_1_left,wrist_image_left} 640x360, observation.joint_position [7],
# observation.gripper_position [1] (0 open .. 1 closed, DROID), action [8] = DROID joint velocity (7) + gripper target (1),
# task text in meta/tasks.jsonl (prompt_from_task). Put it at $HF_LEROBOT_HOME/local/franka_cube_v1 (openpi's lerobot
# pin resolves repo_id under HF_LEROBOT_HOME; no download is attempted for a directory that exists).
    TrainConfig(
        name="pi05_droid_franka_cube_lora",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,          # pi05 is trained with 32-dim actions (DROID's 8 are padded)
            action_horizon=16,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotDROIDDataConfig(
            repo_id="local/franka_cube_v1",
            base_config=DataConfig(
                prompt_from_task=True,
                action_sequence_keys=("action",),   # our column is "action" (LeRobot default), not DROID's "actions"
            ),
            assets=AssetsConfig(
                # reuse the original DROID norm stats (upstream's advice for small DROID-style datasets)
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None,             # off for LoRA (upstream low_mem recipe)
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=1.25e-5, decay_steps=3_000, decay_lr=1.25e-6),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        num_train_steps=3_000,      # 4550 frames x ~21 epochs at batch 32; checkpoints every 500 to pick from
        save_interval=500,
        keep_period=500,
        log_interval=50,
        num_workers=4,
        wandb_enabled=False,
    ),
