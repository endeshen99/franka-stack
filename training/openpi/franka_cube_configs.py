# ---- franka-stack: pi05 fine-tuning configs (appended to openpi's src/openpi/training/config.py by
# ---- training/openpi/install_config.py; everything below uses names that config.py already imports) ----
@dataclasses.dataclass(frozen=True)
class FrankaCubeDataConfig(DataConfigFactory):
    """franka-stack dataset from scripts/episodes_to_lerobot.py --layout openpi: DROID key names under LeRobot's
    observation.* columns, one exterior camera, 8-D state (7 joints + gripper 0..1) and 8-D action (DROID-normalised
    joint velocity + gripper target). Same data transforms as LeRobotDROIDDataConfig; the repack differs only in the
    column names and in having no exterior_image_2_left."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation.images.exterior_image_1_left",
                        "observation/wrist_image_left": "observation.images.wrist_image_left",
                        "observation/joint_position": "observation.joint_position",
                        "observation/gripper_position": "observation.gripper_position",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


# LoRA on both the PaliGemma backbone and the action expert (openpi's low-memory recipe), starting from pi05-DROID
# and REUSING its DROID norm stats (asset_id "droid" from the pi05_droid checkpoint): our actions are already in
# DROID's normalised joint-velocity space, so the pretrained action scale is kept. action_horizon 15 as served.
_FRANKA_CUBE_LORA_MODEL = pi0_config.Pi0Config(
    pi05=True, action_dim=32, action_horizon=15,
    paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
)
_FRANKA_CUBE_DATA = FrankaCubeDataConfig(
    repo_id="ende/franka_cube_v1",                      # $LEROBOT_HOME/ende/franka_cube_v1 on the training box
    base_config=DataConfig(prompt_from_task=True, action_sequence_keys=("action",)),   # our column is "action"
    assets=AssetsConfig(assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets", asset_id="droid"),
)
_FRANKA_CUBE_CONFIGS = [
    TrainConfig(
        name="pi05_franka_cube_lora",
        model=_FRANKA_CUBE_LORA_MODEL,
        data=_FRANKA_CUBE_DATA,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        freeze_filter=_FRANKA_CUBE_LORA_MODEL.get_freeze_filter(),
        ema_decay=None,                                  # off for LoRA (openpi's recipe)
        # schedule of Ende's pi05_libero_lora_moka (endeshen99/openpi, ~10 trajectories): openpi's default warms up
        # for 1000 steps and decays over 30k, which does not fit a 3000-step run
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=1.25e-5, decay_steps=3_000, decay_lr=1.25e-6),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        num_train_steps=3_000,                           # 13 episodes / 4550 frames: ~21 epochs at batch 32
        batch_size=32,
        log_interval=50,
        save_interval=500,
        keep_period=500,
        num_workers=4,
        wandb_enabled=False,
    ),
    TrainConfig(
        # the same data path without LoRA (full fine-tune of pi05-DROID): needs the 80 GB card or fsdp
        name="pi05_franka_cube_full",
        model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=15),
        data=_FRANKA_CUBE_DATA,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=3_000,
        batch_size=32,
        log_interval=50,
        save_interval=500,
        keep_period=500,
        num_workers=4,
        wandb_enabled=False,
    ),
]
_CONFIGS.extend(_FRANKA_CUBE_CONFIGS)
_CONFIGS_DICT.update({c.name: c for c in _FRANKA_CUBE_CONFIGS})
# ---- end franka-stack ----
