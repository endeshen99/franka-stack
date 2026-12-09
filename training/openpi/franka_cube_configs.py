# ---- franka-stack: pi05 fine-tuning configs (appended to openpi's src/openpi/training/config.py by
# ---- training/openpi/install_config.py; everything below uses names that config.py already imports) ----
import os as _franka_os  # noqa: E402  (config.py itself does not import os)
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


# Freeze recipes, starting from pi05-DROID:
#   "openpi": openpi's LoRA default = PaliGemma LLM frozen with LoRA, action expert frozen with LoRA, and the SigLIP image
#             encoder trained in FULL (get_freeze_filter only covers ".*llm.*"); what the 2026-12-04 baseline ran.
#   "d":      the transfer-learning order: image encoder frozen, LLM LoRA, action expert trained in full (gemma_300m).
#   "g":      "openpi" with the action expert unfrozen: image encoder full, LLM LoRA, action expert full (gemma_300m).
#             D changed two things at once (encoder frozen + expert full) and lost on replay; G changes one.
# Norm stats: "droid" reuses pi05-DROID's (our velocity actions are in its units); own stats (AssetsConfig()) are
# computed by scripts/compute_norm_stats.py --config-name <name> and are REQUIRED for absolute joint targets.
_FRANKA_CUBE_LORA_MODEL = pi0_config.Pi0Config(
    pi05=True, action_dim=32, action_horizon=15,
    paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
)
_FRANKA_CUBE_D_MODEL = pi0_config.Pi0Config(
    pi05=True, action_dim=32, action_horizon=15,
    paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m",
)
_DROID_ASSETS = AssetsConfig(assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets", asset_id="droid")
_PI05_DROID_WEIGHTS = "gs://openpi-assets/checkpoints/pi05_droid/params"


def _franka_cube_config(name: str, dataset: str, *, freeze: str = "openpi", own_stats: bool = False,
                        steps: int = 2_000, batch_size: int = 32, peak_lr: float = 1.25e-5, warmup: int = 100,
                        init: str = _PI05_DROID_WEIGHTS, save_interval: int = 500) -> TrainConfig:
    """One fine-tuning config per (dataset, freeze recipe, norm stats). repo_id ende/franka_<dataset> is the symlink
    finetune_pi05.sh makes under $HF_LEROBOT_HOME/ende/ for $DATASET. ``init``: the params dir the run starts from
    (pi05-DROID, or one of our own checkpoints for a warm start in the correction loop)."""
    if freeze == "d":
        model = _FRANKA_CUBE_D_MODEL
        freeze_filter = nnx.Any(model.get_freeze_filter(), nnx.PathContains("img"))   # + freeze the image encoder
    elif freeze == "g":
        model = _FRANKA_CUBE_D_MODEL                     # action expert without LoRA: get_freeze_filter leaves it trainable
        freeze_filter = model.get_freeze_filter()
    elif freeze == "openpi":
        model = _FRANKA_CUBE_LORA_MODEL
        freeze_filter = model.get_freeze_filter()
    else:
        raise ValueError(f"unknown freeze recipe {freeze!r}")
    return TrainConfig(
        name=name,
        model=model,
        data=FrankaCubeDataConfig(
            repo_id=f"ende/franka_{dataset}",
            base_config=DataConfig(prompt_from_task=True, action_sequence_keys=("action",)),   # our column is "action"
            assets=AssetsConfig() if own_stats else _DROID_ASSETS,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(init),
        freeze_filter=freeze_filter,
        ema_decay=None,                                  # off for LoRA (openpi's recipe)
        # schedule of Ende's pi05_libero_lora_moka (endeshen99/openpi, ~10 trajectories): openpi's default warms up
        # for 1000 steps and decays over 30k, which does not fit a short run
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=warmup, peak_lr=peak_lr, decay_steps=steps, decay_lr=peak_lr / 10),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        num_train_steps=steps,
        batch_size=batch_size,
        log_interval=50,
        save_interval=save_interval,
        keep_period=save_interval,
        num_workers=4,
        wandb_enabled=False,
    )


_FRANKA_CUBE_CONFIGS = [
    # the 2026-12-04 baseline: 15 Hz DROID velocities, openpi freeze default, DROID stats, 3000 steps
    _franka_cube_config("pi05_franka_cube_lora", "cube_v1", steps=3_000),
    # D: freeze order fixed (image encoder frozen, LLM LoRA, action expert full), same data
    _franka_cube_config("pi05_franka_cube_d", "cube_v1", freeze="d"),
    # B: 5 Hz velocities (every third frame; DROID units and stats still apply, the velocities are 3x larger)
    _franka_cube_config("pi05_franka_cube_5hz", "cube_v1_5hz"),
    _franka_cube_config("pi05_franka_cube_5hz_d", "cube_v1_5hz", freeze="d"),
    # C: absolute joint targets (q[t+1]) with own norm stats
    _franka_cube_config("pi05_franka_cube_abs", "cube_v1_abs", own_stats=True),
    _franka_cube_config("pi05_franka_cube_abs_d", "cube_v1_abs", freeze="d", own_stats=True),
    # F: the baseline recipe at double the learning rate
    _franka_cube_config("pi05_franka_cube_lr2x", "cube_v1", peak_lr=2.5e-5),
    # G (2026-12-04): F with the action expert trained in full (F hovers over the cube on the arm and in sim: the part
    # that produces motion gets the capacity to learn the descent; the 2B VLM stays on LoRA)
    _franka_cube_config("pi05_franka_cube_g", "cube_v1", freeze="g", peak_lr=2.5e-5),
    # H: F's recipe on the phase-windowed demos (scripts/segment_phases.py + episodes_to_lerobot.py --windows): the 13
    # whole episodes under the task prompt plus goal-labelled phase windows ("Grasp the small orange cube." ...)
    _franka_cube_config("pi05_franka_cube_h", "cube_v1_phases", peak_lr=2.5e-5),
    # DROID co-training: F's recipe on cube_v1 repeated 7x + 100 DROID episodes (about 50/50 by frames), built by
    # training/droid_mix.py on the box (DROID actions recomputed as (q[t+1]-q[t])/0.2 to match the cube convention)
    _franka_cube_config("pi05_franka_cube_mix", "cube_v1_droidmix", peak_lr=2.5e-5),
    # Own normalisation stats (2026-12-04 evening finding: DROID's action quantiles are 5-10x wider than ours, so every
    # run above trained on actions squashed into the inner tenth of the normalised range; the corrections into the inner
    # few percent). Same recipes, stats computed from the dataset itself (NORM_STATS=1 in finetune_pi05.sh).
    _franka_cube_config("pi05_franka_cube_own", "cube_v1", peak_lr=2.5e-5, own_stats=True),                 # run 1: F recipe
    _franka_cube_config("pi05_franka_cube_own_v2", "cube_v2", peak_lr=2.5e-5, own_stats=True),              # run 2: + corrections
    _franka_cube_config("pi05_franka_cube_own_g", "cube_v2", peak_lr=2.5e-5, own_stats=True, freeze="g"),   # run 3: head unfrozen
    _franka_cube_config("pi05_franka_cube_own_lr1", "cube_v2", peak_lr=1.25e-5, own_stats=True),            # run 4: original lr
    # 2026-12-09, cube_v3: run 3's recipe on the 2026-12-08 collection: 63 demos (49 on the marker + 14 with the cube
    # spread up to 10 cm around it) + the 13 correction episodes of cube_v2, clutch pauses and standstills trimmed
    # (converter --trim-clutch --trim-still); 4 demos held out as cube_v3_eval (eval_offline.py --dataset). Five times
    # run 3's frames, so 4000 steps with a checkpoint every 1000 and the held-out replay picks the step.
    _franka_cube_config("pi05_franka_cube_v3", "cube_v3", peak_lr=2.5e-5, own_stats=True, freeze="g", steps=4_000, save_interval=1_000),
    # the same on the 49 marker-spot demos only (+ corrections): does the position variation help or cost at the marker?
    _franka_cube_config("pi05_franka_cube_v3_marker", "cube_v3_marker", peak_lr=2.5e-5, own_stats=True, freeze="g", steps=3_000, save_interval=1_000),
    # correction loop (training/README.md section 7): the baseline recipe warm-started from one of our checkpoints on
    # the merged demos + corrections dataset; both come from the environment so each round is a change of two
    # variables, not a new config: FRANKA_CUBE_INIT=<checkpoint>/params (default: pi05-DROID, i.e. a cold start),
    # FRANKA_CUBE_DATASET=<dataset> (default cube_v2). 1000 steps, 50-step warmup, a checkpoint every 250
    _franka_cube_config("pi05_franka_cube_warm", _franka_os.environ.get("FRANKA_CUBE_DATASET", "cube_v2"), steps=1_000, warmup=50,
                        init=_franka_os.environ.get("FRANKA_CUBE_INIT", _PI05_DROID_WEIGHTS), save_interval=250),
    # E: 5 Hz + absolute targets (own norm stats)
    _franka_cube_config("pi05_franka_cube_5hz_abs", "cube_v1_5hz_abs", own_stats=True),
    _franka_cube_config("pi05_franka_cube_5hz_abs_d", "cube_v1_5hz_abs", freeze="d", own_stats=True),
    TrainConfig(
        # the same data path without LoRA (full fine-tune of pi05-DROID): needs the 80 GB card or fsdp
        name="pi05_franka_cube_full",
        model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=15),
        data=FrankaCubeDataConfig(repo_id="ende/franka_cube_v1",
                                  base_config=DataConfig(prompt_from_task=True, action_sequence_keys=("action",)),
                                  assets=_DROID_ASSETS),
        weight_loader=weight_loaders.CheckpointWeightLoader(_PI05_DROID_WEIGHTS),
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
