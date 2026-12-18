import ml_collections
import imp
import os

base = imp.load_source("base", os.path.join(os.path.dirname(__file__), "base.py"))

def compressibility():
    config = base.get_config()

    config.pretrained.model = "stabilityai/stable-diffusion-3.5-medium"
    config.dataset = os.path.join(os.getcwd(), "dataset/pickscore")

    config.use_lora = True

    config.sample.batch_size = 8
    config.sample.num_batches_per_epoch = 4

    config.train.batch_size = 4
    config.train.gradient_accumulation_steps = 2

    # prompting
    config.prompt_fn = "general_ocr"

    # rewards
    config.reward_fn = {"jpeg_compressibility": 1}
    config.per_prompt_stat_tracking = True
    return config


def get_config(name):
    return globals()[name]()


def _env_path(name, default):
    return os.path.expanduser(os.environ.get(name, default))


def _env_optional_path(name):
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    return os.path.expanduser(value)


def _scm_ocr_output_root():
    return _env_path("FLOWMAP_GRPO_OUTPUT_ROOT", "logs/ocr")


def _scm_ocr_save_dir(run_dir):
    return os.path.join(_scm_ocr_output_root(), run_dir)


def _scm_pickscore_output_root():
    return _env_path("FLOWMAP_GRPO_OUTPUT_ROOT", "logs/pickscore")


def _scm_pickscore_save_dir(run_dir):
    return os.path.join(_scm_pickscore_output_root(), run_dir)


def general_ocr_scm_flux_5step_bs6_group24_lr1e4_beta0_save10():
    gpu_number = 4
    config = compressibility()
    config.dataset = os.path.join(os.getcwd(), "dataset/ocr")

    config.pretrained.model = _env_path("SCM_FLUX_MODEL_PATH", "Freepik/flux.1-lite-8B")
    config.pretrained.scm_checkpoint = _env_path(
        "SCM_CHECKPOINT_PATH",
        os.path.join("checkpoints", "T2I-Distill", "flux1lite_scm.pt"),
    )

    config.sample.num_steps = 5
    config.sample.num_train_steps = 4
    config.sample.eval_num_steps = 5
    config.sample.guidance_scale = 3.5
    config.sample.eval_guidance_scale = 3.5
    config.sample.sigma_data = 0.5
    config.sample.max_sequence_length = 256

    config.resolution = 512
    config.sample.train_batch_size = 6
    config.sample.num_image_per_prompt = 24
    target_unique_prompts_per_epoch = 16
    config.sample.num_batches_per_epoch = int(
        target_unique_prompts_per_epoch
        / (gpu_number * config.sample.train_batch_size / config.sample.num_image_per_prompt)
    )
    if config.sample.num_batches_per_epoch % 2 != 0:
        config.sample.num_batches_per_epoch += 1
    config.sample.test_batch_size = 4

    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = max(config.sample.num_batches_per_epoch // 2, 1)
    config.train.num_inner_epochs = 1
    config.train.lora_path = _env_optional_path("SCM_GRPO_LORA_PATH")
    config.train.beta = 0.0
    config.train.learning_rate = 1e-4
    config.train.clip_range = 1e-4
    config.sample.global_std = True
    config.sample.same_latent = False
    config.train.ema = True
    config.eval_raw = True
    config.mixed_precision = "bf16"
    config.use_lora = True
    config.activation_checkpointing = False
    # This config produces 2 optimizer/global steps per epoch, so save_freq=5 means one checkpoint every 10 steps.
    config.save_freq = 5
    config.eval_freq = 10
    config.skip_initial_eval = True
    config.num_checkpoint_limit = 5
    # Checkpoints at multiples of this many optimizer steps are kept forever, outside the rolling limit above.
    config.permanent_save_freq_steps = 50
    config.save_dir = _scm_ocr_save_dir("scm-flux-5step-bs6-group24-lr1e4-beta0-save10step")
    config.reward_fn = {
        "ocr": 1.0,
    }
    config.prompt_fn = "general_ocr"
    config.per_prompt_stat_tracking = True

    config.checkpoint_inference = ml_collections.ConfigDict()
    config.checkpoint_inference.enabled = True
    config.checkpoint_inference.skip_initial = True
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    config.checkpoint_inference.steps = config.sample.num_steps
    config.checkpoint_inference.guidance_scale = config.sample.guidance_scale
    config.checkpoint_inference.max_sequence_length = config.sample.max_sequence_length
    config.checkpoint_inference.height = config.resolution
    config.checkpoint_inference.width = config.resolution
    config.checkpoint_inference.force = True
    config.checkpoint_inference.skip_ocr = False
    # Final optimizer step; 0 trains without a limit. The launch scripts set the paper's step.
    config.max_train_steps = 0
    return config


def _apply_scm_ocr_group48_main_schedule(config):
    gpu_number = 4

    # Match Flow-GRPO Flux rollout statistics while keeping per-GPU batch size fixed at 6.
    target_unique_prompts_per_epoch = 48
    config.sample.num_batches_per_epoch = int(
        target_unique_prompts_per_epoch
        / (gpu_number * config.sample.train_batch_size / config.sample.num_image_per_prompt)
    )
    if config.sample.num_batches_per_epoch % 2 != 0:
        config.sample.num_batches_per_epoch += 1
    config.train.gradient_accumulation_steps = max(config.sample.num_batches_per_epoch // 2, 1)
    config.train.learning_rate = 3e-4

    # Full eval every 10 epochs; checkpoint compare follows save_freq every 5 epochs.
    config.save_freq = 5
    config.eval_freq = 10
    return config


def general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume():
    config = general_ocr_scm_flux_5step_bs6_group24_lr1e4_beta0_save10()
    config = _apply_scm_ocr_group48_main_schedule(config)
    config.resume_from = None
    config.run_name = "scm_ocr_flowmap_grpo_main_noresume"
    config.save_dir = _scm_ocr_save_dir("scm-flux-5step-bs6-group24-lr3e4-beta0-group48-noresume-save5-eval10")
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def pickscore_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume():
    config = general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume()
    config.dataset = _env_path("FLOWMAP_PICKSCORE_DATASET", os.path.join(os.getcwd(), "dataset/pickscore"))
    config.reward_fn = {"pickscore": 1.0}
    config.run_name = "scm_pickscore_flowmap_grpo_main_noresume"
    config.save_dir = _scm_pickscore_save_dir(
        "scm-flux-5step-bs6-group24-lr3e4-beta0-group48-noresume-save5-eval10"
    )
    config.activation_checkpointing = True
    config.checkpoint_inference.enabled = False
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def pickscore_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_resume():
    config = pickscore_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume()
    resume_from = _env_optional_path("SCM_GRPO_RESUME_FROM")
    if resume_from is None:
        raise ValueError("SCM_GRPO_RESUME_FROM is required by the PickScore resume config")
    config.resume_from = resume_from
    config.run_name = "scm_pickscore_flowmap_grpo_main_resume"
    config.save_dir = _scm_pickscore_save_dir(
        "scm-flux-5step-bs6-group24-lr3e4-beta0-group48-resume-save5-eval10"
    )
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_resume460():
    config = general_ocr_scm_flux_5step_bs6_group24_lr1e4_beta0_save10()
    config = _apply_scm_ocr_group48_main_schedule(config)
    config.resume_from = _env_path(
        "SCM_GRPO_RESUME460_PATH",
        os.path.join(
            _scm_ocr_save_dir("scm-flux-5step-bs6-group24-lr1e4-beta0-save10step"),
            "checkpoints",
            "checkpoint-460",
        ),
    )
    config.save_dir = _scm_ocr_save_dir("scm-flux-5step-bs6-group24-lr3e4-beta0-group48-resume460-save5-eval10")
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config

def general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_resume610():
    config = general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_resume460()
    config.resume_from = _env_path(
        "SCM_GRPO_RESUME610_PATH",
        os.path.join(
            _scm_ocr_save_dir("scm-flux-5step-bs6-group24-lr3e4-beta0-group48-resume460-save5-eval10"),
            "checkpoints",
            "checkpoint-610",
        ),
    )
    config.save_dir = _scm_ocr_save_dir("scm-flux-5step-bs6-group24-lr3e4-beta0-group48-resume610-save5-eval10")
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def _env_float(name, default):
    value = os.environ.get(name, "").strip()
    return float(value) if value else default


def _scm_ocr_pickscore_save_dir(run_dir):
    return os.path.join(_env_path("FLOWMAP_GRPO_OUTPUT_ROOT", "logs/ocr_pickscore"), run_dir)


def _configure_prompt_sets(config):
    """PickScore test prompts for the full eval and, unless FLOWMAP_PROMPT_MIX_OCR_FRACTION is 1, PickScore
    training prompts mixed into the rollouts. Returns the run-name tag."""
    pickscore_dataset = _env_path("FLOWMAP_PICKSCORE_DATASET", os.path.join(os.getcwd(), "dataset/pickscore"))
    # Full eval scores PickScore on its own test prompts (2048), as the paper protocol does; the OCR test prompts
    # keep an extra PickScore reading under eval_reward_pickscore_ocr_prompts.
    config.eval_pickscore_dataset = pickscore_dataset
    ocr_fraction = _env_float("FLOWMAP_PROMPT_MIX_OCR_FRACTION", 0.5)
    if not 0.0 < ocr_fraction <= 1.0:
        raise ValueError(f"FLOWMAP_PROMPT_MIX_OCR_FRACTION must be in (0, 1]; got {ocr_fraction}.")
    if ocr_fraction >= 1.0:
        return ""  # OCR prompts only, the setup of the first OCR70/PickScore30 runs
    # Training prompts: OCR + PickScore. A PickScore-prompt group has no OCR target, so it is ranked by PickScore
    # alone with the weight renormalised to 1; the reward weights act inside OCR-prompt groups.
    config.train_prompt_mix = ml_collections.ConfigDict()
    config.train_prompt_mix.pickscore_dataset = pickscore_dataset
    config.train_prompt_mix.ocr_fraction = ocr_fraction
    config.train_prompt_mix.seed = 0
    return f"_mixprompt{int(round(ocr_fraction * 100))}"


def _scm_ocr_pickscore_mix_tag(config):
    ocr_weight = _env_float("FLOWMAP_MIX_OCR_WEIGHT", 0.7)
    if not 0.0 < ocr_weight < 1.0:
        raise ValueError(f"FLOWMAP_MIX_OCR_WEIGHT must be strictly between 0 and 1; got {ocr_weight}.")
    ocr_percent = int(round(ocr_weight * 100))
    config.reward_fn = {"ocr": ocr_percent / 100, "pickscore": (100 - ocr_percent) / 100}

    # OCR is in [0, 1] and raw PickScore logits are around 20, so each component is normalised on the
    # gathered rollout batch before the weighted sum. See flow_grpo/reward_mixing.py for the modes.
    config.reward_mix = ml_collections.ConfigDict()
    config.reward_mix.mode = os.environ.get("FLOWMAP_REWARD_MIX_MODE", "").strip() or "within_group"
    config.reward_mix.eps = 1e-6

    mix_tag = f"ocr{ocr_percent}_pick{100 - ocr_percent}"
    if config.reward_mix.mode != "within_group":
        mix_tag += f"_{config.reward_mix.mode}"
    return mix_tag + _configure_prompt_sets(config)


def ocr_pickscore_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume():
    # OCR prompts stay the task: each one quotes the target text that the OCR reward parses.
    config = general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume()
    mix_tag = _scm_ocr_pickscore_mix_tag(config)
    config.run_name = f"scm_ocr_pickscore_flowmap_grpo_{mix_tag}_noresume"
    config.save_dir = _scm_ocr_pickscore_save_dir(
        f"scm-flux-5step-bs6-group24-lr3e4-beta0-group48-{mix_tag}-noresume-save5-eval10"
    )
    # Same choice as the PickScore branch: the PickScore scorer takes GPU memory next to the rollout.
    config.activation_checkpointing = True
    # Final optimizer step; 0 keeps the open-ended run of the single-reward configs.
    config.max_train_steps = 0
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def ocr_pickscore_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_resume():
    config = ocr_pickscore_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume()
    resume_from = _env_optional_path("SCM_GRPO_RESUME_FROM")
    if resume_from is None:
        raise ValueError("SCM_GRPO_RESUME_FROM is required by the OCR+PickScore resume config")
    config.resume_from = resume_from
    config.run_name = config.run_name.replace("_noresume", "_resume")
    config.save_dir = config.save_dir.replace("-noresume-", "-resume-")
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def _apply_scm_8gpu_schedule(config):
    # 8 processes x 3 images form one 24-image prompt group per rollout batch, as 4 x 6 does in the 4-GPU
    # entries: 48 groups and two optimizer steps per epoch in both.
    config.sample.train_batch_size = 3
    config.train.batch_size = 3
    config.sample.test_batch_size = 2
    config.sample.num_batches_per_epoch = 48
    config.train.gradient_accumulation_steps = 24
    config.run_name = f"{config.run_name}_8gpu"
    config.save_dir = config.save_dir.replace("-bs6-", "-bs3-8gpu-")
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def _scm_8gpu_resume(config, task):
    resume_from = _env_optional_path("SCM_GRPO_RESUME_FROM")
    if resume_from is None:
        raise ValueError(f"SCM_GRPO_RESUME_FROM is required by the {task} resume config")
    config.resume_from = resume_from
    config.run_name = config.run_name.replace("_noresume", "_resume")
    config.save_dir = config.save_dir.replace("-noresume-", "-resume-")
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def general_ocr_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_noresume():
    return _apply_scm_8gpu_schedule(general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume())


def general_ocr_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_resume():
    return _scm_8gpu_resume(general_ocr_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_noresume(), "OCR")


def pickscore_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_noresume():
    return _apply_scm_8gpu_schedule(pickscore_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume())


def pickscore_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_resume():
    return _scm_8gpu_resume(pickscore_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_noresume(), "PickScore")


def ocr_pickscore_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_noresume():
    return _apply_scm_8gpu_schedule(ocr_pickscore_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume())


def ocr_pickscore_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_resume():
    return _scm_8gpu_resume(
        ocr_pickscore_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_noresume(), "OCR+PickScore"
    )
