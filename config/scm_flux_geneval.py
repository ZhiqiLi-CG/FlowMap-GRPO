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


def general_ocr_scm_flux_5step_bs6_group24_lr1e4_beta0_save10():
    gpu_number = 4
    config = compressibility()
    config.dataset = os.path.join(os.getcwd(), "dataset/ocr")

    config.pretrained.model = os.environ.get(
        "REWARD_FLUX1_LITE_MODEL",
        "checkpoints/flux1lite",
    )
    config.pretrained.scm_checkpoint = os.environ.get(
        "REWARD_SCM_CHECKPOINT",
        "checkpoints/T2I-Distill/flux1lite_scm.pt",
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
    config.train.beta = 0.0
    config.train.learning_rate = 1e-4
    config.train.clip_range = 1e-4
    config.sample.global_std = True
    config.sample.same_latent = False
    config.train.ema = True
    config.mixed_precision = "bf16"
    config.use_lora = True
    config.activation_checkpointing = False
    # This config produces 2 optimizer/global steps per epoch, so save_freq=5 means one checkpoint every 10 steps.
    config.save_freq = 5
    config.eval_freq = 20
    config.skip_initial_eval = True
    config.num_checkpoint_limit = 5
    config.save_dir = "logs/ocr/scm-flux-5step-bs6-group24-lr1e4-beta0-save10step"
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
    return config


def geneval_scm_flux_8a100_5step_bs3_group24_lr3e4_beta0_group48_acc24_save5_eval1_frombase():
    gpu_number = 8
    config = general_ocr_scm_flux_5step_bs6_group24_lr1e4_beta0_save10()
    config.dataset = os.environ.get(
        "REWARD_GENEVAL_DATASET",
        "dataset/geneval",
    )
    config.reward_fn = {
        "geneval": 1.0,
    }
    config.prompt_fn = "geneval"
    config.resume_from = None

    config.sample.train_batch_size = 3
    config.sample.num_image_per_prompt = 24
    target_unique_prompts_per_epoch = 48
    config.sample.num_batches_per_epoch = int(
        target_unique_prompts_per_epoch
        / (gpu_number * config.sample.train_batch_size / config.sample.num_image_per_prompt)
    )
    if config.sample.num_batches_per_epoch % 2 != 0:
        config.sample.num_batches_per_epoch += 1
    config.sample.test_batch_size = 12

    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = max(config.sample.num_batches_per_epoch // 2, 1)
    config.train.learning_rate = 3e-4
    config.train.beta = 0.0
    config.train.clip_range = 1e-4
    config.activation_checkpointing = True
    config.sample.global_std = True
    config.sample.same_latent = False
    config.save_freq = 5
    config.eval_freq = 10
    config.save_freq_steps = 10
    config.eval_freq_steps = 1
    config.skip_initial_eval = True
    config.num_checkpoint_limit = 6
    config.max_train_steps = 0
    config.wandb_checkpoint_upload = ml_collections.ConfigDict()
    config.wandb_checkpoint_upload.enabled = False

    config.run_name = "reward"
    config.runtime_root = os.environ.get(
        "REWARD_RUNTIME_ROOT",
        "outputs/scm_geneval",
    )
    config.require_data_runtime = False
    config.logdir = f"{config.runtime_root}/accelerate_logs"
    config.save_dir = f"{config.runtime_root}/runs/geneval/scm-flux-8a100-5step-bs3-group24-lr3e4-beta0-group48-acc24-save5-eval1-frombase"
    config.pretrained.model = os.environ.get(
        "REWARD_FLUX1_LITE_MODEL",
        "checkpoints/flux1lite",
    )
    config.pretrained.scm_checkpoint = os.environ.get(
        "REWARD_SCM_CHECKPOINT",
        "checkpoints/T2I-Distill/flux1lite_scm.pt",
    )

    config.checkpoint_inference.enabled = False
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def geneval_scm_flux_16a100_5step_bs3_group24_lr3e4_beta0_group48_acc12_save5_eval1_frombase():
    gpu_number = 16
    config = geneval_scm_flux_8a100_5step_bs3_group24_lr3e4_beta0_group48_acc24_save5_eval1_frombase()

    target_unique_prompts_per_epoch = 48
    config.sample.num_batches_per_epoch = int(
        target_unique_prompts_per_epoch
        / (gpu_number * config.sample.train_batch_size / config.sample.num_image_per_prompt)
    )
    if config.sample.num_batches_per_epoch % 2 != 0:
        config.sample.num_batches_per_epoch += 1
    config.train.gradient_accumulation_steps = max(config.sample.num_batches_per_epoch // 2, 1)

    config.save_dir = f"{config.runtime_root}/runs/geneval/scm-flux-16a100-5step-bs3-group24-lr3e4-beta0-group48-acc12-save5-eval1-frombase"
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config

def geneval_scm_flux_8a100_5step_bs3_group24_lr3e4_beta0_group48_acc24_save5_eval10_frombase():
    config = geneval_scm_flux_8a100_5step_bs3_group24_lr3e4_beta0_group48_acc24_save5_eval1_frombase()
    config.save_freq = 5
    config.eval_freq = 10
    config.save_freq_steps = 10
    config.eval_freq_steps = 20
    config.save_dir = f"{config.runtime_root}/runs/geneval/scm-flux-8a100-5step-bs3-group24-lr3e4-beta0-group48-acc24-save5-eval10-frombase"
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config


def geneval_scm_flux_16a100_5step_bs3_group24_lr3e4_beta0_group48_acc12_save5_eval10_frombase():
    gpu_number = 16
    config = geneval_scm_flux_8a100_5step_bs3_group24_lr3e4_beta0_group48_acc24_save5_eval10_frombase()

    target_unique_prompts_per_epoch = 48
    config.sample.num_batches_per_epoch = int(
        target_unique_prompts_per_epoch
        / (gpu_number * config.sample.train_batch_size / config.sample.num_image_per_prompt)
    )
    if config.sample.num_batches_per_epoch % 2 != 0:
        config.sample.num_batches_per_epoch += 1
    config.train.gradient_accumulation_steps = max(config.sample.num_batches_per_epoch // 2, 1)

    config.save_dir = f"{config.runtime_root}/runs/geneval/scm-flux-16a100-5step-bs3-group24-lr3e4-beta0-group48-acc12-save5-eval10-frombase"
    config.checkpoint_inference.output_root = f"{config.save_dir}/checkpoint_compare"
    return config

