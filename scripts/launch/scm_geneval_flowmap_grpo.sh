#!/usr/bin/env bash
# Flow-Map GRPO on FLUX.1-lite sCM with the GenEval reward.
# The paper run used 16 GPUs (NPROC=16, on two nodes); NPROC=8 (default) runs the same epoch on 8 GPUs:
# 1152 rollouts and 2 optimizer steps per epoch in both. The *_eval1_* entries of the config file evaluate
# after every optimizer step and are for short tests.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

NPROC="${NPROC:-8}"
case "$NPROC" in
  8) DEFAULT_CONFIG="config/scm_flux_geneval.py:geneval_scm_flux_8a100_5step_bs3_group24_lr3e4_beta0_group48_acc24_save5_eval10_frombase" ;;
  16) DEFAULT_CONFIG="config/scm_flux_geneval.py:geneval_scm_flux_16a100_5step_bs3_group24_lr3e4_beta0_group48_acc12_save5_eval10_frombase" ;;
  *) echo "NPROC must be 8 or 16; the config fixes the batches per epoch for that number of processes." >&2; exit 2 ;;
esac
CONFIG="${CONFIG:-$DEFAULT_CONFIG}"

export REWARD_FLUX1_LITE_MODEL="${REWARD_FLUX1_LITE_MODEL:-$PWD/checkpoints/flux1lite}"
export REWARD_SCM_CHECKPOINT="${REWARD_SCM_CHECKPOINT:-$PWD/checkpoints/T2I-Distill/flux1lite_scm.pt}"
export REWARD_GENEVAL_DATASET="${REWARD_GENEVAL_DATASET:-$PWD/dataset/geneval}"
export REWARD_RUNTIME_ROOT="${REWARD_RUNTIME_ROOT:-$PWD/outputs/scm_geneval}"
export GENEVAL_MMDET_CONFIG="${GENEVAL_MMDET_CONFIG:-$PWD/third_party/mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py}"
export GENEVAL_MASK2FORMER_CHECKPOINT="${GENEVAL_MASK2FORMER_CHECKPOINT:-$PWD/checkpoints/geneval/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth}"
export GENEVAL_CLIP_CKPT="${GENEVAL_CLIP_CKPT:-$PWD/checkpoints/geneval/ViT-L-14.pt}"
# The scorer this run was trained with; see docs/CONSISTENCY.md. "default" selects flow_grpo/geneval_scorer.py.
export GENEVAL_SCORER_IMPL="${GENEVAL_SCORER_IMPL:-scm_legacy}"
export GENEVAL_COLOR_NUM_WORKERS="${GENEVAL_COLOR_NUM_WORKERS:-0}"
export GENEVAL_REWARD_BATCH_SIZE="${GENEVAL_REWARD_BATCH_SIZE:-64}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Paper checkpoint: step 1000. MAX_TRAIN_STEPS=0 trains without a limit.
exec "${ACCELERATE_BIN:-accelerate}" launch \
  --config_file scripts/accelerate_configs/multi_gpu.yaml \
  --num_processes "$NPROC" \
  --main_process_port "${MAIN_PROCESS_PORT:-29591}" \
  scripts/train_scm_flux_geneval.py \
  --config "$CONFIG" --config.max_train_steps="${MAX_TRAIN_STEPS:-1000}" "$@"
