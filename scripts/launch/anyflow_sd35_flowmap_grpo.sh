#!/usr/bin/env bash
# Flow-Map GRPO on AnyFlow SD3.5-Medium, 8 GPUs.
#   TASK=ocr|pickscore|geneval|three_rewards bash scripts/launch/anyflow_sd35_flowmap_grpo.sh
# Extra arguments are forwarded to the trainer as --config.* overrides.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TASK="${TASK:-ocr}"
case "$TASK" in
  ocr|pickscore|geneval|three_rewards) ;;
  *) echo "TASK must be ocr, pickscore, geneval or three_rewards." >&2; exit 2 ;;
esac
CONFIG="${CONFIG:-anyflow_sd35_${TASK}_warmup10}"
# Paper checkpoints: OCR step 1000, PickScore step 1500, GenEval step 1220.
case "$TASK" in
  pickscore) DEFAULT_STEPS=1500 ;;
  geneval) DEFAULT_STEPS=1220 ;;
  *) DEFAULT_STEPS=1000 ;;
esac
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-$DEFAULT_STEPS}"

export SD35_PATH="${SD35_PATH:-stabilityai/stable-diffusion-3.5-medium}"
export ANYFLOW_SD35_LORA_DIR="${ANYFLOW_SD35_LORA_DIR:-$PWD/checkpoints/MeanFlowNFT_hf}"
export ANYFLOW_SD35_OUTPUT_ROOT="${ANYFLOW_SD35_OUTPUT_ROOT:-$PWD/logs/anyflow_sd35}"
if [[ -n "${RESUME_FROM:-}" ]]; then export ANYFLOW_SD35_RESUME_FROM="$RESUME_FROM"; fi
if [[ "$TASK" == geneval || "$TASK" == three_rewards ]]; then
  export GENEVAL_MMDET_CONFIG="${GENEVAL_MMDET_CONFIG:-$PWD/third_party/mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py}"
  export GENEVAL_MASK2FORMER_CHECKPOINT="${GENEVAL_MASK2FORMER_CHECKPOINT:-$PWD/checkpoints/geneval/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth}"
  export GENEVAL_SCORER_IMPL=default  # "scm_legacy" belongs to the sCM GenEval run only
  export GENEVAL_CLIP_CKPT="${GENEVAL_CLIP_CKPT:-$PWD/checkpoints/geneval/ViT-L-14.pt}"
fi
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "${ACCELERATE_BIN:-accelerate}" launch \
  --config_file scripts/accelerate_configs/multi_gpu.yaml \
  --num_processes 8 \
  --main_process_port "${MAIN_PROCESS_PORT:-29601}" \
  scripts/train_sd35.py --config "config/sd35.py:${CONFIG}" \
  --config.max_train_steps="$MAX_TRAIN_STEPS" "$@"
