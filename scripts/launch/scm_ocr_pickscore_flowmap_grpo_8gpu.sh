#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
DEFAULT_NORESUME_CONFIG="config/scm_flux.py:ocr_pickscore_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_noresume"
DEFAULT_RESUME_CONFIG="config/scm_flux.py:ocr_pickscore_scm_flux_5step_bs3_group24_lr3e4_beta0_group48_8gpu_resume"

if [[ -z "${CONFIG:-}" ]]; then
  if [[ -n "${RESUME_FROM:-}" ]]; then
    CONFIG="${DEFAULT_RESUME_CONFIG}"
  else
    CONFIG="${DEFAULT_NORESUME_CONFIG}"
  fi
fi

if [[ -n "${RESUME_FROM:-}" && "${CONFIG}" != "${DEFAULT_RESUME_CONFIG}" ]]; then
  echo "RESUME_FROM requires the OCR+PickScore resume config: ${DEFAULT_RESUME_CONFIG}" >&2
  exit 2
fi

EXTERNAL_LORA_PATH="${LORA_PATH:-${SCM_GRPO_LORA_PATH:-}}"
if [[ -n "${RESUME_FROM:-}" && -n "${EXTERNAL_LORA_PATH}" ]]; then
  echo "RESUME_FROM cannot be combined with LORA_PATH or SCM_GRPO_LORA_PATH." >&2
  exit 2
fi
if [[ "${CONFIG}" == *_resume* && -n "${EXTERNAL_LORA_PATH}" ]]; then
  echo "A resume config cannot be combined with external LoRA initialization." >&2
  exit 2
fi

NPROC="${NPROC:-8}"
if [[ "${NPROC}" != "8" ]]; then
  echo "The formal sCM OCR+PickScore FlowMap-GRPO 8-GPU entry requires exactly 8 processes; got ${NPROC}." >&2
  exit 2
fi
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29501}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/hub}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PADDLE_HOME="${PADDLE_HOME:-${HOME}/.cache/paddle}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ -n "${RESUME_FROM:-}" ]]; then
  export SCM_GRPO_RESUME_FROM="${RESUME_FROM}"
fi
if [[ -n "${LORA_PATH:-}" ]]; then
  export SCM_GRPO_LORA_PATH="${LORA_PATH}"
fi

ARGS=()
# Paper checkpoint: step 1000. MAX_TRAIN_STEPS=0 trains without a limit.
ARGS+=("--config.max_train_steps=${MAX_TRAIN_STEPS:-1000}")

"${ACCELERATE_BIN}" launch \
  --config_file scripts/accelerate_configs/multi_gpu.yaml \
  --num_processes "${NPROC}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  scripts/train_scm_flux.py \
  --config "${CONFIG}" \
  "${ARGS[@]}" \
  "$@"
