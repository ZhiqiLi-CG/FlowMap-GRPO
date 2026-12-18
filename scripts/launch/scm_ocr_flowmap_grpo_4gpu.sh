#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
DEFAULT_NORESUME_CONFIG="config/scm_flux.py:general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_noresume"
DEFAULT_RESUME_CONFIG="config/scm_flux.py:general_ocr_scm_flux_5step_bs6_group24_lr3e4_beta0_group48_resume460"
if [[ -z "${CONFIG:-}" ]]; then
  if [[ -n "${RESUME_FROM:-}" ]]; then
    CONFIG="${DEFAULT_RESUME_CONFIG}"
  else
    CONFIG="${DEFAULT_NORESUME_CONFIG}"
  fi
fi
EXTERNAL_LORA_PATH=""
if [[ -n "${LORA_PATH:-}" ]]; then
  EXTERNAL_LORA_PATH="${LORA_PATH}"
elif [[ -n "${SCM_GRPO_LORA_PATH:-}" ]]; then
  EXTERNAL_LORA_PATH="${SCM_GRPO_LORA_PATH}"
fi
if [[ -n "${RESUME_FROM:-}" && -n "${EXTERNAL_LORA_PATH}" ]]; then
  echo "RESUME_FROM cannot be used together with LORA_PATH or SCM_GRPO_LORA_PATH; resume checkpoints cannot be combined with external LoRA initialization." >&2
  exit 2
fi
if [[ "${CONFIG}" == *_resume* && -n "${EXTERNAL_LORA_PATH}" ]]; then
  echo "resume configs cannot be combined with external LoRA initialization; unset LORA_PATH and SCM_GRPO_LORA_PATH." >&2
  exit 2
fi
NPROC="${NPROC:-4}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29501}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/hub}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PADDLE_HOME="${PADDLE_HOME:-${HOME}/.cache/paddle}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ -n "${RESUME_FROM:-}" ]]; then
  case "${CONFIG}" in
    *resume610*) export SCM_GRPO_RESUME610_PATH="${RESUME_FROM}" ;;
    *resume460*) export SCM_GRPO_RESUME460_PATH="${RESUME_FROM}" ;;
    *)
      echo "RESUME_FROM requires a resume config. Set CONFIG=${DEFAULT_RESUME_CONFIG} or use the default no-resume run without RESUME_FROM." >&2
      exit 2
      ;;
  esac
fi
if [[ -n "${LORA_PATH:-}" ]]; then
  export SCM_GRPO_LORA_PATH="${LORA_PATH}"
fi

# Paper checkpoint: step 700. MAX_TRAIN_STEPS=0 trains without a limit.
"${ACCELERATE_BIN}" launch \
  --config_file scripts/accelerate_configs/multi_gpu.yaml \
  --num_processes "${NPROC}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  scripts/train_scm_flux.py \
  --config "${CONFIG}" \
  --config.max_train_steps="${MAX_TRAIN_STEPS:-700}" \
  "$@"
