#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ENV_NAME="${FLOWMAP_CONDA_ENV:-flow_grpo}"
ACCEL_CONFIG="${FLOWMAP_ACCEL_CONFIG:-scripts/accelerate_configs/multi_gpu.yaml}"
NUM_PROCESSES="${FLOWMAP_NUM_PROCESSES:-8}"
MAIN_PROCESS_PORT="${FLOWMAP_MAIN_PROCESS_PORT:-auto}"
RESUME_PATH="${RESUME_FROM:-${MEANFLOW_GRPO_RESUME_FROM:-}}"
LORA_INIT_PATH="${LORA_PATH:-${MEANFLOW_GRPO_LORA_PATH:-}}"

if [[ "${NUM_PROCESSES}" != "8" ]]; then
  echo "The formal MeanFlow OCR+PickScore GRPO config requires exactly 8 processes; got ${NUM_PROCESSES}." >&2
  exit 2
fi

if [[ -n "${RESUME_PATH}" && -n "${LORA_INIT_PATH}" ]]; then
  echo "RESUME_FROM and LORA_PATH cannot be combined; resume must use its own lora/ and training state." >&2
  exit 2
fi

export MEANFLOW_GRPO_RESUME_FROM="${RESUME_PATH}"
export MEANFLOW_GRPO_LORA_PATH="${LORA_INIT_PATH}"

if [[ -n "${RESUME_PATH}" ]]; then
  DEFAULT_CONFIG="config/meanflow_flux.py:ocr_pickscore_meanflow_flux_5step_bs3_group24_lr3e4_beta0_group48_resume_8gpu"
else
  DEFAULT_CONFIG="config/meanflow_flux.py:ocr_pickscore_meanflow_flux_5step_bs3_group24_lr3e4_beta0_group48_noresume_8gpu"
fi
CONFIG_NAME="${DEFAULT_CONFIG}"

if [[ "${MAIN_PROCESS_PORT}" == "auto" ]]; then
  MAIN_PROCESS_PORT="$(python3 - <<'PY_PORT'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY_PORT
)"
fi

cd "${REPO_ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Paper checkpoint: step 1000. MAX_TRAIN_STEPS=0 trains without a limit.
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-1000}"
ARGS=("--config.max_train_steps=${MAX_TRAIN_STEPS}")

printf "MeanFlow OCR+PickScore GRPO config: %s\n" "${CONFIG_NAME}" >&2
printf "Processes: %s\n" "${NUM_PROCESSES}" >&2
printf "Resume checkpoint: %s\n" "${RESUME_PATH:-none}" >&2
printf "Initial LoRA: %s\n" "${LORA_INIT_PATH:-none}" >&2

exec conda run --no-capture-output -n "${ENV_NAME}" accelerate launch \
  --config_file "${ACCEL_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  scripts/train_meanflow_flux.py \
  --config "${CONFIG_NAME}" \
  "${ARGS[@]}" \
  "$@"
