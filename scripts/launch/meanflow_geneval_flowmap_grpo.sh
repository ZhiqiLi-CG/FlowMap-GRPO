#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

NPROC="${NPROC:-8}"
case "$NPROC" in
  8|4) CONFIG="config/meanflow_flux_geneval.py:geneval_meanflow_flux_grpo_${NPROC}gpu" ;;
  *) echo "NPROC must be 8 or 4; use the matching batch configuration." >&2; exit 2 ;;
esac
export MEANFLOW_GRPO_RESUME_FROM="${RESUME_FROM:-${MEANFLOW_GRPO_RESUME_FROM:-}}"
export MEANFLOW_GRPO_LORA_PATH="${LORA_PATH:-${MEANFLOW_GRPO_LORA_PATH:-}}"
if [[ -n "$MEANFLOW_GRPO_RESUME_FROM" && -n "$MEANFLOW_GRPO_LORA_PATH" ]]; then
  echo "RESUME_FROM and LORA_PATH cannot be combined." >&2
  exit 2
fi
if [[ "${WANDB_MODE:-online}" != online ]]; then
  echo "GenEval training requires WANDB_MODE=online." >&2
  exit 2
fi
export WANDB_MODE=online
export WANDB_API_KEY_FILE="${WANDB_API_KEY_FILE:-$HOME/.wandb_api_key}"
if [[ -z "${WANDB_API_KEY:-}" && ! -s "$WANDB_API_KEY_FILE" ]]; then
  echo "Set WANDB_API_KEY or a nonempty WANDB_API_KEY_FILE." >&2
  exit 2
fi
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
# flow_grpo/geneval_scorer.py; "scm_legacy" belongs to the sCM GenEval run only
export GENEVAL_SCORER_IMPL=default
export GENEVAL_COLOR_NUM_WORKERS="${GENEVAL_COLOR_NUM_WORKERS:-0}"
export GENEVAL_REWARD_BATCH_SIZE="${GENEVAL_REWARD_BATCH_SIZE:-64}"
export MEANFLOW_FLUX_MODEL_PATH="${MEANFLOW_FLUX_MODEL_PATH:-$PWD/checkpoints/flux1lite}"
export MEANFLOW_CHECKPOINT_PATH="${MEANFLOW_CHECKPOINT_PATH:-$PWD/checkpoints/T2I-Distill/flux1lite_meanflow.pt}"
export FLOWMAP_GENEVAL_DATASET="${FLOWMAP_GENEVAL_DATASET:-$PWD/dataset/geneval}"
RUN_NAME="${RUN_NAME:-meanflow-geneval-grpo-$(date -u +%Y%m%dT%H%M%SZ)}"
export FLOWMAP_GRPO_SAVE_DIR="${FLOWMAP_GRPO_SAVE_DIR:-${FLOWMAP_GRPO_OUTPUT_ROOT:-$PWD/outputs/meanflow_geneval}/$RUN_NAME}"

exec "${ACCELERATE_BIN:-accelerate}" launch \
  --config_file scripts/accelerate_configs/multi_gpu.yaml \
  --num_processes "$NPROC" --num_machines 1 --machine_rank 0 \
  --mixed_precision bf16 --main_process_port "${MAIN_PROCESS_PORT:-29581}" \
  scripts/train_meanflow_flux_geneval.py --config "$CONFIG" \
  --config.run_name "$RUN_NAME" --config.max_train_steps "${MAX_TRAIN_STEPS:-1000}" \
  "$@"
