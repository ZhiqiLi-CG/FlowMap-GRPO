# Relation to the paper runs

The experiments were run on separate development branches, one per backbone and reward. This repository puts
them side by side. To keep the released code the code that was run, the trainers are not merged: each family
keeps its own trainer and config file, taken from its branch, and the families share the library in `flow_grpo/`.

## Sources

| Runs | Trainer | Config | Source branch (commit) |
| --- | --- | --- | --- |
| MeanFlow OCR, PickScore, OCR + PickScore | `scripts/train_meanflow_flux.py` | `config/meanflow_flux.py` | `meanflow_OCR_PickScore_flowmap_grpo` (`fe140b9`) |
| MeanFlow GenEval | `scripts/train_meanflow_flux_geneval.py` | `config/meanflow_flux_geneval.py` | `meanflow_GenEval_flowmap_grpo` (`90a9417`) |
| sCM OCR, PickScore, OCR + PickScore | `scripts/train_scm_flux.py` | `config/scm_flux.py` | `sCM_OCR_PickScore_flowmap_grpo` (`c915960`) |
| sCM GenEval | `scripts/train_scm_flux_geneval.py` | `config/scm_flux_geneval.py` | `sCM_GenEval` (`953a7fb`) |
| SD3.5 AnyFlow OCR, PickScore, GenEval | `scripts/train_sd35.py` | `config/sd35.py` | the SD3.5 working tree, built on `fe140b9` |

The single-reward MeanFlow runs were made on `meanflow_OCR_flowmap_grpo` (`f7353d1`) and
`meanflow_PickScore_flowmap_grpo` (`6d2dcef`), the single-reward sCM runs on `sCM_OCR_flowmap_grpo` (`89035f8`)
and `sCM_PickScore_flowmap_grpo` (`d820963`). These branches are ancestors of the two OCR + PickScore branches,
whose trainers are released here.

## What is byte-identical

124 of the 150 files taken from the branches are byte-identical to their source; the other 26 carry the edits
listed below. The identical files include
`scripts/train_meanflow_flux.py`, `scripts/train_scm_flux.py`, `scripts/train_sd35.py`, both samplers
(`flow_grpo/diffusers_patch/scm_flux_pipeline_with_logprob.py` and, up to the flag below,
`meanflow_flux_pipeline_with_logprob.py`), `flow_grpo/anyflow_sd35.py`, `reward_mixing.py`,
`stat_tracking.py`, the prompt sets in `dataset/` and the vendored third-party code.

## Edits

**Config files.** Each config file is its branch's `config/grpo.py` reduced to the entries the launch scripts
use and the functions they call; the remaining functions are unchanged. Internal default paths are replaced by
repository-relative ones (`checkpoints/...`, `logs/...`, `outputs/...`, `dataset/geneval`), the default
Weights & Biases entity is removed, and in `config/sd35.py` the run names and the two output environment variables
are renamed (`ANYFLOW_SD35_OUTPUT_ROOT`, `ANYFLOW_SD35_RESUME_FROM`). Every released entry was resolved in the
release and in its source branch under the same environment and compared field by field: 33 entries, equal in
every field except these path and name strings.

**Launch scripts.** The MeanFlow and sCM scripts are the branches' scripts with `config/grpo.py:` replaced by the
new config file (and, for MeanFlow GenEval, the new trainer name); `scm_ocr` and `scm_pickscore` also forward extra
arguments to the trainer, as the other scripts do. `scm_geneval_flowmap_grpo.sh` and
`anyflow_sd35_flowmap_grpo.sh` are new and call the trainers with the arguments of the original cluster scripts.

**Three switches that let the families share one library.**

1. `flow_grpo/diffusers_patch/meanflow_flux_pipeline_with_logprob.py` is the GenEval branch's file. That branch
   passes `latents.contiguous()` to the transformer; the other MeanFlow runs passed `latents`. The module flag
   `CONTIGUOUS_MODEL_INPUTS` (default `False`) selects between the two, and `train_meanflow_flux_geneval.py`
   sets it to `True` (two added lines). The branch's other addition, `return_transition_targets`, is off by
   default.
2. `flow_grpo/rewards.py` is the SD3.5 tree's file: the OCR + PickScore branches' file with the in-process GenEval
   reward of the GenEval branch. The GenEval scorer class is chosen by `GENEVAL_SCORER_IMPL`:
   `flow_grpo/geneval_scorer.py` by default, `flow_grpo/geneval_scorer_scm_legacy.py` for `scm_legacy`.
   `train_scm_flux_geneval.py` sets `scm_legacy` unless the variable is already set (two added lines), because
   the sCM GenEval run was trained with that earlier version of the scorer; the file is the `sCM_GenEval` branch's
   scorer with its three default paths replaced and the CLIP loading call accepting both spellings of one
   open_clip argument (`weights_only` / `load_weights_only`).
3. `config/sd35.py` imports its base configuration from `config/meanflow_flux.py` instead of `config/grpo.py`.

**Shared modules taken from the newest branch.** `flow_grpo/ema.py` is the GenEval branch's file; it differs from
the other branches in `copy_ema_to`, which copies the stored weights to the CPU with `copy=True` (identical for
weights on a GPU). `flow_grpo/prompt_mix.py` is the SD3.5 tree's file, which adds the three-task prompt set and
leaves the two-task one unchanged.

**Demo scripts.** Default paths only.

**SD3.5 tree.** The SD3.5 runs were made from a working tree without per-run commits, so the released files are
that tree's current files. The resolved configurations of the released `anyflow_sd35_*_warmup10` entries were
compared with the configurations printed in the logs of the paper runs and are equal in every field except
paths, run names, `resume_from` and `max_train_steps`. The three-reward code added to the trainer after the
single-reward runs is enabled only by `prompt_fn = "three_tasks"`. Environment: the OCR and PickScore runs used
peft 0.17.0 (float32 LoRA weights), the GenEval run the GenEval environment with peft 0.10.0 (BF16 LoRA weights);
see the README.

**Training steps.** The paper runs were left running and the reported checkpoint was taken at a fixed step
(README, "Training steps"). The launch scripts now pass that step as `--config.max_train_steps`, so a run ends
there; the update at every step before it is unchanged. For this, `config/scm_flux.py` gained
`config.max_train_steps = 0` in the sCM OCR / PickScore base entry (the trainer already read the field with
default 0), and the SD3.5 script uses 1000 / 1500 / 1220 for OCR / PickScore / GenEval.

**sCM GenEval launcher.** The paper run used 16 GPUs on two nodes with the entry
`geneval_scm_flux_16a100_5step_bs3_group24_lr3e4_beta0_group48_acc12_save5_eval10_frombase`.
`scm_geneval_flowmap_grpo.sh` selects it with `NPROC=16`; its default, `NPROC=8`, uses the 8-GPU entry of the same
branch, which keeps the epoch (1152 rollouts, effective batch 576, two optimizer steps) and halves the number of
processes.

## Differences a single-reward run sees

A single-reward OCR or PickScore run started from this repository runs the OCR + PickScore branch's trainer with
a single-reward config. Compared with the single-reward branches:

- reward mixing, mixed training prompts and the extra PickScore evaluation are enabled only by config fields
  (`reward_mix`, `train_prompt_mix`, `eval_pickscore_dataset`) that the single-reward configs do not set;
- PaddleOCR calls are serialised by a process-wide lock (`flow_grpo/ocr.py`), since a PaddleOCR predictor is not
  thread-safe and the trainers score rollout batches from a thread pool;
- evaluation means use `np.nanmean` (equal to `np.mean` when every prompt has a reward);
- checkpoints on multiples of 50 steps are exempt from pruning (`permanent_save_freq_steps`), and the sCM trainer
  accepts `max_train_steps`.

`flow_grpo/pickscore_scorer.py` is the PickScore and OCR + PickScore branches' file and returns the PickScore
logit; the copy on the OCR and GenEval branches, where PickScore is not a reward, divided it by 26.

## Check runs

Every run was started from this repository with its own configuration on 8 H100 GPUs (the sCM OCR, PickScore and
OCR + PickScore entries on 4), trained for 20 optimizer steps and evaluated on the full test set, and the numbers
were compared with the records of the original runs at the same step.

| Run | Metric | This repository | Original run |
| --- | --- | --- | --- |
| MeanFlow OCR | OCR accuracy, step 20 (EMA) | 0.375 | 0.364 |
| MeanFlow PickScore | PickScore, step 20 (EMA) | 21.051 | 21.040 |
| MeanFlow GenEval | GenEval, step 0 | 0.501 | 0.504 (base model in the paper) |
| MeanFlow OCR + PickScore | OCR / PickScore, step 20 (EMA) | 0.356 / 21.071 | base model 0.349 / 20.98 |
| sCM OCR | OCR accuracy, step 20 (EMA) | 0.556 | 0.547 |
| sCM PickScore | PickScore, step 20 (EMA) | 20.724 | 20.690 |
| sCM GenEval | training-time accuracy, step 20 | 0.409 | 0.379 (0.35 to 0.42 over steps 20 to 160) |
| sCM OCR + PickScore | OCR / PickScore, step 20 (EMA) | 0.547 / 20.670 | base model 0.490 / 20.35 |
| SD3.5 OCR | OCR accuracy, step 20 (EMA / raw) | 0.577 / 0.568 | 0.583 / 0.577 |
| SD3.5 PickScore | PickScore, step 20 (EMA / raw) | 21.731 / 21.736 | 21.735 / 21.745 |
| SD3.5 GenEval | GenEval, step 0; step 20 (EMA / raw) | 0.7264; 0.7300 / 0.7253 | 0.7264; 0.7300 / 0.7253 |

The sCM OCR check run used `--config.activation_checkpointing=True` to fit 80 GB GPUs. The sCM GenEval numbers are
the accuracy the trainer logs with the scorer of that run, which is not the evaluation protocol of the paper's
tables.

## Not included

Baselines (SFT, DiffusionNFT), ablation branches and the video (Wan) experiments are not part of this repository.
