# Flow-Map GRPO

Official code for **Flow-Map GRPO: Reinforcement Learning for Few-Step Flow-Map Generators via Anchored Stochastic Composition**.

[Paper](https://arxiv.org/abs/2607.00535) · [Project page](https://zhiqili-cg.github.io/FlowMap-GRPO-Project/)

Flow-Map GRPO fine-tunes few-step flow-map generators (MeanFlow, sCM, AnyFlow) directly with a reward. Each
sampling step becomes a stochastic transition with a tractable likelihood, built by anchored stochastic flow-map
composition (ASFMC), and the policy is trained with GRPO on groups of rollouts that share a prompt. The model keeps
its few-step sampler: training and inference both use 5 steps.

This repository contains the training code for every backbone and reward in the paper.

| Backbone | OCR | PickScore | GenEval | OCR + PickScore |
| --- | :---: | :---: | :---: | :---: |
| FLUX.1-lite MeanFlow | ✓ | ✓ | ✓ | ✓ |
| FLUX.1-lite sCM | ✓ | ✓ | ✓ | ✓ |
| SD3.5-Medium AnyFlow | ✓ | ✓ | ✓ | three rewards in one run |

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Checkpoints and data](#checkpoints-and-data)
- [Training](#training)
- [Outputs and evaluation](#outputs-and-evaluation)
- [Relation to the paper runs](#relation-to-the-paper-runs)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Repository layout

```
config/
  meanflow_flux.py            MeanFlow: OCR, PickScore, OCR + PickScore
  meanflow_flux_geneval.py    MeanFlow: GenEval
  scm_flux.py                 sCM: OCR, PickScore, OCR + PickScore
  scm_flux_geneval.py         sCM: GenEval
  sd35.py                     AnyFlow SD3.5-Medium: OCR, PickScore, GenEval, three rewards
scripts/
  train_meanflow_flux.py          trainer for config/meanflow_flux.py
  train_meanflow_flux_geneval.py  trainer for config/meanflow_flux_geneval.py
  train_scm_flux.py               trainer for config/scm_flux.py
  train_scm_flux_geneval.py       trainer for config/scm_flux_geneval.py
  train_sd35.py                   trainer for config/sd35.py
  launch/                         one launch script per run
  demo/                           base-model inference and evaluation helpers
flow_grpo/
  diffusers_patch/            samplers with log-probabilities (meanflow_*, scm_*)
  anyflow_sd35.py             AnyFlow SD3.5 policy
  rewards.py                  reward functions (ocr, pickscore, geneval, ...)
  reward_mixing.py            scale-aligned mixing of several rewards
  prompt_mix.py               training prompts drawn from several tasks
  geneval_scorer.py           in-process GenEval scorer
dataset/                      prompts: ocr, pickscore, geneval, drawbench
third_party/                  T2I-Distill (MeanFlow / sCM models), MeanFlowNFT (SD3.5 flow-map embedding)
docs/CONSISTENCY.md           where each file comes from and how it relates to the paper runs
```

Each trainer is kept as it was run for its experiments, so the five trainers share the library in `flow_grpo/`
but are not merged into one script.

## Installation

Linux, Python 3.10, NVIDIA GPUs with BF16 support. The paper runs used 4 or 8 GPUs per run.

**OCR, PickScore and OCR + PickScore**

```bash
conda create -n flow_grpo python=3.10.16
conda activate flow_grpo
python -m pip install -e . "xformers==0.0.29.post3" "torchaudio==2.6.0"
# OCR reward only
python -m pip install paddlepaddle-gpu==2.6.2 paddleocr==2.9.1 python-Levenshtein
```

PaddleOCR downloads its English detection and recognition models on first use. PickScore
(`yuvalkirstain/PickScore_v1`) and its CLIP processor (`laion/CLIP-ViT-H-14-laion2B-s32B-b79K`) come from Hugging
Face; download them once before training, because the sCM launch scripts set `HF_HUB_OFFLINE=1` by default.

The MeanFlow OCR / PickScore launch scripts start the trainer with `conda run -n flow_grpo`; set
`FLOWMAP_CONDA_ENV` if your environment has another name.

**SD3.5 AnyFlow, OCR and PickScore**

The SD3.5 OCR and PickScore runs of the paper used newer libraries than `setup.py` pins: torch 2.6.0,
diffusers 0.38.0.dev0, transformers 4.57.0 and peft 0.17.0, with the PaddleOCR packages above. The peft version
matters: with peft 0.17 the LoRA weights are trained in float32, as in those runs, while peft 0.10 keeps them in
BF16. Install these four versions in a copy of the environment for the two runs.

**GenEval**

The GenEval reward runs Mask2Former inside the training process and needs MMDetection 2.x with mmcv-full 1.x,
which pin an older PyTorch. Use a separate environment:

```bash
conda create -n flowmap_grpo_geneval python=3.10
conda activate flowmap_grpo_geneval
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-meanflow-geneval.txt

python -m pip install 'setuptools<81' wheel ninja 'packaging<25'
git clone --depth 1 --branch v1.7.1 https://github.com/open-mmlab/mmcv.git third_party/mmcv
MMCV_WITH_OPS=1 FORCE_CUDA=1 MMCV_CUDA_ARGS='-std=c++17' python -m pip install --no-build-isolation ./third_party/mmcv
git clone --depth 1 --branch v2.28.2 https://github.com/open-mmlab/mmdetection.git third_party/mmdetection
python -m pip install --no-build-isolation ./third_party/mmdetection
```

mmcv 1.7.1 builds with C++14 by default and PyTorch 2.1 headers need C++17; if the build fails, set the C++
standard to 17 in `third_party/mmcv/setup.py`. MMDetection 3.x does not work with this scorer.

The SD3.5 three-reward run needs this environment plus the PaddleOCR packages; the environment of that run had
`protobuf 3.20.3` and `opencv-python-headless`.

**Weights & Biases.** All trainers log to Weights & Biases (project `flow_grpo`). Log in first, or set
`WANDB_MODE=offline`; the MeanFlow GenEval launch script requires online mode and a key in `WANDB_API_KEY` or
`WANDB_API_KEY_FILE`.

## Checkpoints and data

| What | Where to get it | Default location |
| --- | --- | --- |
| FLUX.1-lite base | [Freepik/flux.1-lite-8B](https://huggingface.co/Freepik/flux.1-lite-8B) | `checkpoints/flux1lite` (the OCR / PickScore configs fall back to the Hugging Face id when no path is exported) |
| MeanFlow student | `flux1lite_meanflow.pt` from [Alibaba-DAMO-Academy/T2I-Distill](https://huggingface.co/Alibaba-DAMO-Academy/T2I-Distill) | `checkpoints/T2I-Distill/flux1lite_meanflow.pt` |
| sCM student | `flux1lite_scm.pt` from the same repository | `checkpoints/T2I-Distill/flux1lite_scm.pt` |
| SD3.5-Medium | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) (the paper runs used revision `b940f670f0eda2d07fbb75229e779da1ad11eb80`) | Hugging Face id, or a local directory |
| AnyFlow SD3.5 LoRAs | `anyflow_pretrain/generator_ema.pt` and `anyflow_onpolicy/generator_ema.pt`, released with [MeanFlowNFT](https://github.com/Harahan/MeanFlowNFT) | `checkpoints/MeanFlowNFT_hf/` |
| Mask2Former (GenEval) | [Swin-S COCO checkpoint](https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth) | `checkpoints/geneval/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth` |
| CLIP ViT-L/14 (GenEval) | OpenAI CLIP, e.g. through `open_clip` | `checkpoints/geneval/ViT-L-14.pt` |

```bash
huggingface-cli download Freepik/flux.1-lite-8B \
  --revision 16b9373dd3d05bc5f125558f5e2b8470fbb873e8 --local-dir checkpoints/flux1lite
huggingface-cli download Alibaba-DAMO-Academy/T2I-Distill flux1lite_meanflow.pt flux1lite_scm.pt \
  --local-dir checkpoints/T2I-Distill

# GenEval scorer weights
mkdir -p checkpoints/geneval
curl --fail --location --retry 3 \
  'https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth' \
  --output checkpoints/geneval/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth
python -c "from open_clip.pretrained import get_pretrained_url, download_pretrained_from_url as d; print(d(get_pretrained_url('ViT-L-14', 'openai'), cache_dir='checkpoints/geneval'))"
```

The prompt sets are in `dataset/`: `ocr` and `pickscore` (`train.txt`, `test.txt`), `geneval`
(`train_metadata.jsonl`, `test_metadata.jsonl`) and `drawbench`.

## Training

Every run has one launch script. Run them from the repository root; paths are set with environment variables and
default to the locations in the table above.

### FLUX.1-lite MeanFlow

```bash
export MEANFLOW_FLUX_MODEL_PATH=checkpoints/flux1lite
export MEANFLOW_CHECKPOINT_PATH=checkpoints/T2I-Distill/flux1lite_meanflow.pt

bash scripts/launch/meanflow_ocr_flowmap_grpo_8gpu.sh            # OCR
bash scripts/launch/meanflow_pickscore_flowmap_grpo_8gpu.sh      # PickScore
bash scripts/launch/meanflow_ocr_pickscore_flowmap_grpo_8gpu.sh  # OCR + PickScore
bash scripts/launch/meanflow_geneval_flowmap_grpo.sh             # GenEval (GenEval environment)
```

The `_4gpu` scripts run the same epoch on 4 GPUs (6 images per GPU per micro-batch instead of 3). The GenEval
script takes `NPROC=8` (default) or `NPROC=4`.

### FLUX.1-lite sCM

```bash
export SCM_FLUX_MODEL_PATH=checkpoints/flux1lite
export SCM_CHECKPOINT_PATH=checkpoints/T2I-Distill/flux1lite_scm.pt

bash scripts/launch/scm_ocr_flowmap_grpo_4gpu.sh            # OCR
bash scripts/launch/scm_pickscore_flowmap_grpo_4gpu.sh      # PickScore
bash scripts/launch/scm_ocr_pickscore_flowmap_grpo_4gpu.sh  # OCR + PickScore
bash scripts/launch/scm_geneval_flowmap_grpo.sh             # GenEval (GenEval environment, 8 GPUs)
```

The sCM GenEval script reads `REWARD_FLUX1_LITE_MODEL` and `REWARD_SCM_CHECKPOINT` for the two model paths (same
default locations). The paper run used 16 GPUs; `NPROC=16` selects that entry, and the default `NPROC=8` runs the
same epoch (1152 rollouts, two optimizer steps) on 8 GPUs.

### SD3.5-Medium AnyFlow

```bash
export SD35_PATH=stabilityai/stable-diffusion-3.5-medium   # or a local directory
export ANYFLOW_SD35_LORA_DIR=checkpoints/MeanFlowNFT_hf

TASK=ocr       bash scripts/launch/anyflow_sd35_flowmap_grpo.sh
TASK=pickscore bash scripts/launch/anyflow_sd35_flowmap_grpo.sh
TASK=geneval   bash scripts/launch/anyflow_sd35_flowmap_grpo.sh   # GenEval environment
TASK=three_rewards bash scripts/launch/anyflow_sd35_flowmap_grpo.sh  # GenEval environment plus PaddleOCR
```

### Training steps

Each script stops at the optimizer step of the checkpoint evaluated in the paper. One epoch is 48 prompt groups of
24 images and gives two optimizer steps.

| Reward | FLUX.1-lite MeanFlow | FLUX.1-lite sCM | SD3.5-Medium AnyFlow |
| --- | ---: | ---: | ---: |
| OCR | 800 | 700 | 1000 |
| PickScore | 1500 | 1500 | 1500 |
| GenEval | 1000 | 1000 | 1220 |
| OCR 0.7 + PickScore 0.3 | 1000 | 1000 | n/a |

`MAX_TRAIN_STEPS=<n>` sets another step and `MAX_TRAIN_STEPS=0` trains without a limit. The reported numbers use
the EMA weights of the checkpoint at that step.

### Common options

| Variable | Meaning | Read by |
| --- | --- | --- |
| `RESUME_FROM` | checkpoint directory to resume from (LoRA, optimizer and trainer state) | all scripts except `scm_geneval` |
| `LORA_PATH` | start from an external LoRA instead of the base model | MeanFlow scripts, sCM OCR / PickScore / OCR + PickScore |
| `MAX_TRAIN_STEPS` | stop after this many optimizer steps (default: the paper's step, see above; 0 = no limit) | all scripts |
| `CONFIG` | another entry: `config/<file>.py:<name>` for the sCM scripts, the entry name for `anyflow_sd35` | sCM scripts, `anyflow_sd35` |
| `FLOWMAP_GRPO_OUTPUT_ROOT` | where runs are written (`REWARD_RUNTIME_ROOT` for `scm_geneval`, `ANYFLOW_SD35_OUTPUT_ROOT` for `anyflow_sd35`) | |
| `GENEVAL_MMDET_CONFIG`, `GENEVAL_MASK2FORMER_CHECKPOINT`, `GENEVAL_CLIP_CKPT` | GenEval scorer assets | GenEval runs |
| `MEANFLOW_WANDB_ENTITY`, `MEANFLOW_WANDB_PROJECT`, `WANDB_API_KEY_FILE` | Weights & Biases settings | `meanflow_geneval` |

The sCM OCR / PickScore / OCR + PickScore scripts use GPUs 0-3 unless `CUDA_VISIBLE_DEVICES` is set.

**GPU memory.** The sCM OCR entry trains 6 images per GPU without activation checkpointing and needs more than
80 GB per GPU. On 80 GB GPUs add `--config.activation_checkpointing=True`, which lowers memory and leaves the
update unchanged:

```bash
bash scripts/launch/scm_ocr_flowmap_grpo_4gpu.sh --config.activation_checkpointing=True
```

The 8-GPU entries and the other sCM entries run on 80 GB GPUs as they are.

The scripts forward extra arguments to the trainer, so any `--config.<field>=<value>` overrides a config field,
e.g.
`TASK=ocr bash scripts/launch/anyflow_sd35_flowmap_grpo.sh --config.sample.num_batches_per_epoch=2` for a short
test.

The shared settings of all runs: 512 × 512 images, 5 sampling steps of which 4 are stochastic transitions and the
last is a deterministic jump, groups of 24 rollouts per prompt, 48 groups per epoch, LoRA rank 64, learning rate
3e-4, an EMA of the LoRA weights. The exact values are in the config files.

## Outputs and evaluation

A run directory holds `checkpoints/checkpoint-<step>/` (LoRA weights, EMA and training state) and the evaluation
records. The trainers evaluate on the test prompts of the task during training, with the EMA weights and the raw
weights, and append the results to `full_eval_metrics.jsonl` (`full_eval_latest.json` holds the last record). The
OCR + PickScore runs also score PickScore on the PickScore test prompts.

`scripts/demo/` has helper scripts, run as modules from the repository root (e.g.
`python -m scripts.demo.base_meanflow_flux_ocr_inference --help`): base-model inference
(`base_meanflow_flux_ocr_inference`, `base_scm_flux_ocr_inference`), a base against a trained LoRA
(`compare_meanflow_flux_ocr_checkpoint`), `full_eval_t2i_distill_cfg_sweep`, `dump_meanflow_step_samples`, and
`check_geneval_reward`, which checks the GenEval scorer setup.

## Relation to the paper runs

The code here is assembled from the development branches the experiments were run on. Trainers, samplers and
reward code are byte-identical to those branches except for a small number of listed edits (default paths, and
three switches that let the families share one library). [docs/CONSISTENCY.md](docs/CONSISTENCY.md) lists the
source of every file, every edit, and how the resolved configurations were checked against the originals.

## Citation

```bibtex
@article{li2026flowmapgrpo,
  title   = {Flow-Map GRPO: Reinforcement Learning for Few-Step Flow-Map Generators via Anchored Stochastic Composition},
  author  = {Li, Zhiqi and Zhang, Wen and Zhu, Bo},
  journal = {arXiv preprint arXiv:2607.00535},
  year    = {2026}
}
```

## Acknowledgements

This repository builds on [Flow-GRPO](https://github.com/yifan123/flow_grpo) (training framework, reward
functions; MIT license, see `LICENSE`). The MeanFlow and sCM FLUX.1-lite students and their model code are from
[T2I-Distill](https://huggingface.co/Alibaba-DAMO-Academy/T2I-Distill) (`third_party/T2I-Distill`). The AnyFlow
SD3.5 checkpoints and the flow-map time embedding are from [MeanFlowNFT](https://github.com/Harahan/MeanFlowNFT)
(`third_party/MeanFlowNFT`, Apache-2.0). The rewards use [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR),
[PickScore](https://github.com/yuvalkirstain/PickScore) and [GenEval](https://github.com/djghosh13/geneval).
