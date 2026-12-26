<div align="center">

# Pointwise KL Clipping and Late-Training Drift<br>in On-Policy Self-Distillation

**Shangquan Sun · Ting Gong · Ruoyu Chen · Siyuan Liang**

<a href="#citation"><img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg" alt="arXiv"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
<img src="https://img.shields.io/badge/python-3.10-3776ab.svg" alt="Python 3.10">
<img src="https://img.shields.io/badge/models-Qwen3--1.7B%20%7C%204B-6f42c1.svg" alt="Models">

[Overview](#overview) · [Key findings](#key-findings) · [Quick start](#quick-start) · [Reproducing the paper](#reproducing-the-paper) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/overview.png" width="95%" alt="One step of on-policy self-distillation and the per-term clip">
</p>

## Overview

On-policy self-distillation (OPSD) fine-tunes a reasoning model on its own sampled solutions. The teacher is the same model, shown the reference solution. Its gains are fragile: accuracy improves for about a hundred steps and then falls. Training Qwen3-1.7B and 4B with LoRA on competition math, we find two properties of the recipe that shape this behaviour:

1. **The clip reverses the teaching signal.** The published loss caps every term of its per-token KL divergence. The cap hits the teacher's top token at more than a third of positions, and there it pushes the student *away* from that token. Yet a backward rule that keeps the sign makes the student 5 to 7 points worse, so how the cap passes gradient matters.
2. **The weights drift past a better point.** As accuracy falls, the LoRA update moves steadily in one direction instead of oscillating. A learning rate chosen on held-out problems largely avoids the decline, and at that rate none of the interventions we test helps.

## Key findings

<p align="center">
  <img src="assets/cum.png" width="90%" alt="Score against the cumulative learning rate">
</p>
<p align="center"><sub>Every checkpoint of four learning rates, plotted against the cumulative learning rate <i>S</i>. On Qwen3-1.7B the runs trace one arc.</sub></p>

**Recipes of equal or lower cost** (mean Avg@12 over AIME24, AIME25 and HMMT25; final checkpoint, mean of 2 seeds):

| Recipe | Qwen3-1.7B | Qwen3-4B |
|:---|:---:|:---:|
| Untrained | 35.2 | 61.2 |
| OPSD (official, 300 steps) | 38.1 | 56.2 |
| OPSD, stop at step 100 | 40.7 | 62.2 |
| OPSD, lr/2 (chosen on held-out AIME 2022/2023) | 41.0 | – |
| OPSD, lr/3 | **42.3** | **62.5** |

**Matched comparisons, Qwen3-1.7B.** At the official rate, seven of eight interventions improve on OPSD by 1.7 to 4.4 points. That is about what a lower learning rate gives with no change at all. At lr/3, all six that we ran fall below lr/3 alone, by 0.7 to 4.1 points.

| Intervention | Official rate | Gain | lr/3 | Gain |
|:---|:---:|:---:|:---:|:---:|
| None (OPSD) | 38.1 | – | **42.3** | – |
| Counterfactual branch loss | 40.1 | +2.0 | 41.6 | −0.7 |
| Weight averaging\* | 40.2 | +2.5 | 40.4 | −1.5 |
| Plateau-triggered annealing | 39.8 | +1.7 | 40.3\* | −1.0 |
| Norm cap on *B* | 39.6\* | +1.9 | 40.7 | −1.6 |
| Teacher-prefix continuation | 37.1 | −1.0 | 38.2 | −4.1 |

<sub>\* seed 42 only; gains for these rows are over OPSD with the same seed (37.7 at the official rate, 41.3 at lr/3; for averaging at lr/3, over the final iterate of the same run, 41.9). Full results, including EMA, micro-batch 1 and the mid-trace window, are in Table 7 of the paper.</sub>

**Reporting.** Half of the twelve recent papers we examined report the best checkpoint on the test set, which hides the decline. On the same 4B runs, the best-checkpoint report reads 63.1, while the final checkpoint scores 56.2. We recommend reporting the final checkpoint at a learning rate chosen on held-out data.

## What's in this repository

The training code is the official OPSD implementation ([siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD), commit `ae7d251`). This repository holds only our changes, and `setup.sh` applies them.

```
opsd-clip-drift/
├── setup.sh                     # clone upstream OPSD at ae7d251 and apply the patch
├── patches/
│   └── opsd_clip_drift.patch    # every variant in the paper, each behind a flag
├── data/
│   └── prepare_data.py          # training data + held-out AIME 2022/2023, with hash checks
├── scripts/
│   ├── train.sh                 # official recipe by default
│   └── eval.sh                  # Avg@12 on AIME24 / AIME25 / HMMT25 / AIME22 / AIME23
├── tools/
│   ├── clip_diagnostics.py      # Table 1: what the clip does to the gradient
│   ├── lora_gram.py             # Table 15: Gram matrix of LoRA updates over checkpoints
│   ├── average_lora.py          # Table 6: uniform averaging of LoRA updates
│   └── scale_lora.py            # Table 6: shrinking the final update
├── EXPERIMENTS.md               # arguments for every setting in the paper
└── requirements.txt             # exact package versions we used
```

The patched trainer is the one that produced the paper's numbers. The only edits made for this release replace local data paths with the public datasets.

## Quick start

**1. Install**

```bash
git clone https://github.com/sgstq0811/opsd-clip-drift.git && cd opsd-clip-drift
bash setup.sh                                  # creates ./OPSD with the patched code
pip install -r requirements.txt                # Python 3.10, CUDA 12.8
pip install flash-attn==2.8.3 --no-build-isolation
```

**2. Prepare data**

```bash
python data/prepare_data.py data_cache         # should print OK for all four files
```

**3. Train and evaluate**

```bash
# official recipe (4 GPUs, effective batch 32)
GPUS=0,1,2,3 bash scripts/train.sh opsd_s42 --seed 42

# a third of the learning rate
GPUS=0,1,2,3 bash scripts/train.sh lr3_s42 --seed 42 --learning_rate 1.6666667e-6

# Avg@12 of the final checkpoint (also run aime25 and hmmt25)
GPU=0 bash scripts/eval.sh aime24 results/lr3_s42_aime24.json out/lr3_s42/checkpoint-300
```

Checkpoints are saved to `out/RUN_NAME/checkpoint-N` every 50 steps. As a sanity check, untrained Qwen3-1.7B should give AIME24 Avg@12 near 48.3 (`GPU=0 bash scripts/eval.sh aime24 results/base_aime24.json`).

**Hardware.** Training uses 4 GPUs with 80–96 GB each, because vLLM shares the GPUs with training. Evaluation fits on one 40–48 GB GPU.

## Reproducing the paper

Every variant is a command-line flag on top of `scripts/train.sh`:

| Paper setting | Flag(s) |
|:---|:---|
| Learning rate η₀/2, η₀/3, η₀/10 | `--learning_rate 2.5e-6` / `1.6666667e-6` / `5e-7` |
| Sign-preserving bound (Sec. 4) | `--jsd_clip_mode vocab_sp` |
| EMA weights and rollouts | `--ema_beta 0.99` |
| Norm cap on *B* | `--nb_R 0.45` |
| Plateau-triggered annealing | `--lr_scheduler_type constant --m2_tau 0.15 --logging_steps 1` |
| Counterfactual branch loss | `--branch_m 16 --branch_weight 0.2 --attn_implementation sdpa` |
| Teacher- / student-prefix continuation | `--tpc_prob 0.5 [--tpc_src student]` |
| Micro-batch 1 | `GA=8 ... --per_device_train_batch_size 1` |
| Qwen3-4B | `OPSD_BASE_MODEL=Qwen/Qwen3-4B` |

See [`EXPERIMENTS.md`](EXPERIMENTS.md) for the complete list, including the mid-trace window, weight averaging, trajectory analysis and clip diagnostics.

**Notes on reproducibility**

- Each benchmark has 30 problems. Two evaluations of the same adapter differed by up to 1.5 points on the three-benchmark mean.
- The full command line of each run was not saved. `EXPERIMENTS.md` rebuilds the arguments from the code, the stored training arguments and the launch scripts, and marks the rows where these are incomplete.
- Table numbers were averaged by hand from the evaluation logs.

## Citation

```bibtex
@article{sun2026pointwise,
  title   = {Pointwise {KL} Clipping and Late-Training Drift in On-Policy Self-Distillation},
  author  = {Sun, Shangquan and Gong, Ting and Chen, Ruoyu and Liang, Siyuan},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

This work builds on the [OPSD](https://github.com/siyan-zhao/OPSD) code by Zhao et al. (arXiv:2601.18734), [TRL](https://github.com/huggingface/trl) and [vLLM](https://github.com/vllm-project/vllm). Please cite OPSD as well if you use this code.

## License

Our code is released under the [Apache 2.0 License](LICENSE). The upstream OPSD repository is not covered by this license.
