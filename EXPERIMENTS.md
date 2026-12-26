# Paper settings and how to run them

All runs start from `scripts/train.sh`, whose defaults are the official recipe: Qwen3-1.7B, LoRA r=64 / alpha=128 on all attention and MLP projections, AdamW at 5e-6 decayed linearly to zero over 300 steps, effective batch 32 (4 GPUs x micro-batch 4 x accumulation 2), gradient clipping 0.1, rollouts of 1,024 tokens at temperature 1.1 (top-p 0.95, top-k 20), per-vocabulary-term clip c = 0.05, checkpoints every 50 steps. Every setting was run with `--seed 42` and `--seed 123` unless the paper marks it as one seed.

**How the flags below were obtained.** The full command line of each run was not saved. The flags come from the trainer code (each variant is a switch in `opsd_trainer.py`), the hyperparameters stored in each run's `training_args.bin` (learning rate, steps, seed, micro-batch, accumulation), and the launch scripts that name the run. Where only part of this exists, the row says so.

Some runs used 2 GPUs x micro-batch 4 x accumulation 4 (`NPROC=2 GA=4`), the same effective batch; the paper lists these layouts (Appendix G, I, Table 13).

## Learning rate and schedule (Sections 5-6, Tables 3-5)

| Paper setting | Extra arguments |
|---|---|
| Official rate eta0 | none |
| eta0/2 (selected on held-out problems) | `--learning_rate 2.5e-6` |
| eta0/3 | `--learning_rate 1.6666667e-6` |
| eta0/10 | `--learning_rate 5e-7` |
| Decay ends at step 100 (Table 4) | `--max_steps 100` |
| lr/3 over 900 steps (Table 4) | `--learning_rate 1.6666667e-6 --max_steps 900` |
| Qwen3-4B | `OPSD_BASE_MODEL=Qwen/Qwen3-4B` with the same arguments |

Held-out selection: evaluate each final checkpoint with `scripts/eval.sh aime22 ...` and `scripts/eval.sh aime23 ...`.

## What the clip teaches (Section 4, Table 1, Appendix I)

| Paper setting | How |
|---|---|
| Sign-preserving bound | `--jsd_clip_mode vocab_sp` (same forward value as the clip; each over-limit term is multiplied by the constant c/l_v, so its gradient keeps its sign) |
| Bound at eta0/2 | `--jsd_clip_mode vocab_sp --learning_rate 2.5e-6` |
| Bound, matched final displacement | `--jsd_clip_mode vocab_sp --learning_rate 4.1e-6` |
| Clip diagnostics (Table 1) | `tools/clip_diagnostics.py gen` then `grad2` on each checkpoint (see the file header) |

## Late-training drift (Section 7, Tables 6 and 15)

| Paper setting | How |
|---|---|
| Weight trajectories | `python tools/lora_gram.py RUN_DIR 50,100,150,200,250,300 gram.npy`: Gram matrix of the updates (alpha/r) B A over checkpoints; segment norms, cosines and path/line ratios follow from it |
| Uniform weight averaging | `python tools/average_lora.py BASE_MODEL_DIR MERGED_DIR RUN/checkpoint-50 ... RUN/checkpoint-300`, then evaluate with `OPSD_BASE_MODEL=MERGED_DIR scripts/eval.sh ...` (no checkpoint argument). Partial averages: pass only steps 50-150 or 200-300 |
| EMA of weights and rollouts | `--ema_beta 0.99`; the EMA weights are saved as `checkpoint-Nema`, the student weights as `checkpoint-N` |
| Norm cap on B | `--nb_R 0.45` (also 0.61, 0.8) |
| Shrinking the final update | `python tools/scale_lora.py RUN 300 0.75 DST_RUN` (also 0.5), then evaluate `DST_RUN/checkpoint-300` |
| Plateau-triggered annealing | `--lr_scheduler_type constant --m2_tau 0.15 --logging_steps 1` (window 20 steps, decay over 50 steps, earliest trigger at step 40; fixed in the code) |

## Matched comparisons (Section 8, Table 7)

| Paper setting | How |
|---|---|
| Micro-batch 1 | `GA=8` and `--per_device_train_batch_size 1` |
| Mid-trace window | `GA=8`, `--per_device_train_batch_size 1 --max_completion_length 4096 --tail_window_prob 0.5`. Note: with `--tail_window_prob 0.5`, each micro-batch uses the random later window (start drawn from token 1,024 to length minus 1,024) with probability 0.5 and the first 1,024 tokens otherwise; the paper's Section 8 describes only the later window. |
| First 1,024 tokens of 4,096-token rollouts ("head") | as above plus `--tail_mode head` |
| Counterfactual branch loss | `--branch_m 16 --branch_weight 0.2 --attn_implementation sdpa` (the tree attention mask needs SDPA) |
| Teacher-prefix continuation | `--tpc_prob 0.5 --vllm_gpu_memory_utilization 0.5` |
| Student-prefix continuation | `--tpc_prob 0.5 --tpc_src student --vllm_gpu_memory_utilization 0.5` |
| Stop at step 100 | evaluate `checkpoint-100` of the official run |

The exact launch lines of the 1.7B head and window runs and of the official-rate branch runs were not recorded; the flags above are the ones in the code and in the launch scripts of the same variants at other rates or on Qwen3-4B.

## Not covered

- The 500-step official run of Appendix B was trained before the scripts above existed; its schedule was not recorded.
- Table numbers were read from the evaluation logs (`Avg@12: xx.x%`) and averaged by hand; there is no aggregation script.

Flags that exist in the code but are not used in the paper: `--nb_c`, `--teacher_sharpen`, `--kl_anchor_weight`, `--wait_anchor_weight`, `--jsd_clip_mode token`, `--branch_select random|student`, `--branch_token sample`.
