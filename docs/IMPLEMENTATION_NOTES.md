# Implementation notes

This doc records the state of the implementation for developers: what is still a stub, what works in
distributed training, and experiment notes that have no other home yet. Priority 1 (single-GPU slice) and
Priority 5 (vLLM rollout) are done. Update the doc as items land.

Contents:

- [SFT warmup](#sft-warmup)
- [Checkpointing](#checkpointing)
- [Distributed training with DDP](#distributed-training-with-ddp)
- [Ideas for better training quality, to explore later](#ideas-for-better-training-quality-to-explore-later)
- [Two settings tested and decided](#two-settings-tested-and-decided)
- [CISPO algorithm changes](#cispo-algorithm-changes)

## SFT warmup

SFT (supervised fine-tuning) warmup is an optional pass before RL. It is not finished, because GSM8K with Qwen
instruct models never needed it. Implement it when an env genuinely benefits from cold-start SFT.

`build_sft_data` in `vivace/algos/sft.py` works: it makes pairs of prompt and target. These are still stubs:

- `encode_sft_batch`, `sft_loss` and `sft_train_loop` in `vivace/algos/sft.py`.
- `vivace/train/trainer.py::Trainer.maybe_sft_warmup`, which currently does nothing.
- `vivace/scripts/sft.py::main`, which raises NotImplementedError.

## Checkpointing

`Trainer.train` saves the final policy to `{run_dir}/final_model`. With LoRA this is the adapter and the
tokenizer. With full fine-tuning it is a full HF checkpoint. There is no mid-run checkpoint and no resume: the
periodic `save_checkpoint` call is commented out.

Still to do:

- `vivace/utils/checkpointing.py`: all four functions raise NotImplementedError.
- `vivace/scripts/eval.py::main`: wire up `load_checkpoint`, for runs that only evaluate.

## Distributed training with DDP

This section lists what works on several GPUs and what does not. DDP (PyTorch's DistributedDataParallel) runs
one trainer process per GPU, called a rank, and averages the gradients over the ranks. In colocated mode a
trainer and its vLLM share a GPU. In disaggregated mode they have separate GPUs.

What works:

- **DDP with N ranks under torchrun, colocated and disaggregated.** `Trainer.__init__` wraps the model in LoRA
  (peft) first, then in DDP. It saves `_inner_model` before the wrap, because DDP hides the peft methods
  behind its `__getattr__`. The process group and DDP both get the GPU of the model,
  `trainer_gpus[local_rank]`, so `trainer_gpus=[2,3]` needs no outer CUDA_VISIBLE_DEVICES mask.
- **Disaggregated DDP pairs trainers and rollout workers 1:1.** The number of rollout GPUs must equal
  WORLD_SIZE, and the two GPU sets must be disjoint. Each rank owns its vLLM worker and its own NCCL
  communicator for weight sync, on a rank-spaced port (29600 + 10·rank). There is no global group of trainers
  and vLLM workers.
- **Each rank is seeded with `cfg.seed + 1000*rank`.** Seed 41 on rank 1 therefore differs from seed 42 on
  rank 0. `tests/test_rank_divergence.py` verifies this.
- **Evaluation is sharded.** `_run_eval` gives each rank a contiguous slice of a seed-fixed shuffle. It
  all-reduces the counts and sums, and gathers the per-sample lists with `all_gather_object`. Every rank must
  enter `_run_eval_all`, or the collectives deadlock.
- **Learning metrics are reduced across ranks** in `_reduce_learning_metrics`. Means and extrema are reduced
  directly. Standard deviations come from Σx and Σx², because a mean of standard deviations under-estimates
  the spread. Rates come from summed counts. grad_norm passes through, because DDP already averaged the
  gradients.
- **Throughput metrics are summed across ranks, and wall-clock times take the maximum.** The throughput
  metrics are `tokens_per_sec`, `samples_per_sec`, `rollout_tokens` and `rollout_samples`. Both use
  `reduce_metrics` in `vivace/utils/distributed.py`.
- **`rl_step` runs every micro-batch but the last of each epoch under DDP's `no_sync()`.** A micro-batch is
  one of the chunks over which a step accumulates gradients. The math is bit-identical. The saving is about
  0.1% with LoRA r=16 on 2×4090 over PCIe, and about 20% with full fine-tuning of 0.5B.
- **Token-mean losses divide by the global token count.** These are dapo, and cispo with token or hybrid
  normalization. The count is all-reduced, then divided by (n_micro × world_size). Denominators per
  micro-batch or per rank would upweight short micro-batches and ranks with few tokens.
- **The trainer frees its cached GPU memory at fixed points.** In colocated mode it calls `gc.collect()` and
  `empty_cache()` before `vllm.sleep()`, and `empty_cache()` before `wake_up()`. The trainer's pool then does
  not squeeze vLLM's pool and trip vLLM's sleep assertion `freed_bytes >= 0`. In disaggregated mode it calls
  both once per step. Otherwise blocks of varying sequence length (variable T) drift the pool up until the
  run is out of memory, at about step 150-200 on 1.5B with MATH.
- **`cfg.find_unused_parameters` is exposed.** The default False is correct for LoRA on attention and MLP
  projections.

Not done:

- **Weight sync into a sharded vLLM (TP > 1).** TP is tensor parallelism: vLLM splits one model over several
  GPUs. `tensor_parallel_size != 1` raises at init. The worker hard-codes `tp_rank = 0`, and
  `pack_ipc_handles` builds one handle per full tensor.
- **Dedicated eval workers (`cfg.eval_gpus`).** The field exists, but constructing the workers is a TODO.
  Evaluation reuses the rollout worker.

## Ideas for better training quality, to explore later

These notes come from the sweep of Qwen2.5-0.5B on GSM8K with DAPO, RLOO and LoRA-r16. Accuracy plateaus
around 50–52% by step 100 and stays there for the remaining 400 steps. Most learning is "produce
`\boxed{...}` and stop". Reasoning gains are marginal at this model size on this env.

- **Process Reward Models (PRM).** They reward each reasoning step, not only the correctness of the final
  answer. This is a strong signal for small models that struggle to produce coherent multi-step chains.
- **A length penalty in the reward function.** It discourages rambling explicitly. The gains are small but
  consistent. GSM8K and MATH have one, and it is off by default. It lowers the reward of a response that comes close
  to the length limit. Switch it on in the recipe, for example with
  `env_kwargs: {reward_overrides: {overlong_penalty: 1.0, overlong_buffer_tokens: 64}}`.
- **Learning-rate (LR) schedule experiments: done, all three negative.** `cfg.rl.eta_min_ratio` and
  `cfg.rl.lr_restart` are exposed. The tests used Qwen2.5-0.5B on GSM8K with DAPO-RLOO and LoRA-r16, for 500
  steps with the single seed 42. Each result gives the accuracy without and with the change.
  - `eta_min_ratio: 0.2 → 0.4` is within noise (53.2% and 52.4%).
  - `lr_restart: True` as a hard restart (a jump from eta_min to the peak in one step) is meaningfully worse
    (53.2% and 48.6%, about 2σ). KL and grad_norm spike at step 320 and do not recover. The hard restart
    knocked the policy into an inferior basin.
  - `lr_restart: True` as a soft restart (a linear ramp from eta_min to the peak over `warmup_steps`) is
    within noise (53.2% and 53.0%). It is soft enough not to destabilize, and gentle enough not to shake the
    policy out of its basin.
  - **Conclusion.** The 50–53% ceiling is structural at this model size on GSM8K. The LR schedule is not the
    bottleneck. Pushing past it requires a bigger model, a harder env or a different reward (PRM, length
    penalty).
- **A larger model: 1.5B disaggregated locally, 7B and larger on a cluster.** 0.5B is near its ceiling on
  GSM8K with this recipe. Configs exist for 1.5B and 0.8B already. 7B and larger need the cluster path.
- **A benchmark horizon of 200 steps with more seeds.** Most learning is done by step 100. Spending the
  wall-clock time on more seeds (3–5) at 200 steps gives better variance bars on the loss-comparison plot
  than single-seed runs of 500 steps.

## Two settings tested and decided

Two settings were tested, and each result fixed a default.

- **`compile_model` is off by default. With the current versions, `true` saves time.** Measured in December 2026
  with Qwen3-1.7B on MATH, one GPU and torch 2.13. The training part of a step takes about a quarter less time
  (2.9 → about 2.2 s), a whole step 8 to 12% less. The first step takes 9 to 24 s longer, depending on what is
  in the compile cache. A new shape of the batch can cost another 10 s once. So it pays off after about 30
  steps. The scores do not differ: 60.1% on MATH-500 compiled and 60.0% not compiled, three runs each. (The
  compiled runs also had gradient checkpointing off. That changes memory and time, not the numbers.)
  - In May 2026 the answer was the opposite, on 0.5B with DDP and older versions. Recompiles cost about 6
    minutes at the start, and the responses stayed at the cap of 192 tokens, against 130 without compilation.
    If the lengths of a compiled run look strange, repeat it without compilation.
- **`max_new_tokens: 192 → 256` on the colocated DDP DAPO config.** The cap rate is the share of responses
  that hit the token limit. The baseline cap rate is about 70% and drops to about 5% by step 100. Final
  accuracy is comparable (47–50% range, within noise). 256 is the new default for this config.

## CISPO algorithm changes

Earlier runs documented a collapse around step-200. It is now traceable to two interacting issues, both fixed
in the May 2026 commit. This section lists the five decisions of that commit and the ablation behind the new
default. IS stands for importance sampling.

**1. Canonical CISPO is now the default (eq. 5 only).** The previous implementation always applied the
token-dropping mask of MiniMax-M1 eq. 7. The mask zeroes the gradient of tokens where
`ratio > clip_cispo_high` and `advantage > 0`. That created an asymmetric trust region: tokens with a high
ratio and positive advantage stopped contributing, while tokens with negative advantage kept their full
gradient. The M1 paper presents eq. 7 as optional. vivace was running CISPO with the mask and attributing the
instability to CISPO. The mask is now opt-in through `rl.cispo_use_token_mask: true`. The default is the
canonical M1 recipe, eq. 5 with a clipped IS weight.

**2. `rl.cispo_normalization` is new.** Its values are token, sequence and hybrid, and the default is
`hybrid`. Token-level normalization was the previous hardcoded behaviour. It weights long sequences with
negative advantage disproportionately, which is exactly the "pattern collapse" failure mode that the M1
report calls out. Hybrid averages the token-mean and sequence-mean losses, so the loss depends less on
sequence length.

**3. Reductions run in fp32** in `compute_kl` and `compute_loss`. bf16 has only about 3 decimal digits of
mantissa precision, and summing thousands of log-probability differences in bf16 accumulates real error. All
reductions now cast to fp32 before the sum and the division.

**4. The default of `rl.kl_coef` stays at 0.02.** The May 2026 sweep validated this value as a stable anchor.
It is not the lowest one: the v1 benchmark runs GSPO, DAPO and CISPO at 0.01, and the CISPO recipe in the
README uses 0.005. Most configs set `kl_coef: 0.01` explicitly.

**5. The `clip_frac` metric has a new meaning.** It now reports the tokens whose IS weight was clipped, not
the tokens dropped by the mask (the mask is now opt-in). This matches the `clip_frac` of PPO.

**The 2×2 ablation** crosses the mask (on or off) with the normalization (token or hybrid). Its settings are
ep=4 (optimization epochs), 1.5B, gs=16 (group size), bs=2 (batch size), max=1024, lr=3e-5 and kl=0.02. The
table gives, for each mask and normalization, the accuracy in percent on gsm8k and math500, and the KL and
entropy at the step in the subscript.

| mask | norm  | gsm8k | math500 | KL₁₉₉ | entropy₁₉₉ |
|------|-------|-------|---------|-------|-----------|
| true  | token   | 74.75 | 39.00 | 0.084 | 0.33 |
| true  | hybrid  | 74.22 | 37.80 | 0.053 | 0.27 |
| false | hybrid  | **74.60** | **38.40** | **0.065** | **0.24** |
| false | token   | 73.09 | 35.40 | **0.285** | **1.94** ✗ collapsed |

Either stabilizer, the mask or hybrid normalization, prevents the collapse seen with neither. Canonical CISPO
with hybrid normalization is the principled default: it matches the algorithm the M1 paper claims and has the
lowest entropy at the end.
