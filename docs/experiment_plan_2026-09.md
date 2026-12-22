# Experiment plan, September 2026

This is the plan for the benchmark runs, as written at the date in its title. It is a record of that time and
is not kept up to date. It says which experiments run on which hardware, in which order and at what cost, and
what must be fixed before any of them starts.

The plan has three tiers of hardware, one software stack and one reward definition. Every number that reaches
the README comes from the same vLLM/torch stack and the same reward code, with 3 seeds. The table gives each
tier with its hardware, its role in the plan and its cost.

| tier | hardware | role | cost |
|---|---|---|---|
| 1 | 2×4090 (desk) | re-run the v1 tables on the new stack, and cheap decision experiments | free |
| 2 | 2×RTX PRO 6000 (96 GB each, Runpod) | axes the 4090 can't reach: batch, group size, sequence length, 7B | ~$1.5–2 / GPU-h |
| 3 | 1-2-4-8 × H100 SXM (H200 variant) | scaling curves, headline 7B cells, one best-perf record run | per `cluster_support.md` |

The sections come in this order: the gates that must land before any re-run, one section per tier, and the
decisions that the plan assumes.

Companion docs:

- The v1 benchmark plan, which is not in this repository, holds the targets, the base pass@K map and the eval
  protocol. It is still valid.
- [`v1_results.md`](v1_results.md) holds the results that exist.

The plan uses this shorthand:

- A **cell** is one entry of a results table: one model on one dataset with one algorithm.
- **traj/step** is the number of trajectories (sampled responses) per training step.
- **bs** is the batch size, and **gs** is the group size, the number of responses sampled per prompt.
- **GC** is gradient checkpointing.
- **Colocated** (colo) means that the trainer and vLLM share a GPU. **Disaggregated** (disagg) means that they
  have separate GPUs.
- **pp** is percentage points.

## 0. Gates: decide and land before any re-run

A gate is a fix or a decision that must be in place before the tables are re-run. Re-running the tables twice
is the expensive mistake. Everything below is a one-day punch list that changes what the runs measure.

1. **Stack.** The stack is vLLM 0.28, torch 2.13, transformers 5.16 and peft 0.20 (`uv.lock`, Dockerfile).
   (Note of 2026-12-21: `uv.lock` now has vLLM 0.32.0, torch 2.13.0, transformers 5.19.0 and peft 0.22.0.)
   Validate it on a GPU before the first re-run, with these checks:
   - `tools/vllm_upgrade_smoke.py` (a local script, not in this repository)
   - tests/test_weight_sync.py --method disk|nccl
   - a colocated run of twenty steps
   - a DDP run with two ranks
   - tests/probe_vllm_hf_logprob.py (logprobs_mode is still "processed")
   - one cycle of sleep, wake, sync and generate with `verify_weights_match`

   peft 0.20 may change the bf16 merge path, so re-check the drift probe.
2. **Reward definition, frozen.** Three fixes move the reward scale, so they land before tier 1, not after:
   - **The trailing-junk penalty of xmlcount is unbounded on capped responses**, that is, responses cut at
     the token limit. A capped MATH answer gets −8, against +3 for a correct one, and this is live in every
     MATH run. Cap the penalty at one tag's credit, and stop charging when the closing tag is missing.
   - **`strict_format_reward` has never fired.** It needs `</answer>\n`, and EOS strips it. Delete it or fix
     the regex. The 1.0 "format plateau" was 0.75.
   - **`soft_format` uses `re.match`, which is anchored, while its docstring says whitespace-tolerant.** Use
     `re.search`.
3. **Eval.**
   - Make gsm8k `is_correct` check the boxed answer first. Models trained on MATH write `\boxed{}` inside
     `<answer>`, and the tag+float matcher scores them 0. The gsm8k transfer numbers measured during those
     runs are therefore artifacts.
   - Score AIME at 7B as sampled avg@16 at T=0.7, not greedy. With 30 problems, greedy scores are quantized
     in steps of 3.3 pp.
   - Pin the dataset `revision=` on all six `load_dataset` calls.
4. **Reproducibility.** Write a `run_manifest.json` with the resolved config, the commit and its dirty flag,
   the package and CUDA versions, the dataset revisions, the seeds and the launch command.
   `aggregate_seeds.py` must exclude unfinished runs and print the seed list of each cell.
5. **Recipes that change cells.**
   - DAPO `clip_high` becomes 0.28 in every DAPO config. Five configs ship 0.2, including the README
     quickstart.
   - The temperature 0.7 is an artifact of the 0.5B pilot. Run an A/B at 1.5B first (tier 1, item A1), and
     regenerate the 3B and 7B configs from the result.
   - `rloo` and `dr_grpo` differ by the constant G/(G−1). Keep one estimator and relabel.
6. **Perf prerequisites for 7B (tier 3).**
   - Compute log-probabilities as a chunked `target_logit − logsumexp`, not as a full-vocab `log_softmax`.
     The [B,S,V] tensor is about 4.6 GiB in bf16 at B=16, S=1024. This change is what allows a larger
     micro-batch and gradient checkpointing off on 80 GB.
   - Build the dedicated eval worker of `eval_gpus` for 8-GPU runs.
   - Measure the behavior-policy gap once, to decide whether TIS is needed. The measurement compares vLLM's
     sampled logprobs with the HF logprobs of epoch 1 and takes the p99 of the token IS weight.

## 1. Tier 1: 2×4090 (free)

This tier re-runs the reference tables on the desk machine. All runs use colocated DDP, LoRA r=16 and 200
steps, and follow the protocol of `v1_results.md`. The wall-clock time per run comes from v2: gsm8k 1.5B
takes 17 min, MATH 1.5B 53 min, gsm8k 3B 35 min and MATH 3B about 1.8 h. The last one needs the desktop GPU
clear and a vLLM memory pool of 0.42.

The table gives each experiment with its id, what is run, the number of runs, the wall-clock time and the
reason.

| id | cell | runs | wall-clock | why |
|---|---|---|---|---|
| A1 | DAPO 1.5B/gsm8k, T ∈ {0.9, 1.0} × 3 seeds, paired with the existing T=0.7 | 6 | 1.7 h | fixes T for every later cell. The RLConfig default (0.9) disagrees with every shipped config |
| A2 | 1.5B/gsm8k, 5 algos × 3 seeds | 15 | 4.3 h | the reference table, on the new stack and reward |
| A3 | 3B/gsm8k, 5 algos × 3 seeds | 15 | 9 h | plan target #2. The DAPO cell exists (81.4 ± 0.8) but on the old stack |
| A4 | GRPO on MATH at 1.5B, three isolating arms with 3 seeds each: binary reward, grpo loss with rloo adv at kl 0.04, and grpo adv at kl 0.01 | 9 | 8 h | the release's biggest negative result currently has three confounds (adv_type, kl 0.04, dense shaping) |
| A5 | GSPO ε ∈ {0.01, 0.2}, 3 more seeds each at 0.5B | 6 | 1 h | 3/3 paired wins for 0.01 (+3.6 pp) at n=3 is suggestive. n=6 decides the preset |
| A6 | 1.5B/MATH, 5 algos × 3 seeds | 15 | 13 h | the second reference table |
| A7 | 3B/MATH, 5 algos × 3 seeds | 15 | 27 h | plan target #3. Better on tier 2 (see B3) unless the desk is idle for a week |

The order is A1, A2, A3, A4, A5, A6. A7 runs only if tier 2 is delayed. Without A7 this is about 37 h, or four
nights. Each cell is one wandb group per (algo, env), and `aggregate_seeds.py` runs once per group.

## 2. Tier 2: 2×RTX PRO 6000 Blackwell (96 GB each), new

This hardware is new in the plan. It is roughly 2–3× a 4090 in bf16, with 4× the memory. It covers the batch,
group and sequence axes and the 7B model, which the desk cannot hold, at a price where 3 seeds are affordable.

Two checks come first:

- The vLLM 0.28 wheel and the flash-attn 2.8 kernels must work on sm_120. Fall back to
  attn_implementation: sdpa if FA2 refuses.
- A 20-step colocated 7B LoRA smoke run must pass. It has 15 GB of weights in the trainer and in vLLM, and
  the KV cache in the rest.

The table gives each experiment with its id, what is run, the number of runs and the reason.

| id | cell | runs | why |
|---|---|---|---|
| B1 | Batch scaling, 1.5B/MATH, CISPO and DAPO: 64, 128, 256 and 512 traj/step (bs 1 to 8, gs 8), 1 seed each + 3 seeds at 128 and 512 | 12 | the hypothesis "small batch causes the step-200 collapse", and the throughput curve (tokens/s, s/step) for the perf story |
| B2 | Group size at fixed 256 traj/step, 3B/MATH: gs 8 / 16 / 32 (bs 32 / 16 / 8), DAPO, 3 seeds | 9 | informative groups on hard prompts, a hypothesis of the plan (DAPO and DeepSeek recipes use 16–64) |
| B3 | 3B/MATH, 5 algos × 3 seeds at 256 traj/step, GC off | 15 | the release 3B/MATH row (replaces A7) |
| B4 | 7B/math500 and 7B/aime25: DAPO, CISPO, GSPO × 3 seeds, 128 traj/step, max_new 1024 (2048 for AIME) | 18 | plan targets #1 and #4 without H100. GRPO as one extra seed-3 baseline |
| B5 | Horizon: CISPO and Dr.GRPO 1.5B/MATH at 400 steps × 3 seeds | 6 | decides 200 vs 400 for paid 7B cells (rule: keep 400 only if the math500 gain from step 200 to step 400 exceeds 2× the seed std) |
| B6 | Long CoT: 3B/MATH at max_new 2048 and 4096, DAPO, 3 seeds | 6 | AIME-style budgets, and the cap-rate and length dynamics with the fixed xmlcount |
| B7 | Colocated DDP×2 vs disaggregated (trainer + vLLM) at 7B, 50 steps | 2 | the topology decision for tier 3 (vivace's step is sequential, so disagg idles a card in every phase. Expect colo to win until async rollout exists) |
| B8 | Full FT 1.5B (fp32 masters) vs LoRA r=16 / r=64, DAPO, 3 seeds | 9 | only after the full-FT fix (pure bf16 at lr 1e-6 rounds every update away) |

This is about 75 runs of 0.5–1.5 h each, about $200–300. The order is the smoke run, B7 (it informs tier 3
early), B1, B3, B4, B2, B5, B6, B8.

## 3. Tier 3: Runpod 1-2-4-8 H100 SXM (H200 variant)

This tier measures scaling over the GPU counts in the heading and runs the headline cells. These points stay
from the v1 benchmark plan and `cluster_support.md`:

- One 8-GPU node, with GPU subsets for all four points. Never four separate rentals.
- H100 SXM for the writeup numbers, A100 only as a fallback.
- 3 seeds per headline cell.
- The training step time is reported separately from the eval time.

Changes and additions:

1. **Two scaling curves, not one.** The existing `math/cispo_{1,2,4,8}x80GB_colo.yaml` family is *weak*
   scaling: 64 traj per rank, so the global batch grows with N. Add *strong* scaling: the global batch is
   fixed at 512 traj/step, and grad_accum shrinks with N. Strong scaling is what "best performance for a
   fixed recipe" means. Weak scaling is the batch-size study. Report both speedup curves, plus the accuracy at
   matched traj/step.
2. **Topology per GPU count.** Colocated DDP×N is the default: all cards generate, then all train.
   Disaggregated N/2 + N/2 is measured once at N=2 and N=8 as the comparison. TP (tensor parallelism, one
   vLLM model split over several GPUs) is TP=1 throughout, because 7B LoRA fits one 80 GB card in both roles.
   TP=2 and FSDP therefore leave the v1 plan. Asymmetric splits (2 vLLM + 6 trainers) need a trainer change
   and are not for v1.
3. **Best-perf record run.** This is 7B/MATH on 8×H100 (and 8×H200 if available), with these settings:
   - chunked logprobs
   - gradient checkpointing off where memory allows
   - a vLLM pool of 0.6–0.7
   - `vllm_max_num_seqs` 512
   - per rank bs 8 × gs 8 × accum 1, which gives 512 traj/step
   - CUDA graphs on, fastokens on, and a dedicated eval GPU

   Report generated tokens/s, s/step, GPU-hours to 200 steps, time-to-60% math500 and the final accuracy.
   This is the number the README leads with.
4. **Headline accuracy cells trimmed.** 7B/math500 and 7B/aime25 × {DAPO, CISPO, GSPO} × 3 seeds (+ GRPO
   once) is about 24 runs instead of 45. The 3B cells come from tier 2. 7B/gsm8k runs only after the
   boxed-first matcher, because the "template artifact" verdict was measured through the broken matcher.
5. **H100 vs H200 at N=2**, with the same recipe. The H200's 141 GB allows GC off and 2× the KV pool. This
   gives one cost/perf datapoint per GPU-hour.
6. **Manifests and pinned data** for every paid run. Crashed runs are excluded from aggregates.

The order and the cost follow, with prices per `cluster_support.md`:

1. A 7B smoke run that times colo against disagg on 2×H100, 20 steps (~$3).
2. The weak and strong scaling curves at 1.5B and 7B, with CISPO and DAPO, 1 seed, 200 steps (≈ 16 runs,
   ~$150).
3. The headline 7B cells, 3 seeds (≈ 24 runs, ~$150).
4. The record run (~$50).
5. The H200 variant of steps 1 and 4, if the SKU is available.

The whole tier costs roughly $400 before H200.

## Decisions this plan assumes (owner's)

These decisions are the owner's to make:

- Reward fixes (xmlcount cap, strict_format, soft_format) land before tier 1: yes or no.
- Temperature and DAPO clip_high follow A1 and the config corpus: yes or no.
- 3B/MATH moves to tier 2 (B3) instead of 27 desk-hours (A7).
- Tier 3 runs the trimmed headline set (24 runs), not the 45-run matrix. The 2×2 factorial (z-scored vs
  centered advantage × token vs sequence weighting) is the attribution experiment behind it and can replace
  named-algo cells if preferred.
- AIME is scored avg@16 at 7B.
