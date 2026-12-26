# vivace

vivace is a research codebase for reinforcement learning (RL) post-training of language models, and
potentially of vision-language models. A pretrained model answers problems, a reward function scores the
answers, and the model trains on the scores. vivace is minimal by design, laid out to be extended, and built
for research and fast iteration.

This page is for someone new to the repo. Contents:

- [What vivace is](#what-vivace-is)
- [What is built and what is planned](#what-is-built-and-what-is-planned)
- [What vivace is not](#what-vivace-is-not)
- [Install](#install)
- [Run a first training](#run-a-first-training)
- [The two execution modes](#the-two-execution-modes)
- [Score a model without a training run](#score-a-model-without-a-training-run)
- [Benchmark results](#benchmark-results)
- [The CISPO recipe](#the-cispo-recipe)
- [Repository layout](#repository-layout)
- [How to add a loss variant](#how-to-add-a-loss-variant)
- [How to add a benchmark](#how-to-add-a-benchmark)
- [Tests](#tests)
- [Where to read on](#where-to-read-on)

## What vivace is

The goals of vivace, in order:

1. **Readable.** The composable zoo of policy-gradient (PG) losses lives in a single file that you can
   understand in one sitting.
2. **Hackable.** You swap loss functions, advantage estimators, reward functions, benchmarks and rollout
   backends freely with config switches. A rollout is the generation phase of a training step.
3. **Fast.** Throughput is a design goal, not a later optimization. Rollouts run in the vLLM inference engine
   with CUDA graphs. In colocated mode vLLM sleeps while the trainer works, so one GPU serves both roles.
   Weight sync, the copy of the trainer's new weights into vLLM, happens in place over CUDA IPC or NCCL. No
   forward pass is redundant. A 200-step Qwen2.5-3B run on GSM8K takes about 35 minutes on two 4090s.
4. **Multi-GPU from day one.** There are [two execution modes](#the-two-execution-modes), disaggregated and
   colocated. Both use DDP (PyTorch's DistributedDataParallel).
5. **Multiple benchmarks.** GSM8K, MATH (Hendrycks train), MATH-500 and AIME 2024/2025/2026 sit behind one
   `Env` interface. An env is one benchmark. A run trains on one env and evaluates on many in the same step.
6. **Not a framework.** It is just code. [What vivace is not](#what-vivace-is-not) says what that excludes.

## What is built and what is planned

This is the roadmap: first what is built, then what is planned. Built so far:

- The composable PG zoo: GRPO, DAPO, GSPO, RLOO, Dr.GRPO and CISPO (with the MiniMax-M1 mask)
- The GSM8K env and the reward functions
- Single-GPU training with the Hugging Face (HF) sampler
- A vLLM rollout backend with LoRA hot-swap: the running engine takes the new weights over disk, NCCL or
  CUDA IPC. LoRA trains small adapter matrices beside the frozen model weights.
- Disaggregated mode, with separate rollout and trainer GPUs
- DDP across several trainer GPUs, colocated and disaggregated
- The MATH (Hendrycks or DeepMath-103K), MATH-500 and AIME envs
- A trainer with several eval envs

Planned:

- FSDP (PyTorch's FullyShardedDataParallel) for large models
- An Omni-MATH env
- An optional SFT (supervised fine-tuning) warmup path
- Agentic envs with tool use: rollout hooks for a calculator, Python and search
- RL with self-distillation
- Training of vision-language models (VLMs)
- Speedrun configs and a leaderboard

## What vivace is not

vivace does not try to be either of these:

- **A heavyweight framework.** There is no plugin system or DSL, no abstract factory soup and no command bus.
  The envs sit in one plain dict, `ENV_REGISTRY`. You can `pip install -e .`, subclass `Env` and call
  `register_env("my_env", MyEnv)` to plug a custom benchmark into a YAML-driven run. The codebase itself stays
  small enough to read end to end.
- **A replacement for verl, OpenRLHF, TRL or slime.** Those are excellent. vivace is for research and for
  experiments where those libraries get in the way.

## Install

Clone the repo, create a virtual environment with uv and install the package. The last command is optional.

```bash
git clone https://github.com/ViktorM/vivace.git
cd vivace
uv venv
uv pip install -e ".[dev]"

# Qwen 3.5 fast DeltaNet kernels (optional but ~3-5x faster)
uv pip install -e ".[qwen35]"
```

The stack is pinned to `torch==2.13.0` and `vllm==0.32.0`, for these reasons:

- torch 2.13.0 is the newest torch that flash-attn 2.8.3 compiles against as published. torch 2.14 headers
  need C++20.
- vLLM 0.32.0 is the newest vLLM built for that torch. vLLM 0.33 and 0.34 pin torch 2.14.0.
- pyproject routes torch to the cu130 wheel index, because the PyPI vLLM wheel is itself a CUDA 13 build.

`uv sync --frozen --extra dev` installs the exact locked set: vllm 0.32.0, torch 2.13.0+cu130, transformers
5.19.0, peft 0.22.0 and flash-attn 2.8.3. flash-attn builds from source and needs a CUDA 13 `nvcc`.

### Upgrade an existing environment

To upgrade an existing virtual environment:

```bash
uv pip install -e ".[dev]" --upgrade
```

Or upgrade the load-bearing packages explicitly:

```bash
uv pip install --upgrade "vllm==0.32.0" "transformers>=5.16.1,<5.20" "torch==2.13.0" "peft>=0.22"
```

## Run a first training

Two end-to-end recipes verify your set-up. Both train on GSM8K with LoRA r=16, the DAPO loss and RLOO
advantages. The colocated recipe runs Qwen2.5-0.5B-Instruct on one GPU. The disaggregated recipe runs
Qwen2.5-1.5B across two.

### Colocated: one GPU

The trainer and vLLM share one device.

```bash
vivace-train --config experiments/gsm8k_0.5b.yaml
```

Accuracy rises from a 0% baseline to about 43% in 200 steps. This was measured on two RTX 4090. One GPU sees
half the batch per step. vLLM sleeps during each train phase, so rollouts get most of the GPU.

`--algo gspo` or `--algo cispo` picks another row of the recipe's table `algos`.

### Disaggregated: two GPUs

The trainer runs on GPU 0 and vLLM on GPU 1.

```bash
vivace-train --config experiments/gsm8k_1.5b_disaggregated.yaml
```

This recipe trains Qwen2.5-1.5B with LoRA. The new weights go from GPU to GPU over NCCL.

### Smoke test

The smoke test is the colocated recipe cut to a few steps.

```bash
vivace-train --config experiments/gsm8k_0.5b.yaml --num-steps 5
```

Every run gets a folder of its own, `runs/<recipe>_<loss>_seed<seed>_<date>_<time>_<random number>`, or the
one that `--run-dir` names. A folder that already holds the results of a run is refused. Two runs at the
same time need two folders. `--print-config` prints every setting and stops. Set `WANDB_MODE=disabled` if
you want to skip wandb.
[docs/running_experiments.md](docs/running_experiments.md) has the full launch pattern, the sync-method
overrides and the comparison commands.

## The two execution modes

The mode decides how the trainer and vLLM share the GPUs, and with it the weight sync method.

### Colocated

The trainer and vLLM share GPUs and take turns through `vllm.sleep()` and `wake_up()`. This mode needs fewer
GPUs and uses CUDA IPC for zero-copy weight sync on the same device.

```
GPU 0: [ trainer ] <-> [ vllm worker ]   (single-GPU)
```

The weight sync is `ipc`, and a recipe need not say so. `nccl` is refused here, because NCCL cannot connect
two ranks (processes of a distributed job) on one device. `disk` works for LoRA only and is a slower fallback.

### Disaggregated

The vLLM rollout workers run on dedicated GPUs and the trainer on others. The trainer pushes updated weights
to vLLM over NCCL once per step, after all `optim_epochs` passes. A two-GPU set-up:

```
GPU 0: [ trainer        ] <--weight sync (NCCL)-- 
GPU 1: [ vllm worker    ] --generations-->
```

The weight sync is `nccl`, the default. `disk` works for LoRA only and is a fallback in both modes.

### Which config to start from

The table names a recipe for your situation.

| where you are | use |
|---|---|
| 1 GPU of 24 GB, first run | `experiments/gsm8k_0.5b.yaml` |
| 2 GPUs of 24 GB, one trainer | `experiments/gsm8k_1.5b_disaggregated.yaml` |
| 2 GPUs of 24 GB, five algorithms | `experiments/gsm8k_1.5b.yaml`, or `gsm8k_3b.yaml` |
| MATH instead of GSM8K | `experiments/math_1.5b.yaml`, or `math_3b.yaml` |
| every weight instead of LoRA | `experiments/gsm8k_0.5b_all_weights.yaml` (only short runs so far) |
| 1, 2, 4 or 8 GPUs of 80 GB | `experiments/math_1.5b_80gb.yaml` |

A recipe names only what differs from the defaults. These stand in `vivace/config.py`, and those of the block
`rl` in `vivace/algos/types.py`. A recipe does not list its GPUs: their number follows from
`torchrun --nproc_per_node`. Its first lines say how to start it, what a step samples and what it trains on.
Recipes of older experiments are in `vivace/configs/`.

## Score a model without a training run

```bash
vivace-eval --model Qwen/Qwen2.5-1.5B --adapter mine=runs/<run>/final_model --sets math500 aime26 \
    --max-new-tokens 1024 4096 --out scores.json
```

It scores the base model and every adapter on all sets, with the prompt and the check of the trainer. With
`--samples 8 --temperature 1` it also prints how many problems have a right answer among the eight (`any`) and
how many are right by majority (`vote`).

## Benchmark results

The benchmark ran five algorithms with 3 seeds each (7, 13, 42): Qwen2.5-1.5B base, LoRA r=16, 200 steps,
2×4090 (`experiments/gsm8k_1.5b.yaml` and `math_1.5b.yaml`). The table gives greedy accuracy in percent on the
full eval split, as mean ± sample standard deviation. The gsm8k column was trained on gsm8k, the math500
column on MATH.

| algo | gsm8k | math500 |
|---|---|---|
| GSPO | 72.20 ± 0.39 | 54.73 ± 0.76 |
| CISPO | 72.02 ± 1.25 | 54.87 ± 0.76 |
| GRPO | 71.85 ± 0.46 | 40.87 ± 2.54 |
| DAPO (ep=2) | 70.68 ± 1.14 | 52.20 ± 1.44 |
| Dr.GRPO | 70.33 ± 0.83 | 54.07 ± 1.90 |

![gsm8k, 5 algorithms × 3 seeds](docs/figures/v2_1.5b_gsm8k_5algo.png)
![math500, 5 algorithms × 3 seeds](docs/figures/math_1.5b_math500_5algo.png)

What the results say:

- The RLOO-family algorithms (Dr.GRPO, GSPO, DAPO, CISPO) land within about 2-3 percentage points (pp) of each
  other on both tasks. At this scale and budget the spread is recipe fit (learning rate, update count), not
  algorithm.
- GRPO matches the others on gsm8k but drops about 13 pp when training on MATH. GRPO z-scores each group (the
  answers sampled for one prompt). A group whose only spread is about 1e-3 of format jitter therefore gets the
  same unit-scale advantages as a genuine correct/incorrect split. On MATH most groups look like that, and
  noise dominates the gradient. RLOO-style advantages keep the raw spread, so those groups contribute almost
  nothing.
- Math training transfers: +17 pp on math500 over gsm8k training, at a gsm8k cost of about 4 pp. That is worth
  the roughly 2.7× longer rollouts if you can afford them.
- Full tables, per-seed numbers, A/B comparisons and wall-clock breakdowns are in
  [`docs/v1_results.md`](docs/v1_results.md).

## The CISPO recipe

The recipe is CISPO with the canonical IS clip (IS is importance sampling) and hybrid normalization, after
MiniMax-M1 ([arxiv:2506.13585](https://arxiv.org/abs/2506.13585)). It ran with a single seed. In the 3-seed
benchmark above, CISPO lands within about 2-3 pp of GSPO, DAPO and Dr.GRPO: a starting point, not a measured
win.

Each row of the table gives a config key, its value and the reason. M1 is the MiniMax-M1 paper, and ep is the
number of optimization epochs.

| key | value | rationale |
|---|---|---|
| `loss_type` | `cispo` | The clipped IS weight × `policy_logp`, with all token gradients preserved (M1 eq. 5). |
| `cispo_use_token_mask` | `false` | The optional PPO-style mask of M1 eq. 7, off by default. **Either** the mask **or** hybrid normalization stabilizes ep≥2. Both together add no extra benefit. |
| `cispo_normalization` | `hybrid` | The average of the token-mean and sequence-mean reductions. It defuses the length imbalance from long samples with negative advantage (M1 pattern-collapse section). |
| `kl_coef` | `0.005` | The math500 sweet spot. `kl=0` is also viable per the M1 paper. |
| `adam_beta2` / `adam_eps` | `0.95` / `1e-15` | The M1 Adam tuning for fast-moving RL gradient statistics. |
| `optim_epochs` | `4` | The number of passes over each rollout batch. `ep=2` works too. `ep≥8` collapses at fixed LR. |

The next table shows how the recipe scales with model size, as accuracy in percent: Qwen2.5 on the math env,
200 steps, 4×H200 colocated, single seed, May 2026.

| model | gsm8k | math500 |
|---|---|---|
| 1.5B | 75.5 | 41.2 |
| 3B   | 83.4 | 45.2 |
| 7B   | 91.4 | 50.8 (500-step) |

**A re-run is pending.** These numbers predate the math500 verifier fix of 2026-06-09. The 3B row is being
re-run under the v1 protocol on 2×4090, and 7B needs the cluster. Until then the 3-seed tables under
[Benchmark results](#benchmark-results) are the release numbers.

[`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md) has the canonical-vs-mask 2×2 ablation, the
fp32-reduction fix, and a note on the default `kl_coef` of 0.02.
[`docs/v1_results.md`](docs/v1_results.md) has the 3-seed tables.

## Repository layout

The tree shows where each part of the code lives.

```
vivace/                    # installable package
├── config.py              # the settings of a run, how a recipe is read, what is refused
├── algos/                 # Training methods (the math)
│   ├── types.py           # RolloutBatch, RLConfig, SFTConfig, preset factories
│   ├── policy_gradient.py # Composable PG zoo (GRPO, Dr.GRPO, DAPO, GSPO, RLOO, CISPO)
│   └── sft.py             # Optional SFT warmup (stub)
├── envs/                  # Benchmark wrappers behind a common Env interface
│   ├── base.py            # Env ABC + Example, and the prompt
│   ├── multiturn_base.py  # MultiTurnEnv, the interface for tool use (stub)
│   ├── math.py            # The table of maths sets with their pinned revisions, and one class for all
│   ├── math_python.py     # MATH with a Python tool (stub)
│   └── __init__.py        # ENV_REGISTRY + make_env + register_env
├── rewards.py             # Rule-based reward functions
├── rollout/               # Rollout backends
│   ├── hf_sampler.py      # HF generate (single-GPU dev)
│   ├── multiturn.py       # rollout loop for tool use (stub)
│   └── vllm_worker.py     # vLLM + weight sync (receive side)
├── train/
│   └── trainer.py         # The orchestrator
├── eval/
│   └── runner.py          # pass@1, maj@k
├── utils/
│   ├── stats.py           # TrainingStats + plots
│   ├── logging.py         # wandb wrapper, console logger
│   ├── manifest.py        # run_manifest.json: config, commit, versions, seeds
│   ├── perf.py            # Timer, throughput measurement
│   ├── profiling.py       # torch.profiler → Chrome trace
│   ├── weight_sync.py     # NCCL broadcast trainer → vLLM
│   ├── ipc_sync.py        # CUDA IPC same-GPU sync (colocated)
│   ├── checkpointing.py   # stubs (only the final adapter is saved)
│   └── distributed.py     # init, ranks, barriers, metric reduction
├── configs/               # recipes of older experiments
└── scripts/               # vivace-train, vivace-eval, plot; sft is a stub
experiments/               # the recipes (YAML)
tests/                     # pytest unit tests + GPU scripts: weight sync, vLLM↔HF probe, run compare
tools/                     # launch scripts, seed tables, plots, re-scoring
docker/                    # cu13 devel image + push.sh
docs/                      # v1_results, IMPLEMENTATION_NOTES, running_experiments, ...
```

## How to add a loss variant

A new loss is one branch in one function:

1. Open `vivace/algos/policy_gradient.py`.
2. Add a new branch to the `if/elif` ladder in `compute_loss`. Most variants are 5-15 lines.
3. Add the new value to the comment that lists the `loss_type` values in `RLConfig` and to `LOSS_TYPES`
   (both in `vivace/algos/types.py`).
4. Optionally add a row to the table `algos` of a recipe in `experiments/`.

That is all: no registry, no plugin file, no new files. Variants compose with any `adv_type` automatically.
For example, `loss_type` gspo with `adv_type` rloo gives GSPO with leave-one-out advantages without writing
anything new.

## How to add a benchmark

A maths set is one row in the table `SETS` in `vivace/envs/math.py`: the repository on the Hub, its revision,
its split and the number of problems. After that `make_env`, the recipes and `vivace-eval` know its name. Its
columns have to be called `problem` or `question`, and `answer` or `final_answer`. With other names the row
also needs a `parse` function.

Anything else is a class of its own. Inside the repo:

1. Create `vivace/envs/my_bench.py` with a subclass of `Env` from `vivace/envs/base.py`.
2. Implement `load_split()` and `reward_fn`. Override `format_prompt()` for another prompt than that of the
   maths sets, and `is_correct()` unless the answers are plain numbers.
3. Give it a name in `vivace/envs/__init__.py`: `ENV_REGISTRY["my_bench"] = MyBench`.
4. Point a config at it.

The other way is from your own package, when you have installed vivace with `pip install -e .`. Your env can
for example wrap OpenEnv or a private benchmark:

```python
from vivace.envs import register_env, Env

class MyEnv(Env):
    name = "my_env"
    def load_split(self, split): ...
    def format_prompt(self, example): ...
    # ...

register_env("my_env", MyEnv)
# then launch training with env_name: my_env in your yaml
```

The reward function and the verifier (`is_correct()`) are the contract. Everything else is up to you.

## Tests

The comment above each command says what it tests.

```bash
# Low-level NCCL broadcast smoke
python -m tests.test_nccl_sync

# 3-step weight-sync end-to-end (fresh / perturb / sync) against a backend
python -m tests.test_weight_sync --config <path> --method disk
python -m tests.test_weight_sync --config <path> --method nccl

# vLLM↔HF logprob equivalence probe (e.g. when debugging RL ratios)
python -m tests.probe_vllm_hf_logprob --model Qwen/Qwen2.5-0.5B-Instruct

# Compare N runs (per-step time, throughput, cumulative wall, training reward).
# First run is treated as the baseline for the wall-clock delta numbers.
python -m tests.compare_sync_perf  --runs runs/<a> runs/<b> runs/<c> \
                                   --labels A B C --out runs/cmp.png
```

[`docs/weight_sync_approaches.md`](docs/weight_sync_approaches.md) has the design rationale and the
failure-mode diagnostics.

## Where to read on

The docs folder has one file per topic:

- [docs/running_experiments.md](docs/running_experiments.md): launching runs, wandb logging, comparing runs
- [docs/architecture.md](docs/architecture.md): how the trainer and vLLM processes are started, and how other
  RL frameworks do it
- [docs/training_theory.md](docs/training_theory.md): the reasons behind choices in the trainer
- [docs/weight_sync_approaches.md](docs/weight_sync_approaches.md): weight sync here and in other frameworks
- [docs/vllm_integration_guide.md](docs/vllm_integration_guide.md): how vLLM output becomes the trainer's
  token tensors
- [docs/profiling.md](docs/profiling.md): profiling training steps
- [docs/v1_results.md](docs/v1_results.md): the full benchmark results
- [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md): what is built, what is a stub, notes from
  experiments
- [docs/cluster_support.md](docs/cluster_support.md) and
  [docs/runpod_quickstart.md](docs/runpod_quickstart.md): running on rented multi-GPU nodes
