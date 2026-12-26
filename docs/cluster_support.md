# Cluster support: which provider to rent from and how to run there

This doc is for anyone who plans a vivace run that does not fit on the local
machine with 2× 4090. It says how to scale up to multi-node H100 and B200
jobs, and which provider to rent from. It goes with
[`docs/architecture.md`](architecture.md), which describes the process model,
and [`docs/weight_sync_approaches.md`](weight_sync_approaches.md).

Contents:

- [Why the local machine is not enough](#why-the-local-machine-is-not-enough)
- [Which provider to use](#which-provider-to-use)
- [Hyperbolic: full nodes of H200 and B200](#hyperbolic-full-nodes-of-h200-and-b200)
- [How the providers compare](#how-the-providers-compare)
- [Implementation plan in four phases](#implementation-plan-in-four-phases)
- [Risks and known traps](#risks-and-known-traps)
- [Sources](#sources)

Three terms come back throughout:

- **Rollout** is the phase of a training step in which vLLM, the inference
  engine, samples answers to the problems. A **trajectory** is one sampled
  answer.
- In a **disaggregated** run the trainer and vLLM have separate GPUs. In a
  **colocated** run they share GPUs.
- A **rank** is one trainer process of a multi-GPU (DDP) run. There is one
  rank per GPU.

## Why the local machine is not enough

The local machine with 2× 4090 has carried the v1 benchmark
(`docs/v1_results.md`): 5 algorithms (GRPO, DAPO, GSPO, CISPO, Dr.GRPO) × 3
seeds, with Qwen2.5-1.5B and LoRA of rank 16. Beyond that, it hits three
limits:

- **Effective batch.** A gradient step uses only 64 trajectories: batch size 1
  (problems per micro-batch) × group size 8 (answers per problem) × 4
  accumulation steps × 2 GPUs. Most of the RL instability patterns that we observed at
  this scale resolve with bigger batches. Paper recipes (MiniMax CISPO at 512
  H800s, DeepSeek R1) need effective batches of cluster size to be reproduced
  faithfully.
- **Model size.** Qwen2.5-7B with LoRA fits on one H100 but not on one 4090.
  Full fine-tuning of 7B, and any larger model, needs FSDP, which spreads one
  model across several GPUs.
- **Seed sweeps.** A 200-step Math run takes about 53 min, and the 15 runs of
  the v1 matrix took about 13 h one after the other. A cluster runs them in
  parallel in about the wall-clock time of one run.

## Which provider to use

This is the decision, with the reasons for it:

- **Primary: Runpod Secure Cloud.** We use it for single-node H100 work and
  for small-cluster runs of up to 8 GPUs, for these reasons:
  - It has the cheapest credible on-demand H100 and B200 ($2.39–3.39/hr for an
    H100 80GB).
  - It runs our own Docker image. The uv venv of vivace builds into an image
    cleanly, with no rewrite of the way runs are launched.
  - Its network volumes keep checkpoints from one pod (a rented container) to
    the next, at $0.07/GB/mo.
  - Its Instant Clusters give multi-node InfiniBand (1,600–3,200 Gbps RoCEv2)
    with a 3-min spin-up, for when we need more than 8 GPUs.
- **Secondary: Modal.** It suits cheap development and convenient seed sweeps.
  Its `modal run train.py` and `.map(seeds)` workflow is the best of its kind.
  It bills nothing while idle, so development cycles cost nothing. It is worth
  setting up once vivace boots cleanly on Runpod and we have a working H100
  baseline to port.
- **Third option: Nebius preemptible B200 ($3.05/hr).** It gives B200 speed at
  the price of an H100, but only in the EU and with the risk of eviction. We
  park it as an option for long batch jobs that tolerate a restart.
- **Skipped.** We skip Lambda, because its clusters are by reservation only.
  We skip Together, because its 8-GPU minimum rules out iteration on a single
  H100. We also skip the other reserved-only options of the cs336 list (see
  [Sources](#sources)).

## Hyperbolic: full nodes of H200 and B200

This section was added 2026-12-14. It describes the next candidate for the
larger-scale runs, which are the 1-2-4-8 scaling curve of Phase 2 and the
8-GPU runs. [Hyperbolic](https://app.hyperbolic.ai/) rents single cards and
full 8-card nodes on demand, both 8× H200 and 8× B200. Its console showed
spare H200 and B200 nodes in mid-December 2026. The decision above is
unchanged until a run there has been made.

The table is from its public pages, read 2026-12-14. Each column is one card
type. Prices are "starting from" and are refreshed weekly by the provider. The
console has the price of the hour.

| Property | H200 141 GB | B200 192 GB |
|---|---|---|
| Card-hour, from | $3.99 | $5.99 |
| 8-card node-hour, from | $31.92 | $47.92 |
| Node shapes listed | 1× and 8× | 8× |
| Regions listing 8× nodes | us-southeast-2, us-southeast-4, jp-east-2 (RoCE); us-east-1 (Ethernet) | eu-west-6 (RoCE) |
| bf16 peak of the node (vendor figures, dense) | 7.9 PFLOP/s | 18.0 PFLOP/s |
| Memory bandwidth per card | 4.8 TB/s | 8 TB/s |
| Dollars per PFLOP-hour at peak | 4.03 | 2.66 |

- **Billing.** Billing is by the hour, with no minimum term. The account is
  funded by card (from $5). Reserved terms under a year exist, but no reserved
  price is published.
- **Machines.** They are VMs with root SSH, with Ubuntu, NVIDIA drivers and
  Docker preinstalled, and a REST API launches them. Persistent volumes exist
  in some regions only, so check the region before relying on `/workspace`
  surviving a stop.
- **Not on the public pages.** The pages do not give the CPU cores, RAM and
  local disk of a node, or the current stock. The console shows sold-out
  shapes and changes hour to hour.

### H200 or B200

The B200 node costs 1.5 times the H200 node per hour. A run is cheaper on
B200 only if B200 finishes it more than 1.5 times faster.

- **On paper it does.** A B200 has 2.3 times the bf16 arithmetic of an H200,
  which bounds training, and 1.7 times the memory bandwidth, which bounds
  sampling.
- **Measured, it has not yet.** The only B200 runs so far were on 2× B200 in
  May 2026 with Qwen2.5-1.5B, before flash-attn was built for that card. They
  did 1.0 to 1.4 times the model arithmetic per card of that month's H100
  runs, at 3 % of the card's peak. Below 1.5 times, the same run costs more on
  B200.
- **What B200 adds besides speed.** It has 192 GB a card, enough for a 32B
  model with the sampler and the trainer on one card. An H200 has no room for
  that.
- **What B200 needs.** It needs the CUDA 13 `devel` image of Phase 1, because
  sm_100 kernels are compiled at first model load.

So the choice is a measurement, not an estimate. Run the same recipe (model,
batch, token budget, seed) for one hour on one node of each kind, and compare
the two in dollars per million trained responses. That costs about $80 plus
set-up time. Until that number exists, H200 is the default for runs that must
finish, and B200 is the node to bring up beside it.

## How the providers compare

The tables below compare prices, GPU types and features, mostly of Modal and
Runpod, and estimate what a run costs.

### What each GPU type costs per hour

The prices are per hour and on demand (Secure tier on Runpod).
Spot/preemptible variants are in parentheses where available. The numbers are
from public pricing pages as of 2026-05-13, so verify them before a launch.
Each row is one GPU type at one provider, and each column is a number of GPUs.
A hyphen means that no price is listed.

| GPU type | 1× | 2× | 4× | 8× | multi-node 16× |
|---|---|---|---|---|---|
| **A100 80GB SXM (Runpod)** | $1.49 | $2.98 | $5.96 | $11.92 | - |
| **A100 80GB PCIe (Runpod)** | $1.39 | $2.78 | $5.56 | $11.12 | - |
| **H100 80GB SXM (Runpod)** | $2.99 | $5.98 | $11.96 | $23.92 | $47.84 (Instant Cluster) |
| **H100 80GB (Modal)** | $3.95 | $7.90 | $15.80 | $31.60 | $63.20 (`@clustered` beta) |
| **H200 141GB (Runpod)** | $3.59 | $7.18 | $14.36 | $28.72 | $57.44 |
| **H200 141GB (Modal)** | $4.54 | $9.08 | $18.16 | $36.32 | $72.64 |
| **B200 192GB (Runpod)** | ~$5.99 | ~$11.98 | ~$23.96 | ~$47.92 | sales-only |
| **B200 192GB (Modal)** | $6.25 | $12.50 | $25.00 | $50.00 | `@clustered` beta |
| **B200 preemptible (Nebius)** | $3.05 | $6.10 | $12.20 | $24.40 | - |
| **H200 141GB (Hyperbolic, 2026-12-14)** | from $3.99 | - | - | from $31.92 | - |
| **B200 192GB (Hyperbolic, 2026-12-14)** | - | - | - | from $47.92 | - |
| **RTX PRO 6000 96GB Blackwell** | $2.69 on Runpod (2026-12-21). Some smaller clouds list ~$1.50–2.00/hr (to verify, a 2025–26 release). | | | | |

### Which GPU type to choose

Each GPU type suits a different kind of vivace work:

- **A100 80GB** is the cheapest credible option for a first end-to-end
  validation ($1.49/hr SXM, $1.39/hr PCIe). It has the same 80 GB of memory as
  the H100 80GB, so configs written for H100 work unchanged, at about half the
  compute throughput. Use it for the first cluster smoke tests and to validate
  the image pipeline, then switch to H100 or H200 for the actual experiments.
- **H100 80GB SXM** is the sweet spot for our scale of 1.5B models and 7B
  models with LoRA. Memory becomes a limit with full fine-tuning of 7B or with
  longer contexts.
- **H200 141GB** has the same compute as an H100 and about 1.7× the memory. It
  is worth the +20% price when full fine-tuning of 7B, sequences longer than
  4K, or larger effective batches matter. The big win in our regime is that we
  can raise group size and batch size further without gradient checkpointing,
  which saves memory but slows every step.
- **B200 192GB** is the Blackwell flagship, with about 1.8–2× the performance
  of an H100 and more memory. It is justified once we move to models of 13B
  and larger, or to a CISPO replication at paper scale. **It needs CUDA 12.8
  or newer** for sm_100 support, and 13.x is recommended.
- **RTX PRO 6000 (Blackwell, 96 GB)** has an interesting price for its
  performance for solo research. It has the Blackwell architecture and more
  memory than an H100 80GB SXM at about 60% of its price per hour: $2.69 on
  Runpod, against $4.39 (both on 2026-12-21; the H100 price in the table above
  is from May). Smaller providers have it too (Lambda 1-Click, FluidStack, Cudo).

### How Modal and Runpod differ besides price

Each row of the table is one feature, with what Modal and Runpod offer for it.

| Feature | Modal | Runpod |
|---|---|---|
| Multi-node | `@clustered` beta, up to 64 GPUs, **forces 8 GPUs per node after 2026-05-31** | Instant Clusters of 2–8 nodes (up to 512 GPUs via sales) |
| Network | 3,200 Gbps RoCE | 1,600–3,200 Gbps InfiniBand/RoCEv2 |
| Image | Custom `modal.Image` DSL (cached layers) | Raw Docker, closer to the current vivace flow |
| Storage | `modal.Volume` (write-once/read-many) and an S3 mount | Network Volumes ($0.07/GB/mo, persistent) |
| Idle billing | **$0 when the container exits** | A pod is billed while it runs. Stopped pods still pay for storage. |
| Cold start | under 1 s | ~30–90 s to boot a pod, ~5 min for a cluster |
| Dev workflow | `modal run train.py` from a laptop | SSH or `runpodctl`. Build and push the image first. |
| Job fan-out | `.map` and `.spawn` make a sweep over N seeds trivial | Manual, via the REST API or `runpodctl` |

### Estimated time and cost of a 500-step CISPO math run (1.5B)

The estimates start from the local machine with 2× 4090, at group size 8,
batch size 1, 4 accumulation steps and at most 768 new tokens per answer.
There, 500 steps took about 2.5–3 h of wall-clock time before the performance
fixes of June 2026, and a 200-step run takes about 53 min now. At cluster
scale we can raise group size and batch size much higher and reduce gradient
accumulation. The rollout itself runs about 2–3× faster on H100, H200 and
B200. The estimates assume that we tune the recipe accordingly.

Each row of the table is one machine. The columns give the estimated
wall-clock time of the run, its cost at each provider, and the model that such
a machine typically trains.

| Setup | Est. wall-clock time | Cost on Runpod | Cost on Modal | Typical model |
|---|---|---|---|---|
| **2× H100 SXM** (disaggregated: trainer and vLLM) | ~30 min | ~$3 | ~$4 | 1.5B LoRA |
| **2× H200** (more memory for a bigger batch) | ~25 min | ~$3 | ~$4 | 1.5B–7B LoRA |
| **2× B200** (faster and more memory) | ~15–20 min | ~$3–4 | ~$4 | 1.5B–7B LoRA |
| **4× H100 SXM** (DDP×2, disaggregated) | ~25 min | ~$5 | ~$7 | 1.5B–7B LoRA |
| **8× H100 SXM** (DDP×4 disaggregated, or DDP on all cards) | ~30 min | ~$12 | ~$16 | 7B–13B full fine-tuning |
| **8× B200** | ~20 min | ~$16 | ~$17 | 13B+ full fine-tuning |
| **2-node × 8× H100** (16 GPUs) | ~25 min | ~$20–25 | ~$26–32 | 30B+ full fine-tuning or paper-scale ablations |

These estimates are rough. The real figures will depend on whether rollout or
training is the bottleneck, on how far we raise the effective batch, and on the
model size.

**Scaling is not linear.** With more GPUs we tend to train *bigger* models,
not run the same small model faster. The 1.5B LoRA recipe saturates on rollout
long before 8 GPUs help. Use the 2× rows for the current model scale. Move to
4–8 GPUs only for models of 7B and larger, or for ablations over several
recipes.

**Seed sweeps and ablations get cheap fast at cluster scale.** A matrix of 3
seeds × 5 variants (15 runs) on 2× H100 costs about $45 in total.

## Implementation plan in four phases

The phases are in the order of the work. The first is done, the configs of the
second exist, and the last two have not started.

### Phase 1: Runpod with 2× 80GB (done May 2026)

This phase produced a Docker image and a validated run on two rented cards.

We skipped a 1× disaggregated baseline, because real vivace runs use at least
2 GPUs: the trainer and vLLM are on separate cards, as on the desktop.
`experiments/math_1.5b_80gb.yaml` on one GPU is the 1× point instead. It is colocated and
belongs to Phase 2.

1. `docker/Dockerfile` builds the image.
   - The base is `nvidia/cuda:13.0.1-devel-ubuntu24.04` for all GPU types.
     This CUDA version covers the sm_100 architecture of the B200, and one
     base keeps H100, H200 and B200 identical.
   - `uv sync --frozen` installs from `uv.lock` (torch 2.13.0+cu130 and vLLM
     0.32.0).
   - **Stay on `devel`.** vLLM and flashinfer compile sm_100 kernels with nvcc
     at first model load, and the `runtime` image lacks nvcc. On `runtime`,
     H100 works and B200 crashes.
   - `HF_HOME=/workspace/hf_cache` and `WANDB_DIR=/workspace/wandb` are set in
     the image. `WANDB_API_KEY` comes from the environment of the pod.
   - `docker/entrypoint.sh` starts sshd with Runpod's `PUBLIC_KEY`. It writes
     the environment of the venv to `/etc/profile.d/`, because SSH logins do
     not inherit Docker `ENV`. Then it runs `sleep infinity`. Training is
     launched by hand over SSH.
2. `docker/push.sh <version> [--latest] [--yes]` pushes the image as
   `ghcr.io/<user>/vivace:<version>` and as `:<git-sha>`. It pushes `:latest`
   only on request.
3. A Runpod template and a 500 GB network volume are set up. The volume is
   mounted at `/workspace` and holds `checkpoints/`, `wandb/` and `hf_cache/`.
4. The image was validated on 2× A100 80GB SXM with `math/cispo_2x80GB.yaml`:
   disaggregated, batch size 8, group size 8, 1 accumulation step, at most
   1024 new tokens and gradient checkpointing on. A step took 27 s. The recipe
   is in `docs/runpod_quickstart.md`.

### Phase 2: scaling study on 1/2/4/8 GPUs (configs added 2026-05-18, curve not yet run)

This phase measures how training scales from one GPU to eight.

The recipe `experiments/math_1.5b_80gb.yaml` gives every rank the same
work: batch size 2, group size 8 and 4 accumulation steps, which is 64
trajectories per rank per step. The global batch is therefore 64 × the number
of ranks: 64 / 128 / 256 / 512 trajectories per step. That is 1×–8× the 64 of
the v1 benchmark. `math/cispo_2x80GB.yaml` is the disaggregated counterpart at 64
trajectories per step.

The batch size is 2, so 16 responses go through the model at once. With 32 at
once, a GPU with 80 GB runs out of memory when they have 600 tokens each. This
was measured on 22 December 2026 on one RTX PRO 6000. PyTorch got only the
memory that a GPU with 80 GB would leave it:

| responses at once | tokens in each | memory needed, with vLLM asleep | training part of a step |
|---|---|---|---|
| 32 | 500 | 65.9 GB | 3.3 s |
| 32 | 600 | out of memory | |
| 16 | 500 | 36.0 GB | 3.0 s |
| 16 | 1,024 | 67.9 GB | 6.7 s |
| 32, with gradient checkpointing | 1,024 | 36.6 GB | 9.4 s |

It is one file for all four points, so every GPU does the same work at each of
them. An answer may have 1,024 new tokens. For 768, pass
`--max-new-tokens 768 --set vllm_max_model_len=1280`.

1. Run all four points on **one 8-GPU node**, on a subset of its GPUs for the
   smaller points. Never run them as four separate cloud invocations, because
   speed varies by 5–15% from host to host and the 8× point needs the real
   NVLink topology. Use H100 SXM for the numbers of the write-up, and A100
   only as a fallback when H100 is not available.
2. Disaggregated DDP pairs every trainer rank with one rollout GPU, and the
   trainer checks this at start. So the 4× point is `nproc_per_node=2` plus 2
   vLLM GPUs, or `nproc_per_node=4` colocated. The 8× point is 4 + 4, or
   `nproc_per_node=8` colocated. An uneven split needs a change in the trainer.
3. The 8× colocated run (512 trajectories per step) is the direct test of the
   hypothesis "small batch is the cause". The hypothesis is about the collapse
   at step 200 that was seen at 32 trajectories, and about the spread of 20
   points between seeds at 128 (2026-05-13).
4. **2× H200** is an alternative. It has the same compute as 2× H100 and the
   memory for a bigger group size without gradient checkpointing, which costs
   about 30% in step time.
5. Part of the deferred queue already ran in May 2026 as the colocated 4×H200
   set: Adam with a second beta of 0.95 and an epsilon of 1e-15, a KL
   coefficient of 0.02, and 2, 4 and 8 optimisation epochs. LoRA rank 32 and
   the rest remain.

### Phase 3: Modal port for seed sweeps (week 3, about 2 days)

This phase makes the trainer run on Modal, so that seeds run side by side.

1. Convert the Dockerfile build into a `modal.Image` (`.uv_pip_install`
   layers and `.add_local_dir`).
2. Wrap the trainer entrypoint in a `@app.function(gpu="H100:8",
   timeout=14400)` decorator.
3. Use `.map([seed_42, seed_43, seed_44])` to run 3 seeds at the same time.
4. Use a `modal.Volume` for checkpoints, and call commit() at the end of each
   run.

### Phase 4: multi-node Instant Cluster (when justified, about 1 week)

This phase is the first run on more than one node.

1. Rent a Runpod Instant Cluster of 2× nodes with 8× H100 each (16 GPUs in
   total).
2. Test torchrun with `--nnodes=2 --node_rank=$RANK --master_addr=...`
   inside the cluster.
3. Verify the performance of NCCL all-reduce across the InfiniBand fabric. The
   target is at least 80% of the single-node throughput at 16-GPU scale.
4. Run the first multi-node experiment: a CISPO replication in the style of
   ScaleRL, with `optim_epochs=16` and the hyperparameters of the paper.

## Risks and known traps

These are the things that can go wrong on the two providers:

- **Runpod Community Cloud is heterogeneous.** The CUDA and driver versions
  differ from machine to machine. Always use Secure Cloud for runs that you
  will resume.
- **Concurrent writes to a Runpod Network Volume corrupt files.** Each run
  writes to its own subdirectory. Do not share files between pods that run at
  the same time.
- **Modal's image DSL is not raw Docker.** Some pip flags do not translate.
  Plan 1-2 days for the port, and do not merge it until the tests of vivace
  pass on the Modal image.
- **Modal's `@clustered` beta enforces 8 GPUs per node (after 2026-05-31).**
  There are no `H100:4` clusters. For development jobs the size of the 2× 4090
  machine, stay local.
- **vLLM uses subprocesses.** vLLM starts one EngineCore child process per
  rank. We need to verify that this works under Modal's container model. Modal
  has historically preferred single-process functions, so a subprocess may
  need explicit permission or a different decorator.
- **The image is large.** vLLM, transformers, flash-attn, CUDA and torch add up
  to about 15GB even before the model weights. Plan for a slow first push.

## Sources

- [CS336: GPU compute providers of Stanford's LLMs class](https://cs336.stanford.edu/)
- [Modal pricing](https://modal.com/pricing), [Modal multi-node clusters (Beta)](https://modal.com/docs/guide/multi-node-training)
- [Runpod pricing](https://www.runpod.io/pricing), [Runpod Instant Clusters docs](https://docs.runpod.io/instant-clusters)
- Nebius B200 preemptible pricing (per the cs336 list, $3.05/hr)
- Lambda Labs and Together are on the list but are not recommended for the
  current phase.
- Hyperbolic, read 2026-12-14: [GPU prices](https://www.hyperbolic.ai/marketplace),
  [on-demand overview and region table](https://hyperbolic.ai/docs/on-demand/overview.md),
  [console](https://app.hyperbolic.ai/)
