# Architecture

This doc describes how vivace starts and coordinates its processes: the trainer and the rollout workers,
which are the vLLM engines that generate the answers the model trains on. It also compares this with other
open-source RL frameworks. Read it before you change how processes are started, or to see why vivace is built
this way.

Contents:

- [The process model](#the-process-model)
- [How vivace starts vLLM](#how-vivace-starts-vllm)
- [How other frameworks start their workers](#how-other-frameworks-start-their-workers)
- [Three choices that separate the frameworks](#three-choices-that-separate-the-frameworks)
- [Where vivace sits](#where-vivace-sits)
- [Async rollout: two ways to build it (v1.1 roadmap)](#async-rollout-two-ways-to-build-it-v11-roadmap)
- [Sources](#sources)

## The process model

vivace is single-controller: the trainer is the one controller, and vLLM runs as its child subprocess. Each
trainer rank (one process of the torchrun job) is a top-level Python process. It starts its own vLLM
EngineCore, the engine process, as a child subprocess.

- The child is started with `spawn`, not fork. vLLM forces this once CUDA is initialized in the parent, which
  it is by the time the model is on the GPU.
- The trainer ranks train together with DDP (PyTorch's DistributedDataParallel) and form the only
  `torch.distributed` group. The vLLM subprocesses are not in it.
- A vLLM subprocess talks to its parent rank through vLLM's queue-based `collective_rpc`, not through
  `dist.*`.

```
torchrun (--nproc_per_node=N)
├── trainer rank 0  ──spawn──→  EngineCore subprocess (rank 0's vLLM)
├── trainer rank 1  ──spawn──→  EngineCore subprocess (rank 1's vLLM)
└── ...
```

`WORLD_SIZE`, the environment variable set by torchrun, is just the number of trainer ranks. Weight sync, the
copy of the trainer's updated weights into vLLM over NCCL or CUDA IPC, runs only from trainer rank N to its
own EngineCore subprocess.

## How vivace starts vLLM

The code below is from [`vllm_worker.py`](../vivace/rollout/vllm_worker.py). Around the construction of the
engine it sets which GPUs the child sees and removes torchrun's environment variables, then restores both.

```python
old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
# Child reads physical ids: translate gpu_ids through any outer mask.
if old_visible:
    outer_list = [x.strip() for x in old_visible.split(",") if x.strip()]   # may be GPU-<uuid> / MIG-<uuid>
    physical_ids = [outer_list[g] for g in gpu_ids]
else:
    physical_ids = list(gpu_ids)
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(p) for p in physical_ids)
# Pop RANK/WORLD_SIZE/MASTER_*, or EngineCore joins torchrun's TCPStore.
saved_torchrun_env = {k: os.environ.pop(k) for k in _torchrun_env_keys if k in os.environ}

self.llm = LLM(**llm_kwargs)   # model, tensor_parallel_size, enable_sleep_mode=colocated, ...

# ...restore CUDA_VISIBLE_DEVICES (or del) and saved_torchrun_env
```

With tensor parallelism (TP > 1), vLLM itself starts additional worker processes inside the EngineCore and
forms its own NCCL group across them, independent of the trainer's process group.

## How other frameworks start their workers

The table compares vivace with other frameworks. The rollout backend is the engine that generates. Weight
sync is how updated weights reach that engine. Async generation means that generation keeps running while the
trainer trains.

| framework | architecture | rollout backend | weight sync | async generation | notes |
|---|---|---|---|---|---|
| **vivace** | single-controller, vLLM as child subprocess | vLLM | NCCL / CUDA IPC / disk | no (sync per step) | Minimal. One trainer process per DDP rank, and each owns its vLLM. |
| **TRL** ([huggingface/trl](https://github.com/huggingface/trl)) | single-controller, vLLM colocated or as separate server | vLLM | direct or HTTP | partial | The mainstream HF integration. Supports GRPO, DPO and PPO. |
| **OpenRLHF** ([OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)) | Ray actors (trainer, rollout, ref and critic are separate) | vLLM | NCCL via Ray | yes (async RLHF) | Ray and DeepSpeed. Mature, and popular for models above 70B. |
| **veRL / HybridFlow** ([verl-project/verl](https://github.com/verl-project/verl)) | Ray actors with named resource pools, hybrid controller | vLLM | NCCL | yes | By ByteDance. It powered DAPO. Resource pools per role. |
| **slime** ([THUDM/slime](https://github.com/THUDM/slime)) | three independent services (trainer, SGLang, HTTP router) | SGLang | HTTP weight push (the router fans out via NCCL on the inference side) | yes | By THUDM / Z.ai. Maximum process isolation, friendly to several machines. |
| **Miles** ([radixark/miles](https://github.com/radixark/miles), [LMSYS post](https://www.lmsys.org/blog/2025-11-19-miles/)) | fork of slime, with SGLang and Megatron-LM | SGLang | HTTP-style (via the slime infrastructure) | yes | The first with end-to-end FP8 sampling and training. Targets post-training of large MoE models. |
| **AReaL** ([inclusionAI/AReaL](https://github.com/inclusionAI/AReaL)) | fully async: generation streams continuously, training consumes batches as they are ready | vLLM | NCCL | **fully** async | By Ant Group and Tsinghua. About 2.77× speedup over sync at parity. |
| **NeMo-RL** ([NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL)) | orchestrated by Ray, several training backends (DTensor, Megatron-Core) | vLLM, Megatron | NCCL | yes | By NVIDIA. Replaces NeMo-Aligner. Trained NeMotron-3-Nano-30B. |
| **SkyRL** ([NovaSky-AI/SkyRL](https://github.com/NovaSky-AI/SkyRL)) | layered: skyrl-train, skyrl-agent and skyrl-tx (a Tinker-API backend) | vLLM (built on veRL) | NCCL | yes | By the Berkeley Sky Computing Lab. Targets long-horizon agents (SWE-Bench). |
| **MiniMax Forge** ([MiniMax-M1](https://github.com/MiniMax-AI/MiniMax-M1)) | agent-native RL with a layer that decouples engine and agent | proprietary | proprietary | yes | **Internal, not open-sourced.** The CISPO algorithm is published and the M1 weights are open. |
| **DeepSeek-R1 stack** ([deepseek-ai/DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1)) | not open-sourced (the training framework is kept private) | not known | not known | not known | Only the weights and the algorithm (GRPO) are public. Reproductions: [huggingface/open-r1](https://github.com/huggingface/open-r1), [TinyDeepSeek](https://github.com/FreedomIntelligence/TinyDeepSeek). |
| **Kimi K1.5/K2** ([MoonshotAI/Kimi-k1.5](https://github.com/MoonshotAI/Kimi-k1.5)) | not open-sourced | not known | not known | not known | The weights and the agent code are public, the RL framework is private. The paper describes a "simplistic RL framework", with no MCTS and no value functions. |

## Three choices that separate the frameworks

The frameworks differ in three independent choices.

**1. How the processes are organised**

- *Single-controller* (vivace, TRL). The trainer is one process tree per rank, and vLLM is a child
  subprocess. This is the easiest to debug and has the fewest moving parts. Its bottleneck is the serial
  Python work of the trainer.
- *Ray actors* (OpenRLHF, veRL, NeMo-RL, SkyRL). Each component is a Ray actor, and the driver is a thin
  coordinator. This suits async generation and several hosts. It costs a Ray dependency and harder failure
  modes.
- *Independent services* (slime, Miles). The components communicate over HTTP or gRPC. This gives maximum
  isolation and is best for several machines. It pays serialization overhead.

**2. When generation happens**

- *Synchronous* (vivace, TRL by default, OpenRLHF by default). The rollout phase blocks training. The gradient
  semantics are simple.
- *Asynchronous* (AReaL, OpenRLHF async, veRL, slime). Generation streams, and training consumes batches as
  they become ready. This gives more throughput, but it needs an off-policy correction, because batches come
  from older weights.

**3. Which inference engine**

- vLLM is the dominant one. It has PagedAttention, fused QKV and CUDA graphs.
- SGLang is used by slime and Miles. It has structured generation, RadixAttention and FP8 generation.
- Custom engines, such as Megatron generation, are rare. They are usually chosen to match the trainer's
  parallelism exactly.

## Where vivace sits

vivace is single-controller, with vLLM as a child subprocess and synchronous generation. That is the same
family as TRL's colocated mode. We accept these trade-offs:

- **No async generation.** This is simpler, but throughput is bounded by the serial cycle of rollout and
  training.
- **No Ray.** The dependency tree is simpler, but scaling beyond one node is harder. It would need a new
  architecture around Ray, or around HTTP services as in slime and Miles.
- **One vLLM subprocess per rank.** This costs memory on every rank. In return each rank's weight sync is
  independent, with no coordination overhead across ranks.

When these constraints bind, the natural growth path is the Ray-actor pattern (as in verl) for async RL on
several nodes. Until then this layout is enough for local research on 2–8 GPUs and for single-node clusters
at Runpod scale.

## Async rollout: two ways to build it (v1.1 roadmap)

This section is a plan. Nothing in it is built yet.

Async rollout generates batch N+1 while the trainer trains on batch N. The trainer then always lags the
rollout by one batch (a staleness of k=1), which makes training off-policy. The importance-sampling (IS) ratio
in the loss already handles this correction: CISPO's clipped IS weight bounds the gradient magnitude even at
that staleness.

Two paths were considered. Path A needs less rewiring than path B.

### Path A: a wrapper around `concurrent.futures.Future` (recommended for v1.1)

- **Size.** About 300-500 lines of code and 1-1.5 weeks of focused work.
- **How it works.** A background thread inside `vllm_worker` runs the existing `LLM(...).generate()` as a
  separate task. The trainer starts rollout N+1 before it calls `train_phase(N)`.
- **New main loop.** Submit rollout N+1, run `train_phase(N)`, sync the weights, wait for rollout N+1, repeat.
  The wait usually returns at once, because the rollout finished in parallel with the trainer step.
- **vLLM API.** It does not change. The path reuses everything that exists today.
- **Limit.** It is sufficient for k=1 staleness (a pipeline one step deep). Going deeper (k>1) would benefit
  from path B.

### Path B: `AsyncLLMEngine`

- **Size.** About 800-1200 lines of code and 2-3 weeks.
- **How it works.** `vllm_worker` switches from the synchronous `LLM(...)` to vLLM's `AsyncLLMEngine`, with
  continuous request submission and async generators.
- **Weight sync.** Its lifecycle changes, because the engine has its own event loop and request queue.
- **When it is right.** It is the right architecture if v1.2 or later wants k>1 staleness, continuous request
  submission, or one rollout engine shared by several trainer DDP groups. For v1.1 it is overkill.

### What stays the same under both paths

- The loss math, which already handles off-policy data through the IS clip.
- The reward, the dataset and the optimizer.
- The colocated IPC path (trainer and vLLM on one GPU). Async matters only in disaggregated mode (separate
  GPUs).
- The KL anchor (the KL penalty toward the reference model). Rollout staleness does not affect it.

### Open risks to check before committing

1. **NCCL weight broadcast during an active rollout.** It is untested whether the weight-sync broadcast can
   run while vLLM is in the middle of `generate()` on the receiving GPUs. Run a half-day smoke test on 1.5B
   before sinking time into the trainer refactor. If vLLM holds CUDA streams in a way that blocks the
   broadcast, the design needs a barrier.
2. **Invalidation of vLLM's prefix cache on weight updates.** Async helps only if the rollout does not
   prefill again on every weight push. Verify that the cache lifecycle works with continuous LoRA weight
   updates.
3. **Drift of the IS ratio at k=1.** With staleness, more tokens hit `clip_cispo_high=5.0`. Add
   `median_is_ratio` and `p99_is_ratio`, and watch `clip_frac` (the share of clipped IS weights). If more
   than 5% get clipped, widen the cap.
4. **The accuracy gap between disaggregated and colocated may persist.** We measured about 30-40% slower
   convergence for synchronous disaggregated with 2+2 GPUs (two train, two generate). Half of that gap comes
   from gradient variance: the DDP all-reduce is 2-way there and 4-way in colocated. Async does not fix that.
   It only recovers the throughput. Async disaggregated might end up with the throughput of colocated and
   slightly worse accuracy. That is acceptable for the memory-bound case (14B and larger) but not a clear win
   at 7B.

### Suggested order of work for v1.1

1. Smoke-test the NCCL broadcast during `generate()` (half a day).
2. Implement path A (about 1 week).
3. Validate async against sync for correctness at 1.5B, 200 steps and 3 seeds (half a day).
4. Sweep the disaggregated throughput on 4×H200, at 1.5B and 7B (about 1 day of GPU time).

The throughput sweep is the figure for the v1.1 write-up: "async unlocks N× rollout throughput at disagg
without accuracy regression."

## Sources

The papers, repositories and posts this doc draws on:

- [OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework](https://arxiv.org/pdf/2405.11143)
- [veRL/HybridFlow: A Flexible and Efficient RL Post-Training Framework](https://github.com/verl-project/verl)
- [AReaL: A Large-Scale Asynchronous RL System for Language Reasoning](https://arxiv.org/html/2505.24298v2)
- [Miles intro post, LMSYS](https://www.lmsys.org/blog/2025-11-19-miles/)
- [NeMo RL Documentation](https://docs.nvidia.com/nemo/rl/latest/index.html)
- [SkyRL, UC Berkeley Sky Computing Lab](https://sky.cs.berkeley.edu/project/skyrl/)
- [MiniMax-M1 announcement](https://www.minimax.io/news/minimaxm1)
- [Kimi K1.5 paper](https://github.com/MoonshotAI/Kimi-k1.5)
- [HuggingFace Open-R1 reproduction](https://github.com/huggingface/open-r1)
