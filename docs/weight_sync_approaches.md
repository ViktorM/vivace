# Weight sync approaches across RL frameworks

Weight sync is the copy of the freshly trained weights from the trainer into
the inference engine that samples the responses. This doc surveys how the
major RL-for-LLM frameworks do it, says how vivace does it, and shows how to
test that. Read it before you change the sync code or debug a sync that
hangs or delivers wrong weights. The survey is the background for the choice
in [What vivace landed on](#what-vivace-landed-on).

Contents:

- [The problem](#the-problem)
- [How other frameworks do it](#how-other-frameworks-do-it): slime, verl,
  OpenRLHF, TRL, Unsloth and vLLM's own API
- [How generation is sequenced (sync vs async)](#how-generation-is-sequenced-sync-vs-async)
- [What vivace landed on](#what-vivace-landed-on)
- [Testing](#testing)
- [Sources](#sources)

## The problem

After each optimizer step, the freshly updated policy weights live in the
trainer. The inference engine (vLLM, SGLang, etc.) is still running the stale
weights. Before the next rollout phase, in which the engine samples new
responses, you must get the new weights into the inference engine. Ideally
this takes < 1% of the step time and does not rebuild the engine.

The designs vary along three axes:

1. **Process architecture.** A single process, several processes managed by
   torchrun, or actors orchestrated by Ray.
2. **Transport.** NCCL directly from GPU to GPU, CUDA IPC, HTTP serialization,
   or a shared filesystem. NCCL is NVIDIA's library for communication between
   GPUs. CUDA IPC lets two processes share memory on one GPU.
3. **Timing model.** Synchronous (the trainer waits for the sync every step),
   asynchronous (weights are pushed to a version queue, and the rollout uses
   the latest available), or fully decoupled (separate training and rollout
   pools).

## How other frameworks do it

Each subsection describes one framework along the three axes.

### slime (THUDM / Z.ai, Megatron-LM + SGLang)

- **Architecture.** There are three cleanly separated services. Training
  (Megatron), inference (SGLang) and a router run as independent processes.
  Even with `--colocate` they stay distinct processes that talk over HTTP
  through the router.
- **Transport.** The weights go over HTTP to the router's
  `/update_weights_from_tensor` endpoint. Underneath, SGLang's implementation
  uses NCCL on the inference side to scatter them across its TP
  (tensor-parallel) workers.
- **Timing.** The sync is synchronous, once per training step.
- **Name mapping.** slime uses `mbridge` to translate Megatron's sharded
  layout into the HuggingFace-style names that SGLang expects.
- **Pros.** Faults are isolated: a crash in inference does not take down the
  trainer. The services are easy to place on different hardware.
- **Cons.** HTTP serialization and deserialization are overhead compared with
  raw NCCL.

### verl (ByteDance, HybridEngine)

- **Architecture.** verl is orchestrated by Ray. A single
  `ActorRolloutRefWorker` class can host the actor, rollout and reference
  roles, or any subset of them. So the actor and the rollout can literally
  share the same GPU and Python process. Ray actors give fault isolation and
  placement.
- **Transport.** verl uses NCCL and CUDA IPC, orchestrated by a
  "HybridEngine". The HybridEngine reshards tensors in place between the
  training layout (FSDP DP×TP) and the generation layout (vLLM TP). The
  transfer is zero-copy when the two are colocated.
- **Timing.** The sync is synchronous. The HybridEngine "transforms single
  model in-place" through sharding managers. Its memory overhead is near zero,
  because the training-time and the generation-time tensors are the same
  underlying storage, only reshaped.
- **Name mapping.** Custom resharding code handles the FSDP unshard, the TP
  reshard and the name translation for vLLM.
- **Async variant.** The `AsyncServer` mode moves generation into asynchronous
  servers, one per conversation. It supports multi-turn with tools without an
  idle GPU. It reports a typical sync under 300 ms.
- **Pros.** It has the most advanced resharding in the ecosystem, and it
  scales to huge models.
- **Cons.** The abstraction is heavy, and it is hard to understand what is
  actually happening. It depends on Ray.

### OpenRLHF (original Ray-based RLHF framework)

- **Architecture.** OpenRLHF uses Ray actors, one per role (Actor, Critic,
  Reward, Reference). The Actor uses vLLM for generation. The Critic, Reward
  and Reference use HF/DeepSpeed forward passes.
- **Transport.** OpenRLHF uses NCCL or CUDA IPC. Rank 0 of the trainer forms a
  process group with all ranks of the inference engine and broadcasts each
  named parameter.
- **Timing.** The sync is synchronous, once per step.

**This is the pattern that vLLM's docs describe as the reference**: "having
rank 0 of the trainer form a process group with all ranks of the inference
engine". vLLM RFC #31848 codifies the OpenRLHF/slime pattern into a
first-class API.

### TRL (HuggingFace)

TRL has two modes:

- **Colocate mode** (the default). vLLM runs inside the trainer process and
  shares GPU memory with the training model. It is set with
  `vllm_mode="colocate"` in `GRPOConfig`. It is simple and uses the same
  device. The risk is memory contention.
- **Server mode.** vLLM runs as a separate process on dedicated GPUs.
  `trl vllm-serve --model ...` starts an HTTP server. The trainer talks to it
  with `vllm_client.generate(...)` for rollouts and with
  `vllm_client.update_named_param(name, param.data)` for weight sync.

Three more facts about TRL:

- **Transport.** Server mode uses NCCL under the covers for the actual weight
  transfer (through vLLM's `collective_rpc`), and HTTP only for coordination.
  For FSDP, TRL has a `sync_fsdp_params_to_vllm` helper. It traverses the
  modules post-order, unshards them through a context manager, and calls
  `update_named_param` per parameter.
- **LoRA handling.** If PEFT is enabled, TRL merges the LoRA adapter into the
  base weights, calls `update_named_param`, and then un-merges the adapter.
  This is **worse than necessary**, because it transfers the full base model
  every step even though only the adapter changed. But it is simple and
  correct.
- **Constraint.** The trainer and the vLLM server must be on different CUDA
  devices. TRL versions after v0.19.1 raise an explicit error if they collide.

### Unsloth

- **Architecture.** Unsloth is single-process and colocated. vLLM runs inside
  the training process, switched on by the `fast_inference=True` flag.
- **Transport.** **Shared buffers.** This is the interesting innovation.
  Unsloth shares the *same* physical memory between the training model and the
  vLLM model. Training modifies those tensors in place, and vLLM sees the
  updated weights on its next forward pass with zero transfer. The FP8 weights
  live in a single buffer that both the trainer and vLLM reference.
- **Timing.** The timing is implicit. No transfer is needed, because it is the
  same memory.
- **Pros.** The weight-sync overhead is literally zero. It cannot be beaten on
  a single node.
- **Cons.** It requires tight coupling between the training dtype and the
  inference dtype, and it patches vLLM's loader to share buffers. It does not
  generalize to multi-node or tensor-parallel set-ups.

### vLLM's native weight syncing API

vLLM is codifying the pattern in RFC #31848 (2026). This is the new proposed
API:

```python
# Trainer side: establish process group with inference workers
model_update_group = stateless_init_process_group(
    master_address, master_port,
    rank=0, world_size=1 + n_vllm_workers,
    device=torch.device("cuda:0"),
)

# Tell vLLM to prepare its side
handle = llm.init_weight_transfer.remote(
    WeightTransferInitRequest(init_info=NCCLInitInfo(
        master_address=master_address,
        master_port=master_port,
        rank_offset=1,           # vLLM workers start at rank 1
        world_size=1 + n_vllm_workers,
    ))
)
ray.get(handle)

# Per-step: send metadata, then broadcast
handle = llm.update_weights.remote(WeightUpdateRequest(
    update_info=NCCLUpdateInfo(
        names=[...], dtype_names=[...], shapes=[...],
    )
))
for name, p in train_model.named_parameters():
    model_update_group.broadcast(p, src=0, stream=torch.cuda.current_stream())
ray.get(handle)
```

This is the "ask then broadcast" pattern. The trainer tells the workers what
to expect, and then broadcasts while they receive. The workers loop over the
names in the declared order and write into their local copies.

When this API lands in stable vLLM, it is what everyone will use. For now,
most frameworks roll their own on top of `collective_rpc`.

**Status: shipped**, in vLLM 0.32, which vivace uses, and in 0.34. `LLM`
exposes `init_weight_transfer_engine`, `start_weight_update`,
`update_weights` and `finish_weight_update`
(`vllm/entrypoints/rl/offline.py`). The backends `nccl`, `ipc`, `sparse_nccl`,
`sharded_rdt` and `nccl_m2n` are under `vllm/distributed/weight_transfer/`.
The loader on the engine side maps checkpoint names onto fused (`qkv_proj`)
and TP-sharded parameters.

vivace keeps a shorter way of its own, which is described below. vLLM's `ipc`
backend, for a trainer and a sampler on the same GPU, needs
`VLLM_ALLOW_INSECURE_SERIALIZATION=1`. vivace's way does not. vLLM's `nccl`
backend, between two GPUs, needs a process group, and the trainer has to
broadcast while the call to vLLM is still running. vLLM's API is the route to
TP > 1, one vLLM on several GPUs. vivace does not have that yet.

## How generation is sequenced (sync vs async)

Separate from how the weights flow, there is the question of **when**
generation happens relative to training. There are four models:

- **Synchronous** (the most common, and what vivace does today). Step t is
  rollout, then train, then sync. The trainer is idle during the rollout, and
  the rollout engine is idle during training. It is simple to reason about and
  good enough for most workloads.
- **Async at request level** (verl AsyncServer, slime). Each conversation runs
  as an independent inference request. Training proceeds on whatever rollouts
  are finished. This matters a lot for multi-turn RL with tools, because
  otherwise the GPU is idle while it waits for a tool call.
- **Fully decoupled** (AReaL). Separate training and rollout GPU pools run
  continuously. The training pool reads whatever rollouts landed since the
  last step. The rollout pool uses whatever weights were last pushed. It needs
  off-policy corrections, because the rollouts are always stale. It has the
  highest utilization and the most complexity.
- **Pipelined** (Checkpoint-Engine, MoonshotAI). For very large models it
  stages the sync itself: `H2D → broadcast → reload` run as a pipeline. It
  reports updating a 1T-parameter model in ~21s across thousands of GPUs.

## What vivace landed on

vivace has two ways, and each of them works in both modes. The default is
`weight_sync_method: shared`, in `vivace/utils/weight_sync.py`:

1. For every weight that training changes there is one buffer on vLLM's GPU.
   vLLM's process opens the buffers once, at the start. This is CUDA IPC: two
   processes see the same GPU memory. The trainer may sit on the same GPU
   (colocated) or on another one of the same machine (disaggregated).
2. After a step the trainer fills the buffers. With LoRA a buffer gets
   `base + scale * B @ A`, computed in float32 and rounded once. The base
   weights are only read.
3. vLLM's own loader copies the buffers into its parameters, in place. The
   loader knows which layers vLLM keeps as one tensor, such as `qkv_proj`.
4. vLLM forgets its prefix cache. What it holds belongs to the old weights.

The trainer calls vLLM and waits, so the copy needs no thread and no second
process group. An error in vLLM's process reaches the trainer and stops the
run. For Qwen2.5-0.5B one copy takes 10 ms on one RTX PRO 6000. Between two of
them it takes 10 ms with LoRA and 30 ms without.

The buffers are extra memory on vLLM's GPU. With LoRA on the attention layers
of a 1.5B model they take about 0.3 GB. Without LoRA they are a second copy of
the whole model. With two GPUs the trainer opens vLLM's GPU for this, and that
takes 0.6 GB more there.

The other way is `weight_sync_method: disk`, for LoRA only. The trainer saves
the adapter to a folder of its own in `/dev/shm`, and vLLM adds it to its own
base model (`update_lora`). The trainer deletes the folder when it ends. This
is slower. It uses nothing of the code above, so it can check it.

Older recipes name two ways that are gone. `nccl` was a broadcast from GPU to
GPU, and `ipc` was for one GPU. Both names now mean `shared`. Commit `d896214`
still has their code. This document had a chapter "Concurrency model" then. It
explains why such a broadcast needs a second thread, and how the trainer and
vLLM wait for each other without one. To read it:
`git show d896214:docs/weight_sync_approaches.md`.

vivace does not use Ray orchestration (verl, OpenRLHF), an HTTP weight push
(slime) or separate trainer and rollout pools. A single-process trainer with a
vLLM subprocess is enough for 2×4090 and for clusters of Runpod scale.

Async generation is a separate axis and is not in scope. Revisit it for
multi-turn or tool-using RL.

## Testing

`tests/test_weight_sync.py` compares checksums: vLLM must hold exactly the
trainer's weights. It needs GPUs, but no recipe and no run:

```bash
CUDA_VISIBLE_DEVICES=0   python -m tests.test_weight_sync --model Qwen/Qwen2.5-0.5B
CUDA_VISIBLE_DEVICES=0,1 python -m tests.test_weight_sync --model Qwen/Qwen2.5-0.5B --sampler 1
```

The first line tests one GPU, the second one two. `--all-weights` tests the
copy of a run without LoRA. Start the script in the folder of the code that it
should test. It checks:

- An untrained policy leaves the checkpoint in vLLM as it is.
- After a change of the adapter exactly the trained weights have changed in
  vLLM, and they are the trainer's, bit by bit.
- vLLM has a place for every trained weight.
- Nothing that vLLM had cached is left.
- The same holds after vLLM has slept (on one GPU).
- With the untrained policy again, vLLM holds the checkpoint again.
- A copy that fails in vLLM's process raises its error in the trainer's.

The tests without a GPU, `tests/test_merged_buffers.py` and
`tests/test_training_run.py`, cover the merged weights and the order of sleep,
wake, copy and sampling.

## Sources

- [vLLM RFC #31848: Native Weight Syncing APIs](https://github.com/vllm-project/vllm/issues/31848)
- [vLLM RFC #11399: Flexible Weight Sync for vLLM Workers](https://github.com/vllm-project/vllm/issues/11399)
- [Anatomy of RL Frameworks, by Hanif Leoputera](https://www.hanifleo.com/anatomy-of-rl-frameworks/)
- [TRL vLLM Integration Docs](https://huggingface.co/docs/trl/main/en/vllm_integration)
- [vLLM New Weight Syncing Example](https://docs.vllm.ai/en/latest/examples/offline_inference/new_weight_syncing/)
- [Accelerating RLHF with vLLM, vLLM Blog (OpenRLHF post)](https://blog.vllm.ai/2025/04/23/openrlhf-vllm.html)
- [Unsloth Vision RL post](https://www.unsloth.ai/blog/vision-rl)
- [verl HybridFlow Programming Guide](https://verl.readthedocs.io/en/latest/hybrid_flow.html)
