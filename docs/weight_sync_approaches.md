# Weight sync approaches across RL frameworks

Weight sync is the copy of the freshly trained weights from the trainer into
the inference engine that samples the responses. This doc surveys how the
major RL-for-LLM frameworks do it, says which methods vivace uses, and shows
how to test them. Read it before you change the sync code or debug a sync that
hangs or delivers wrong weights. The survey is the background for the choice
in [What vivace landed on](#what-vivace-landed-on).

Contents:

- [The problem](#the-problem)
- [How other frameworks do it](#how-other-frameworks-do-it): slime, verl,
  OpenRLHF, TRL, Unsloth and vLLM's own API
- [Concurrency model (why we need a background thread)](#concurrency-model-why-we-need-a-background-thread)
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

**Status in vLLM 0.34: shipped.** `LLM` exposes `init_weight_transfer_engine`,
`start_weight_update`, `update_weights` and `finish_weight_update`
(`vllm/entrypoints/rl/offline.py`). The backends `nccl`, `ipc`, `sparse_nccl`,
`sharded_rdt` and `nccl_m2n` are under `vllm/distributed/weight_transfer/`.
The loader on the engine side maps checkpoint names onto fused (`qkv_proj`)
and TP-sharded parameters. vivace still uses its own `collective_rpc` path,
which is described below. Migrating would drop the name-fusion code, and it is
the route to TP > 1. The `ipc` backend, for a trainer and a sampler on the same
GPU, still needs `VLLM_ALLOW_INSECURE_SERIALIZATION=1` (`ipc_engine.py`).

## Concurrency model (why we need a background thread)

This section explains why the per-step NCCL sync of vivace runs its receiver
on a background thread.

Our implementation is Pattern A: the trainer process and the vLLM subprocess
share an NCCL group. In it, the sender and the receiver of a broadcast **must
be running at the same time**, because NCCL collective operations are
synchronous rendezvous points. If only one side has entered
`comm.broadcast(...)`, it blocks until the other side arrives.

In our architecture:

- The trainer is the main Python process. After `optimizer.step()`, it calls
  `sync_weights()`.
- The receiver must run in the vLLM EngineCore subprocess. That subprocess
  does not check for messages on its own. The only way to run code in it is
  `self.llm.collective_rpc(fn, args)`, which is **synchronous**:
  `collective_rpc` blocks the caller until the function returns on the worker.

Naive sequential code looks like this:

```python
# trainer main thread:
self.rollout_worker.update_weights(specs)   # blocks in collective_rpc...
sender_broadcast_loop(...)                  # never reached
```

The worker enters `receiver_broadcast_loop` inside `collective_rpc` and calls
`comm.broadcast(...)`. There it blocks and waits for the trainer to send. The
trainer is blocked in `collective_rpc` and waits for the worker to finish.
**This is a deadlock.**

### The threading solution

Run the call that triggers the receiver on a background thread, so that the
main thread can run the sender at the same time:

```python
def _trigger_receiver():
    self.rollout_worker.update_weights(specs)   # blocks this thread in collective_rpc

receiver_thread = threading.Thread(target=_trigger_receiver, daemon=True)
receiver_thread.start()

# main thread runs the sender — rendezvouses with the worker per broadcast
sender_broadcast_loop(self.model, specs, comm=..., src_rank=0)

receiver_thread.join()   # worker returned from collective_rpc by now
```

The timeline of one sync:

```
trainer main thread:           trainer receiver thread:              vLLM worker subprocess:
─────────────────────────      ─────────────────────────────        ────────────────────────────
thread.start() ─────────────▶  (thread begins)
                               collective_rpc(receiver_fn) ────▶    enters receiver_broadcast_loop
sender_broadcast_loop:                                              comm.broadcast #1 (blocks)
  comm.broadcast #1 ◀══════════════ NCCL rendezvous ══════════════▶ comm.broadcast #1 (completes)
  comm.broadcast #2 ◀══════════════ NCCL rendezvous ══════════════▶ comm.broadcast #2
  ...                                                               ...
  comm.broadcast #N ◀══════════════ NCCL rendezvous ══════════════▶ comm.broadcast #N
                                                                    returns from receiver_broadcast_loop
                               collective_rpc returns ◀─────────    (worker back in idle loop)
thread.join() ←────────────────(thread ends)
```

### Alternative patterns (not used here)

- **Async collective_rpc.** `LLM.collective_rpc` is sync-only through vLLM
  0.34. The coroutine variant exists only on `AsyncLLM`. It has fewer moving
  parts than threading, but we can reach it only if we switch engines
  ([architecture.md](architecture.md), Path B).
- **Persistent listener.** A thread is started inside the vLLM worker at init
  time. It loops on a queue or a pipe and triggers `receiver_broadcast_loop`
  when a sync is requested. This is what slime and some OpenRLHF variants do.
  It avoids the overhead of one `collective_rpc` per sync (~ms), but it is
  more invasive. You must inject a long-running thread into the worker, manage
  its lifecycle, and handle the cleanup on shutdown.
- **Split sender across threads.** When the sender has a lot of CPU-side work
  per broadcast, for example building fused tensors with `torch.cat`, that
  work can overlap with broadcasts that are in flight. The returns are
  marginal at this scale. Skip it until profiling says otherwise.

### Why the GIL does not get in the way

Python's GIL (the lock that lets only one thread run Python code at a time)
does not hurt us here. `comm.broadcast` and `collective_rpc` both release the
GIL while they wait on I/O or NCCL. So the main thread makes real progress in
`sender_broadcast_loop` while the receiver thread is parked in
`collective_rpc`.

### A trap: a crashed receiver thread hangs the trainer

Suppose the receiver thread crashes, for example because vLLM raises an
exception inside the function that was called over RPC. The main thread then
keeps broadcasting into the void, and hangs forever on the N+1th broadcast,
waiting for a receiver that is no longer there. To guard against this, capture
the exception of the receiver thread and re-raise it on join:

```python
receiver_exc = []
def _trigger_receiver():
    try:
        self.rollout_worker.update_weights(specs)
    except Exception as e:
        receiver_exc.append(e)
...
receiver_thread.join()
if receiver_exc:
    raise receiver_exc[0]
```

This is done for the init rendezvous in `Trainer.__init__`. The per-step
receiver thread of `_sync_weights_nccl` still does not do it.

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

vivace has three methods. You pick one with `weight_sync_method` in the YAML
config or with `--weight-sync-method` on the command line:

- **`nccl`** is for disaggregated mode only, in which the trainer and vLLM are
  on separate GPUs. It is the default there. It broadcasts directly from
  GPU to GPU through vLLM's `collective_rpc` and Pattern A
  (`StatelessProcessGroup` + `PyNcclCommunicator`). NCCL refuses two ranks on
  the same device, so init rejects it for colocated mode.
- **`ipc`** is the default in colocated mode, and init rejects it elsewhere.
  Colocated means that the trainer and vLLM share a GPU. The
  trainer takes CUDA IPC handles for its fused and base buffers once at init.
  vLLM's worker opens them and copies with a same-device memcpy each step. It
  is ~26% faster in wall-clock time than disk at 200 steps on Qwen2.5-0.5B
  with LoRA. See `vivace/utils/ipc_sync.py`.
- **`disk`** is the fallback, for LoRA only. It saves the adapter to a folder of
  its own in `/dev/shm` by default, and vLLM reloads it with `update_lora`. The
  trainer deletes this folder when it ends. `disk` works in any topology and is
  the slowest.

vivace does not use Ray orchestration (verl, OpenRLHF), an HTTP weight push
(slime) or separate trainer and rollout pools. A single-process trainer with a
vLLM subprocess is enough for 2×4090 and for clusters of Runpod scale.

Async generation is a separate axis and is not in scope. Revisit it for
multi-turn or tool-using RL.

## Testing

Validating the NCCL weight sync has two parts. A **low-level smoke test**
shows that the plumbing works. A **high-level verify test** shows that the
weights really match after a sync. Always run the smoke test first, because it
rules out infrastructure bugs before you debug higher-level logic.

### 1. Smoke test: NCCL plumbing

`tests/test_nccl_sync.py` builds a minimal vLLM worker on GPU 1. It sets up a
`StatelessProcessGroup` and a `PyNcclCommunicator` between the trainer (rank
0) and the worker (rank 1), then broadcasts a scalar and checks the received
value. There is no training and there are no model weights, only the
communication channel. Run it like this:

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -m tests.test_nccl_sync
```

Optional flags: `--trainer-gpu 0 --rollout-gpu 1 --model Qwen/Qwen2.5-0.5B`.

On success you should see this output:

```
[trainer] spawning vLLM on GPU 1...
[trainer] rendezvous at localhost:NNNNN, world_size=2
[trainer] worker init result: ['worker ready on cuda:0']
[trainer] sending: [42.0, 3.14, -8.125, 1e-06]
[worker] received: [42.0, 3.140000104904175, -8.125, 9.999999974752427e-07]
OK — NCCL comm works
```

The received numbers differ in the last digits, because they were sent as float32.

The worker prints its device as `cuda:0` because `CUDA_VISIBLE_DEVICES` is
remapped in the vLLM subprocess. Physically it is GPU 1.

#### Required environment

The script sets `VLLM_ALLOW_INSECURE_SERIALIZATION=1` automatically. This
variable is **required** on vLLM 0.19–0.34, where it is off by default
(`vllm/envs.py`). Without it, the default serializer refuses to pickle
user-defined callables through `collective_rpc`. The worker thread then fails
silently, and the trainer hangs at the TCP rendezvous.

`train.py::set_environment` sets it for `nccl` and `ipc` before `Trainer`
builds the vLLM subprocess. Any other script that ships
callables through `collective_rpc` must set it before vLLM spawns, or you must
export it in the shell.

#### Failure modes

- **`Timed out ... 1/2 clients joined`.** The worker never reached its side of
  the rendezvous. The usual cause is a pickling error on the worker side.
  Check the `[worker thread] ERROR: ...` line that the script prints. If that
  line is missing, the RPC is blocked somewhere before the error reporting, so
  check that `VLLM_ALLOW_INSECURE_SERIALIZATION=1` is set.
- **`OSError: [Errno 9] Bad file descriptor`** during `create_tcp_store`. This
  is a symptom of the failure above. The trainer's socket was cleaned up after
  the timeout.
- **`ImportError: ... PyNcclCommunicator`.** Your vLLM version does not expose
  it at `vllm.distributed.device_communicators.pynccl`. Check the import path
  for your version, or upgrade vLLM.
- **Values mismatch** (the received tensor does not equal the sent one). The
  NCCL path is broken on your hardware. This is extremely rare and usually
  points to a driver or topology issue.

### 2. verify_weights_match: end-to-end check against a sync backend

Once the smoke test passes, validate the full sync, first with disk and then
with NCCL. `tests/test_weight_sync.py` runs a 3-step protocol. It takes
`--method disk|nccl` and works in disaggregated mode only. `ipc` has no test
harness. The steps:

1. A fresh trainer and a fresh vLLM. Expect AGREE, because both sides loaded
   the same checkpoint.
2. Perturb the trainer's trainable parameters with gaussian noise. Expect
   DISAGREE.
3. Call `trainer.sync_weights()`. Expect AGREE again.

Step 1 passing proves that the comparator works on identical weights. Step 2
passing, that is detecting the disagreement, proves that the comparator can
tell different weights apart. Step 3 passing proves that the sync backend
really propagated the weights.

**First validate against disk, which is known to work:**

```bash
.venv/bin/python -m tests.test_weight_sync \
    --config vivace/configs/experiments/dapo_gsm8k_1.5b_profiling.yaml \
    --method disk
```

If all three steps pass, the test harness can be trusted. If one fails:

- **Step 1 fails.** Either `verify_weights_match` has a bug, or the baseline
  noise between HF and vLLM flipped the top-1 token. The gate is a top-1 match
  AND a top-5 overlap ≥ 0.6. `atol` is unused. Try another `--test-prompt`.
- **Step 2 fails.** The perturbation is too small to detect. Increase
  `--perturb-scale`.
- **Step 3** passes if and only if
  `max_logprob_diff ≤ max(3 × step 1's, 0.5)`. It has no top-1 gate, because
  peft's LoraLinear computes `base@x + B@(A@x)` and vLLM computes the merged
  `(base + B@A)@x`. The two are equal in math but not in bf16 floating-point
  arithmetic. A failure is NOT necessarily a sync bug. HF and vLLM use
  different attention, rotary and norm kernels. On a perturbed
  (ill-conditioned) model these differences amplify into large log-prob gaps,
  even with bit-identical weights. Try
  `--perturb-scale 0.001` to confirm. The default (0.01) keeps the model after
  the sync well-conditioned enough that the implementation noise stays
  bounded.

### 3. NCCL end-to-end

Only after (1) and (2) pass with disk, switch to NCCL:

```bash
.venv/bin/python -m tests.test_weight_sync \
    --config vivace/configs/experiments/dapo_gsm8k_1.5b_profiling.yaml \
    --method nccl
```

The expected output is the same. If step 3 fails with NCCL but passed with
disk, the bug is in the NCCL path. The most likely cause is a gap in the name
mapping (`canonical_named_parameters`, `strip_wrapper_prefixes`, or
`FUSION_GROUPS`). The order of the specs cannot diverge. The receiver iterates
over the same `specs` list that the sender ships over RPC, and
`receiver_broadcast_loop` asserts the shape and dtype of every tensor.

The diagnostics of the script print the top-k agreement and the maximum
log-prob difference for each step. They narrow the cause further:

- `agreement ≈ 0` means that the broadcast wrote to the wrong tensors (a name
  mismatch).
- `agreement ≈ 0.5` means a partial sync: some parameters landed and others
  did not.
- `agreement ≈ 0.8 + small diff` is likely only bf16 noise, and the test may
  actually be passing.

## Sources

- [vLLM RFC #31848: Native Weight Syncing APIs](https://github.com/vllm-project/vllm/issues/31848)
- [vLLM RFC #11399: Flexible Weight Sync for vLLM Workers](https://github.com/vllm-project/vllm/issues/11399)
- [Anatomy of RL Frameworks, by Hanif Leoputera](https://www.hanifleo.com/anatomy-of-rl-frameworks/)
- [TRL vLLM Integration Docs](https://huggingface.co/docs/trl/main/en/vllm_integration)
- [vLLM New Weight Syncing Example](https://docs.vllm.ai/en/latest/examples/offline_inference/new_weight_syncing/)
- [Accelerating RLHF with vLLM, vLLM Blog (OpenRLHF post)](https://blog.vllm.ai/2025/04/23/openrlhf-vllm.html)
- [Unsloth Vision RL post](https://www.unsloth.ai/blog/vision-rl)
- [verl HybridFlow Programming Guide](https://verl.readthedocs.io/en/latest/hybrid_flow.html)
