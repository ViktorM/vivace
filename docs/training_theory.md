# Training theory: the reasons behind vivace's choices

The docstrings in the code say what a function does. This doc says why: it collects the theory, the pitfalls
and the references behind choices in the trainer. Read it before you make a change that is not obvious to
`Trainer`, `VLLMRolloutWorker` or `weight_sync`.

## Contents

- [Why LoRA is wrapped before DDP](#why-lora-is-wrapped-before-ddp)
- [How the reference model is handled](#how-the-reference-model-is-handled)
- [Tokenizer settings that must be right](#tokenizer-settings-that-must-be-right)
- [The memory budget in colocated mode](#the-memory-budget-in-colocated-mode)
- [Pitfalls when constructing vLLM](#pitfalls-when-constructing-vllm)
- [LoRA hot-swap through disk](#lora-hot-swap-through-disk)
- [Why vLLM sleeps and wakes in colocated mode](#why-vllm-sleeps-and-wakes-in-colocated-mode)
- [A primer on torch.distributed](#a-primer-on-torchdistributed)
- [DDP or FSDP](#ddp-or-fsdp)
- [References](#references)

---

## Why LoRA is wrapped before DDP

LoRA (through peft) adds small trainable adapters to the frozen model. DDP trains one model copy per GPU
(see [DDP or FSDP](#ddp-or-fsdp)). `Trainer.__init__` builds the model in this order:

1. Load the base model (HF, bf16, `low_cpu_mem_usage=True`) and move it to its GPU with `.to(device)`.
2. Wrap it in LoRA: `peft.get_peft_model(base, lora_cfg)`.
3. Call `gradient_checkpointing_enable(use_reentrant=False)`, if enabled.
4. Wrap it in DDP: `DDP(model, device_ids=[self.device.index])`.

The order matters for two reasons:

- **LoRA comes before DDP.** DDP synchronises the gradients of the parameters it sees when it wraps the model.
  The LoRA parameters must already exist at that moment.
- **The model is moved to its GPU before DDP.** DDP reads the device when it wraps the model.

`device_ids` must be the GPU the model is on, not `local_rank`. The two differ when the trainer's GPUs are
not the first ones of the machine, for example with `trainer_gpus=[2,3]` and no outer `CUDA_VISIBLE_DEVICES`
mask. The same holds for the `device_id` of `init_process_group`: NCCL refuses a tensor on another GPU.

For full fine-tuning (no LoRA), skip step 2.

## How the reference model is handled

RL uses a reference model for the KL penalty, which keeps the policy close to the model it started from.
There are two strategies.

**With LoRA (preferred).** There is no separate reference model. `rollout_phase` wraps the reference call to
`compute_token_logprobs` in `with self._inner_model.disable_adapter():`, so the forward pass goes through the
base weights. This costs no extra VRAM, and it is skipped entirely when `kl_coef == 0`.

**Without LoRA.** The trainer needs a frozen deep copy of the model:

```python
ref_model = copy.deepcopy(base_model)
ref_model.eval()
for p in ref_model.parameters():
    p.requires_grad_(False)
```

The copy takes about 2× the VRAM of the model. That is fine for models up to 1.5B and painful for 7B and
larger.

## Tokenizer settings that must be right

Three settings must be in place, or generation and training break:

- **`padding_side="left"`.** Generation requires it. Right-padding shifts the generated tokens to wrong
  positions.
- **`pad_token = eos_token`.** Some models have no pad token in their HF default, and generation raises an
  error when it is unset.
- **`model.config.use_cache = False` during training.** Otherwise gradient checkpointing complains.

Set the first two before any `generate` call. Forgetting them is the most common generation bug.

## The memory budget in colocated mode

In colocated mode the trainer and vLLM share one GPU in turns. In disaggregated mode each has its own. This
section says what limits memory in colocated mode and which values the shipped configs use.

vLLM is built with `enable_sleep_mode=True`, because without it `sleep()` frees zero bytes. It goes into
level-1 sleep right after generation and wakes before the weight sync (the copy of the trainer's new weights
into vLLM). The trainer therefore has the whole card while it trains. What binds is the awake phase, when the
trainer's weights, LoRA and Adam state sit next to vLLM's `gpu_memory_utilization`.

The shipped values of `gpu_memory_utilization` are:

- 0.7 for 0.5B colocated.
- 0.65 for 1.5B colocated with DDP on 2×4090. At 0.7 the run went out of memory in the weight sync once the
  desktop took 2.4 GB.
- 0.42 for 3B colocated with DDP. While vLLM is awake, 5.8 GB of weights sit in both the trainer and vLLM. At
  0.5 the run went out of memory at `wake_up` on the GPU that also held the desktop.
- 0.8 for the disaggregated yamls, and 0.7 where every weight is trained: the new weights arrive beside vLLM's
  share.

Two more rules apply:

- Never set `expandable_segments` in colocated mode. It breaks the CUDA memory pools of sleep mode (PyTorch
  #147851).
- On 24 GB, 1.5B on MATH and 0.5B with every weight trained also need `gradient_checkpointing: true`.

## Pitfalls when constructing vLLM

The worker builds the vLLM engine with these settings, for these reasons:

- **CUDA graphs stay on.** `enforce_eager` defaults to False. Level-1 sleep and the in-place IPC or NCCL sync
  keep virtual addresses stable, so the graphs survive both.
- **Dtypes match exactly across trainer and vLLM** (bf16 by default). A mixed dtype makes the in-place weight
  copy fail in mid-broadcast.
- **The engine's GPU is set through `CUDA_VISIBLE_DEVICES`.** vLLM starts an `EngineCore` subprocess that
  inherits this variable when it is spawned. `torch.cuda.set_device()` does not propagate to it. The worker
  therefore sets the variable (physical ids) around `LLM()`.
- **torchrun's variables are hidden for the same window.** The worker pops
  `RANK/LOCAL_RANK/WORLD_SIZE/MASTER_*`, because the EngineCore otherwise tries torchrun's TCPStore.
- **`enable_lora=True` only on the disk-sync path.** NCCL and IPC ship merged base weights (base plus LoRA
  update). `enable_lora` re-parents vLLM's linear weights under `.base_layer.weight`, which breaks the name
  matching of the broadcast spec.
- **`logprobs_mode="processed_logprobs"`.** The vLLM v1 default, `raw_logprobs`, ignores temperature, while
  `compute_token_logprobs` uses `logits/T`.

## LoRA hot-swap through disk

This is the minimal sync path, `weight_sync_method: disk`, for LoRA only. The trainer saves the adapter, and
the worker makes vLLM load it:

```python
# trainer (rank 0, then barrier); adapter_path defaults to /dev/shm
self._inner_model.save_pretrained(adapter_path)
# worker: bump lora_int_id; pass the request on every generate()
self._lora_counter += 1
self._current_lora = LoRARequest(f"adapter-{n}", lora_int_id=n, lora_path=adapter_path)
```

vLLM caches adapters by `lora_int_id`. The id must be incremented on every sync. Otherwise vLLM silently
serves the stale adapter, and training looks broken for no reason.

This path always works but is slow, about 300-500 ms per sync. Move to IPC or NCCL when performance matters.

## Why vLLM sleeps and wakes in colocated mode

vLLM's KV cache (the stored attention keys and values of the sequences it generates) is the biggest VRAM
consumer during a rollout. `rollout_phase` therefore puts vLLM to sleep right after `generate`. The work that
follows (rewards, advantages, recomputing log-probabilities) is on the trainer side and needs the memory:

```python
gc.collect(); torch.cuda.empty_cache()   # stable baseline for vLLM's freed_bytes >= 0 check
self.llm.sleep(level=1)                  # weights → CPU, KV discarded; needs enable_sleep_mode=True
```

`wake_up()` runs after `train_phase` and before `sync_weights()`. The order matters: a sync into a sleeping
engine writes to unmapped pages and crashes the worker.

## A primer on torch.distributed

This section explains the parts of `torch.distributed` that the trainer relies on.

PyTorch's distributed package uses one of three backends:

- **NCCL** is NVIDIA's library for collective communication from GPU to GPU. It is fast and is the default for
  training.
- **GLOO** is the CPU fallback. It works without CUDA and is slow.
- **MPI** is rarely used with PyTorch.

Every process needs four environment variables. The table gives each variable and its meaning.

| Var | Meaning |
|---|---|
| `RANK` | global process ID (0..world_size-1) |
| `LOCAL_RANK` | number of the process on this node, from 0. Its GPU is `trainer_gpus[LOCAL_RANK]` |
| `WORLD_SIZE` | total processes across all nodes |
| `MASTER_ADDR` + `MASTER_PORT` | rendezvous TCP/file store |

`torchrun --nproc_per_node=N` sets all four. Under SLURM, read them from `SLURM_PROCID`, `SLURM_LOCALID` and
so on, and export them as environment variables.

`dist.init_process_group(backend="nccl")` opens NCCL communicators between all ranks in the world. After this
call `dist.broadcast`, `dist.all_reduce` and `dist.barrier` work. Each NCCL communicator costs some hundreds
of MB of GPU memory per device, so do not create subgroups without a reason.

Weight sync does not use the default `torch.distributed` group. It uses a separate `StatelessProcessGroup`
(Pattern A). [`weight_sync_approaches.md`](weight_sync_approaches.md) explains why.

## DDP or FSDP

Both train one model on several GPUs. They differ in where the parameters live.

**DDP (DistributedDataParallel).** Every rank keeps a full copy of the model. During the backward pass,
autograd hooks all-reduce the gradients across ranks. When the backward pass returns, all ranks have the same,
averaged gradients. The cost is N NCCL all-reduces per backward pass, bucketed for efficiency. Use DDP when
the model and the optimizer state fit on one GPU and you want the highest throughput per step.

**FSDP (FullyShardedDataParallel).** The model itself is sharded across ranks. Each rank holds 1/N of the
parameters and gathers a full parameter only when the forward or backward pass needs it. The cost is an extra
all-gather per layer. Use FSDP when the model and the optimizer state exceed one GPU, typically from 7B up.

vivace targets DDP first, because Qwen2.5 0.5B–1.5B fit easily, and graduates to FSDP for 7B and larger.

### What FSDP changes for weight sync

An FSDP trainer holds sharded parameters. Before it broadcasts them to vLLM, it must gather them:

```python
with FSDP.summon_full_params(model, writeback=False):
    # named_parameters() now yields unsharded views
    sender_broadcast_loop(...)
```

DDP does not need this, because each rank has the full parameters.

## References

- [PyTorch distributed](https://pytorch.org/docs/stable/distributed.html)
- [PyTorch DDP tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [vLLM docs](https://docs.vllm.ai/en/latest/)
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF): Ray-actor RLHF, a reference for weight sync and the
  scheduler
- [verl](https://github.com/volcengine/verl): HybridEngine, with sophisticated resharding between the training
  and generation layouts
- [slime](https://github.com/THUDM/slime): by THUDM / Z.ai (GLM post-training), a clean separation of trainer
  and SGLang over HTTP
- [TRL vLLM integration](https://huggingface.co/docs/trl/main/en/vllm_integration): HuggingFace's
  client/server-mode pattern
- [vLLM RFC #31848: Native weight syncing APIs](https://github.com/vllm-project/vllm/issues/31848): the future
  stable API
