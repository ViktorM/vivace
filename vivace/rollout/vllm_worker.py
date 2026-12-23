"""vLLM rollout worker: fast generation + weight sync.

Two modes:
  - DISAGGREGATED: worker runs on dedicated GPUs; trainer pushes weights over NCCL.
  - COLOCATED: share GPUs; weights via CUDA IPC; level-1 sleep (weights→CPU, KV dropped) between phases.
"""

from __future__ import annotations

import torch
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.distributed.utils import StatelessProcessGroup
from vivace.utils.weight_sync import receiver_broadcast_loop, BufferPool
from vivace.utils.weight_sync import handles


def _init_nccl_on_vllm_worker(worker_self, master_addr, master_port, rank_offset, world_size):
    """Build Pattern A NCCL comm inside the vLLM worker subprocess.

    Invoked via `collective_rpc`. Module-scope (not nested) so cloudpickle
    doesn't capture the enclosing VLLMRolloutWorker, whose `llm` field holds
    a non-picklable `_queue.SimpleQueue`.
    """
    from vllm.distributed.utils import StatelessProcessGroup
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    import torch

    # TODO: for TP>1, derive the worker's tp_rank from vLLM's distributed env
    # instead of hard-coding 0.
    tp_rank = 0
    my_rank = rank_offset + tp_rank

    pg = StatelessProcessGroup.create(
        host=master_addr, port=master_port,
        rank=my_rank, world_size=world_size,
    )
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    comm = PyNcclCommunicator(group=pg, device=device)

    worker_self.model_runner._weight_sync_comm = comm
    worker_self.model_runner._weight_sync_pg = pg
    return True


def _init_ipc_on_vllm_worker(worker_self, handles, specs):
    """Open trainer-side CUDA IPC handles inside the vLLM worker subprocess.

    Called once at init via `collective_rpc`. Caches the resulting aliased
    tensors on the model_runner so per-step `_apply_ipc_on_vllm_worker` can
    just do `vllm_param.copy_(aliased)` without re-opening handles.

    Module-scope to avoid cloudpickle capturing VLLMRolloutWorker (whose `llm`
    holds non-picklable internals).
    """
    from vivace.utils.ipc_sync import open_ipc_handles_to_aliased_tensors
    from vivace.utils.weight_sync import ParamSpec

    # vLLM RPC may downgrade ParamSpec dataclass to dict — coerce back.
    specs = [s if isinstance(s, ParamSpec) else ParamSpec(**s) for s in specs]

    mr = worker_self.model_runner
    mr._ipc_aliased = open_ipc_handles_to_aliased_tensors(handles)
    mr._ipc_specs = specs
    return True


def _apply_ipc_on_vllm_worker(worker_self):
    """Per-step: copy aliased trainer tensors into vLLM's params.

    Trainer must have already filled fused buffers + done cuda.synchronize()
    before invoking this RPC (see Trainer._sync_weights_ipc).
    """
    import torch
    from vivace.utils.ipc_sync import receiver_copy_loop

    mr = worker_self.model_runner
    aliased = getattr(mr, "_ipc_aliased", None)
    specs = getattr(mr, "_ipc_specs", None)
    assert aliased is not None and specs is not None, (
        "init_ipc_sync must be called before update_weights_via_ipc"
    )

    vllm_model = mr.get_model() if hasattr(mr, "get_model") else mr.model   # >=0.28 wraps mr.model
    vllm_named = dict(vllm_model.named_parameters())
    receiver_copy_loop(aliased, vllm_named, specs)
    # Same-device memcpy may launch async; ensure all copies committed before
    # the trainer refills the merged/fused buffers on the next sync.
    torch.cuda.synchronize()
    return True


def _receive_nccl_on_vllm_worker(worker_self, specs):
    """Run the per-step NCCL receive loop inside the vLLM worker subprocess.

    Uses the comm stashed by `_init_nccl_on_vllm_worker`. Must run concurrently
    with the trainer's `sender_broadcast_loop` (they rendezvous per broadcast).
    """
    import torch
    from vivace.utils.weight_sync import receiver_broadcast_loop, BufferPool, ParamSpec

    mr = worker_self.model_runner
    comm = mr._weight_sync_comm
    assert comm is not None, "init_weight_sync must be called before update_weights"

    # vLLM RPC may downgrade ParamSpec dataclass to dict — coerce back.
    specs = [s if isinstance(s, ParamSpec) else ParamSpec(**s) for s in specs]

    # vLLM >= 0.28 wraps `mr.model` in CUDA-graph / ubatch wrappers; get_model() returns the bare module.
    vllm_model = mr.get_model() if hasattr(mr, "get_model") else mr.model
    vllm_named = dict(vllm_model.named_parameters())

    if not hasattr(mr, "_weight_sync_buffers"):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        mr._weight_sync_buffers = BufferPool(device)

    receiver_broadcast_loop(
        vllm_named_params=vllm_named,
        specs=specs,
        comm=comm,
        src_rank=0,
        buffer_pool=mr._weight_sync_buffers,
    )
    return True


class VLLMRolloutWorker:
    """vLLM-backed rollout worker. Owns one `vllm.LLM` instance for its lifetime."""

    def __init__(
        self,
        model_name: str,
        gpu_ids: list[int] | None = None,
        gpu_memory_utilization: float = 0.4,
        dtype: str = "bfloat16",
        enable_lora: bool = False,
        max_lora_rank: int = 64,
        colocated: bool = True,
        enforce_eager: bool = False,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
    ):
        """Build the `vllm.LLM` once. `enforce_eager=True` disables CUDA graphs —
        slower but sometimes needed during dev when graphs and hot weight updates
        conflict. Trainer and rollout must share the same dtype (bf16 default).
        """
        # The EngineCore subprocess inherits CUDA_VISIBLE_DEVICES and reads it as
        # PHYSICAL indices — the parent's mapping doesn't survive the fork: with an
        # outer "4,5,6,7" (torchrun / multiplexed runs) a naive inner "0" is physical
        # GPU 0, not 4. Translate gpu_ids to physical ids; set before LLM(), restore
        # after so the trainer still sees all GPUs.
        import os
        gpu_ids = gpu_ids or [0]
        tp_size = len(gpu_ids)

        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if old_visible:
            outer_list = [x.strip() for x in old_visible.split(",") if x.strip()]   # may be GPU-<uuid> / MIG-<uuid>
            physical_ids = [outer_list[g] for g in gpu_ids]
        else:
            physical_ids = list(gpu_ids)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(p) for p in physical_ids)

        # torchrun's RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT/... would be inherited by
        # EngineCore, which then binds its own TCPStore at MASTER_ADDR:MASTER_PORT —
        # torchrun's rendezvous. Pop while spawning LLM(...), restore after.
        _torchrun_env_keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE",
                              "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK",
                              "TORCHELASTIC_USE_AGENT_STORE",
                              "TORCHELASTIC_RUN_ID", "TORCHELASTIC_MAX_RESTARTS",
                              "ROLE_RANK", "ROLE_WORLD_SIZE", "ROLE_NAME")
        saved_torchrun_env = {k: os.environ.pop(k) for k in _torchrun_env_keys
                              if k in os.environ}

        # Silence per-step INFO chatter from EngineCore (sleep/wake_up/CuMemAllocator).
        # In colocated mode these fire every step and drown out training logs.
        # `setdefault` lets the user override with VLLM_LOGGING_LEVEL=INFO when debugging.
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
        # fastokens: swap the Rust BPE backend under HF fast tokenizers (~4-9x
        # encode at gsm8k length, ~30x at MATH/AIME context). It's a cross-cutting
        # backend override (composes with any tokenizer_mode), so vLLM exposes it
        # as a process-global flag rather than a per-LLM param. Opt out with
        # VLLM_USE_FASTOKENS=0. (vLLM 0.22+ interface; needs the fastokens pkg.)
        os.environ.setdefault("VLLM_USE_FASTOKENS", "1")

        # logprobs_mode="processed_logprobs": log_softmax(logits/T) after temperature
        # + top_p/top_k. vLLM v1's default "raw_logprobs" ignores temperature and
        # would disagree with compute_token_logprobs (logits/T); processed matches
        # the HF recompute within the bf16 floor.
        # max_model_len=None → the model's max_position_embeddings, huge on Qwen3.5 /
        # long-context models and it balloons the KV cache; set prompt + max_new_tokens.
        # enable_sleep_mode routes weight + KV allocations through CuMemAllocator so
        # sleep()/wake_up() can unmap them; without it sleep() walks an empty
        # allocator and frees nothing — vLLM holds gpu_memory_utilization through the
        # whole training phase. Colocated-only: needs the default CUDA allocator
        # (expandable_segments, which disagg sets, breaks it).
        llm_kwargs = dict(
            model=model_name, tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_memory_utilization, dtype=dtype,
            enable_lora=enable_lora, max_lora_rank=max_lora_rank,
            enforce_eager=enforce_eager,
            enable_sleep_mode=colocated,
            logprobs_mode="processed_logprobs",
            disable_log_stats=True,
            worker_extension_cls="vivace.utils.weight_sync.WeightReceiver",
        )
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = max_model_len
        # Qwen3.5 DeltaNet uses Mamba cache blocks (one per concurrent decode seq).
        # vLLM's default max_num_seqs=256 needs 256 blocks, which doesn't fit at
        # gpu_memory_utilization<=0.5. Cap to actual concurrency.
        if max_num_seqs is not None:
            llm_kwargs["max_num_seqs"] = max_num_seqs
        self.llm = LLM(**llm_kwargs)
        # Otherwise a run that is killed leaves vLLM behind, and its memory on the GPU stays taken.
        self.llm.collective_rpc("end_with_the_run")

        if old_visible is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_visible
        else:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        # Restore torchrun env vars in the trainer process
        os.environ.update(saved_torchrun_env)

        self.colocated = colocated
        self.gpu_ids = gpu_ids
        self._asleep = False
        self._lora_counter = 0
        self._current_lora = None
        # Populated by init_weight_sync(). None until then.
        self._weight_sync_group = None
        self._weight_sync_initialized = False

    def init_weight_sync(
        self,
        master_addr: str,
        master_port: int,
        trainer_rank: int = 0,
        worker_rank_offset: int = 1,
        world_size: int = 2,
    ) -> None:
        """Build the trainer↔worker NCCL comm (Pattern A). Run once at startup.

        The trainer side must be calling `StatelessProcessGroup.create` with the
        same host/port concurrently (from another thread) — otherwise the TCP
        rendezvous deadlocks. See `Trainer.__init__` for the threading.

        `worker_rank_offset` = first vLLM worker's rank in the shared world.
        For 1 trainer + TP=1 vLLM: offset=1, world_size=2.
        """
        if self._weight_sync_initialized:
            return
        self.llm.collective_rpc(
            _init_nccl_on_vllm_worker,
            args=(master_addr, master_port, worker_rank_offset, world_size),
        )
        self._weight_sync_initialized = True

    def generate(
        self,
        prompts: list[str] | None = None,
        prompt_token_ids: list[list[int]] | None = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = -1,
        max_tokens: int = 1024,
        n: int = 8,
        logprobs: int | None = None,
        seed: int | None = None,
    ) -> tuple[list, list[list[str]]]:
        """Generate n completions per prompt. Returns (raw_outputs, response_texts).

        Args:
            prompts: text prompts (mutually exclusive with prompt_token_ids)
            prompt_token_ids: pre-tokenized prompts as list[list[int]]
                              (avoids re-tokenization boundary issues)
            temperature, top_p, top_k, max_tokens, n: standard sampling params
            logprobs: if set, return top-k log-probabilities per generated token.
                      Only verify_weights_match uses it; the trainer leaves it None
                      (old_logp is the epoch-1 HF forward, see rollout_phase).
            seed: RNG seed for reproducibility. None = vLLM's default.

        Returns:
            raw_outputs: list of vLLM RequestOutput objects (for extracting
                         prompt_token_ids and completion token_ids)
            response_texts: nested list [B][G] of response strings
        """
        sp = SamplingParams(
            temperature=temperature, top_p=top_p, top_k=top_k,
            max_tokens=max_tokens, n=n, logprobs=logprobs, seed=seed,
        )
        input_arg = prompt_token_ids if prompt_token_ids is not None else prompts
        outputs = self.llm.generate(
            input_arg, sp,
            lora_request=self._current_lora,
            use_tqdm=False,
        )
        texts = [[o.text for o in req.outputs] for req in outputs]
        return outputs, texts

    def connect_trainer(self, buffers: dict[str, torch.Tensor]) -> None:
        """Once: vLLM's process opens the trainer's buffers.

        The trainer must keep them for the whole run.
        """
        self.llm.collective_rpc("open_trainer_buffers", args=(handles(buffers),))

    def load_trainer_weights(self) -> None:
        """After the buffers are filled: vLLM copies them into its parameters.

        It must be awake: asleep there is no memory behind its weights.
        """
        self.llm.collective_rpc("load_trainer_buffers")
        # vLLM finds cached keys and values by the token ids alone. What it has cached now belongs
        # to the old weights.
        if not self.llm.reset_prefix_cache():
            raise RuntimeError("vLLM did not clear its prefix cache: requests are still running")

    def update_weights(self, specs) -> None:
        """Per-step trainer→worker NCCL weight sync. Blocks until receive completes.

        Dispatches to `_receive_nccl_on_vllm_worker` in the vLLM subprocess,
        which runs `receiver_broadcast_loop` against the comm stashed by
        `init_weight_sync`. Must be called concurrently with the trainer's
        `sender_broadcast_loop` (see `Trainer._sync_weights_nccl`).
        """
        self.llm.collective_rpc(_receive_nccl_on_vllm_worker, args=(specs,))
        # Cached KV blocks are hashed by tokens and LoRA id, never by weights: every
        # block computed before this sync belongs to the previous policy. Drops the
        # hash table only; the pool memory is reused.
        self.llm.reset_prefix_cache()

    def init_ipc_sync(self, handles, specs) -> None:
        """One-shot: open trainer's CUDA IPC handles in the vLLM worker subprocess.

        Persistent: handles are kept on the model_runner and re-used by every
        `update_weights_via_ipc` call. Trainer must keep the underlying storages
        alive (merged and fused buffers are preallocated once by the trainer).
        """
        self.llm.collective_rpc(_init_ipc_on_vllm_worker, args=(handles, specs))

    def update_weights_via_ipc(self) -> None:
        """Per-step: copy aliased trainer tensors into vLLM's params (same-GPU).

        Trainer must have filled the merged + fused buffers and done
        `torch.cuda.synchronize()` before this call so that the bytes vLLM reads
        are this step's policy.
        """
        self.llm.collective_rpc(_apply_ipc_on_vllm_worker)
        # sleep() already clears the prefix cache in colocated mode; this keeps the
        # invariant if a run ever keeps the engine awake between phases.
        self.llm.reset_prefix_cache()

    def update_lora(self, adapter_path: str) -> None:
        """Register a new LoRA adapter for subsequent `generate` calls.

        vLLM caches adapters by `lora_int_id`; we increment on every call so
        a freshly-saved adapter on disk actually gets re-loaded instead of
        serving the cached previous version.
        """
        self._lora_counter += 1
        self._current_lora = LoRARequest(
            lora_name=f"adapter-{self._lora_counter}",
            lora_int_id=self._lora_counter,
            lora_path=adapter_path,
        )

    def sleep(self) -> None:
        """Release vLLM's GPU memory between rollouts (colocated mode).

        Level-1 sleep: weights offload to CPU, KV cache is discarded. The
        CuMemAllocator keeps virtual addresses stable, so CUDA graphs and the
        vLLM param tensors IPC/NCCL sync copies into survive the cycle.
        Idempotent — repeated calls are no-ops.
        """
        if self._asleep:
            return
        self.llm.sleep(level=1)
        self._asleep = True
        torch.cuda.empty_cache()

    def wake_up(self) -> None:
        """Remap vLLM's memory and restore weights. Inverse of sleep().

        Weight sync must run AFTER wake_up: a sync into a sleeping engine
        writes to unmapped pages and crashes the worker (CUDA illegal
        memory access). Idempotent — repeated calls are no-ops.
        """
        if not self._asleep:
            return
        self.llm.wake_up()
        self._asleep = False
