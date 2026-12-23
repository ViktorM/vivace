"""vLLM rollout worker: fast generation + weight sync.

Two modes:
  - DISAGGREGATED: worker runs on dedicated GPUs, always awake.
  - COLOCATED: share GPUs; level-1 sleep (weights→CPU, KV dropped) between phases.
Both get new weights in the same way: see vivace/utils/weight_sync.py.
"""

from __future__ import annotations

import torch
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from vivace.utils.weight_sync import handles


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
                      The trainer leaves it None (old_logp is the epoch-1 HF forward,
                      see rollout_phase).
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
        vLLM param tensors that a weight copy writes into survive the cycle.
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
