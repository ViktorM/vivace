"""The settings of a run."""

from __future__ import annotations

from dataclasses import dataclass, field

from vivace.algos.types import RLConfig


@dataclass
class TrainerConfig:
    """Trainer orchestration config. RL-math hyperparameters live in the nested
    `rl: RLConfig` (vivace/algos/types.py) so `rl_step` consumes it directly and
    infrastructure (model loading, device placement, logging) stays out of the algorithm.
    """

    # ----- what to train -----
    model_name: str = "Qwen/Qwen2.5-0.5B"
    # Train env(s). Single string (existing configs) or list (mix corpora —
    # train splits concatenated, uniform sampling). All training envs must
    # share format_prompt + reward_fn (true within the math family).
    env_name: str | list[str] = "gsm8k"
    # Constructor kwargs forwarded to the train env(s). Lets yaml specify
    # reward_overrides etc. directly without baking a named preset in code:
    #   env_kwargs: {reward_overrides: {overlong_penalty: 1.0}}
    # When env_name is a list, env_kwargs must be a list[dict] of matching length.
    env_kwargs: dict | list[dict] | None = None
    # Eval env(s). One or many; each runs every eval cycle, logged under
    # `eval/{env_name}/...` in wandb. None → defaults to [env_name] when
    # env_name is a single string (backward-compat); must be set explicitly
    # when env_name is a list.
    eval_envs: list[str] | None = None
    # Per-eval-env constructor kwargs (parallel list to eval_envs); None → vanilla
    # envs. Set only when an eval env needs custom reward params.
    eval_env_kwargs: list[dict] | None = None
    # Per-eval-env generation budget (parallel list to eval_envs); None → rl.max_new_tokens
    # everywhere. For evals needing more than the training budget: train gsm8k at
    # max_new=256, eval AIME at 4096 — its chain-of-thought truncated at 256 reads as 0%.
    eval_max_new_tokens: list[int] | None = None
    algo_name: str = "grpo"

    # ----- execution mode -----
    mode: str = "colocated"          # "colocated" | "disaggregated"
    trainer_gpus: list[int] = field(default_factory=lambda: [0])
    rollout_gpus: list[int] = field(default_factory=lambda: [0])
    # Tensor parallelism within a single inference backend instance (vLLM today,
    # possibly SGLang later). v1 supports only 1.
    tensor_parallel_size: int = 1

    # ----- model dtype + compilation -----
    dtype: str = "bfloat16"          # bfloat16 | float16 | float32
    # HF attention implementation: "flash_attention_2" (default — sm_80+, requires
    # flash-attn package), "sdpa" (torch built-in, falls back to math kernel with
    # 4D masks), or "eager" (slowest, materializes full attention scores tensor).
    # Override via --set attn_implementation=eager for FA2-off ablation runs.
    attn_implementation: str = "flash_attention_2"
    compile_model: bool = False      # torch.compile — can break generate(), off by default
    # Gradient checkpointing: trades ~30% step-time for ~50% peak activation memory.
    # Required for 1.5B + LoRA on a single 4090 with long sequences (math). Calls
    # HF's `gradient_checkpointing_enable(use_reentrant=False)` after PEFT wrap.
    gradient_checkpointing: bool = False

    # ----- LoRA -----
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")

    # ----- training loop orchestration -----
    num_steps: int = 500
    use_vllm: bool = True
    gpu_memory_utilization: float = 0.4  # vLLM's GPU share; shipped: 0.8 disagg, 0.5-0.7 colo (vLLM sleeps during train)
    enforce_eager: bool = False          # disable CUDA graphs in vLLM (safer for weight updates, slower)
    vllm_max_model_len: int | None = None   # cap vLLM's context window. None → use model default (huge for Qwen3.5)
    vllm_max_num_seqs: int | None = None    # cap vLLM's concurrent-decode count. Qwen3.5 needs this to fit Mamba cache.

    # ----- RL hyperparameters (algorithm, optimizer, clipping, generation, adaptive sampling/LR) -----
    # Canonical home; the trainer reads them as cfg.rl.X.
    rl: RLConfig = field(default_factory=RLConfig)

    # ----- SFT warmup (stub) -----
    sft_warmup: bool = False
    sft_warmup_steps: int = 0

    # ----- eval -----
    eval_n: int = 500               # number of eval examples; <=0 = full eval set
    eval_batch_size: int = 32        # batch size for eval generation
    eval_use_vllm: bool = True       # use vLLM for eval when available (much faster)
    eval_gpus: list[int] = field(default_factory=list)  # inert: TODO stub in __init__; eval reuses the rollout worker

    # ----- training-data filter -----
    # Drop training prompts whose tokenized length exceeds this. Bounds the
    # worst-case forward-pass logits allocation under prompt-length variance
    # (e.g. MATH has p99=707 vs p50=60 — one outlier in a microbatch tips the
    # GPU budget). Eval data is never filtered. None = no filter.
    max_prompt_tokens: int | None = None

    # ----- logging -----
    wandb_project: str = "vivace"
    wandb_run_name: str | None = None
    # wandb group = aggregation bucket: set once in the YAML, vary --seed and
    # --run-dir per launch, and the seeds plot grouped in the UI.
    wandb_group: str | None = None
    log_interval: int = 1           # print and log every N steps; 0 = never
    eval_interval: int = 50         # score every N steps; 0 = only before and after training
    checkpoint_interval: int = 100  # inert stub; only final_model is saved
    run_dir: str = "runs/default"

    # ----- profiling -----
    profiling: dict | None = None    # maps to ProfilingConfig; None = disabled

    # ----- weight sync -----
    # "nccl": GPU->GPU broadcast via vLLM collective_rpc (default; disaggregated only).
    #         Full FT and LoRA (merge-broadcast-unmerge).
    # "ipc":  colocated only; vLLM aliases the trainer's buffers via CUDA IPC handles
    #         taken once at init, so each sync is one same-device copy.
    # "disk": LoRA adapter save + vLLM LoRARequest reload (slow debugging fallback).
    weight_sync_method: str = "nccl"
    # Disk-sync adapter location. None → /dev/shm/vivace_sync_<run_basename> (tmpfs,
    # ~10× faster than NVMe for the small adapter files; each step overwrites, so
    # persistence is moot), or run_dir/adapter_sync when /dev/shm isn't a directory.
    # Set a regular path to keep the adapter on disk for inspection.
    weight_sync_disk_path: str | None = None

    # ----- DDP -----
    # True only when some trainable param can skip a forward (LoRA on `embed_tokens`
    # with conditional paths, full-FT with frozen layer ranges). LoRA on attention/MLP
    # projections touches every adapter each forward, so False — and skips the per-step
    # graph traversal True adds. DDP warns at runtime if True finds no unused params.
    find_unused_parameters: bool = False

    # ----- misc -----
    seed: int = 42
