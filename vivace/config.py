"""The settings of a run: what they are, and how a recipe becomes settings.

Imports no torch, so a mistake in a recipe shows in a tenth of a second and not after the model and
vLLM have loaded.
"""

from __future__ import annotations

import glob
import os
import secrets
from dataclasses import dataclass, field, fields
from datetime import datetime

import yaml

from vivace.algos.types import LOSS_TYPES, RLConfig, validate_rl_config


@dataclass
class TrainerConfig:
    """Everything around the algorithm: model, data, GPUs, evaluation, logging.

    The algorithm's own settings are in `rl`: RLConfig in vivace/algos/types.py.
    """

    # ----- what to train -----
    model_name: str = "Qwen/Qwen2.5-0.5B"
    # The problems and their reward, a name in vivace/envs. A list mixes several sets. Then the
    # first one writes the prompt of every problem and scores every response.
    env_name: str | list[str] = "gsm8k"
    # Settings of that env, e.g. {reward_overrides: {overlong_penalty: 1.0}}. With several sets a
    # list has one entry for each.
    env_kwargs: dict | list[dict] | None = None
    # Problem sets to score, each charted as eval/<name>/... None: the training env.
    eval_envs: list[str] | None = None
    # These two have one entry for each of the sets to score. A set can need a larger token budget
    # than training: at 256 tokens AIME reads as 0%.
    eval_env_kwargs: list[dict] | None = None
    eval_max_new_tokens: list[int] | None = None    # None: rl.max_new_tokens for every set

    # ----- GPUs -----
    # colocated: trainer and vLLM take turns on one GPU.
    # disaggregated: every trainer has a second GPU for its vLLM.
    mode: str = "colocated"
    # One entry for each process that torchrun starts. When a recipe names none, load_config numbers
    # them from 0: first the trainers, and in mode disaggregated then the GPUs of vLLM.
    trainer_gpus: list[int] = field(default_factory=lambda: [0])
    rollout_gpus: list[int] = field(default_factory=lambda: [0])

    # ----- the model -----
    dtype: str = "bfloat16"                         # bfloat16 | float16 | float32
    # Or sdpa, which needs no extra package, or eager, the slowest.
    attn_implementation: str = "flash_attention_2"
    compile_model: bool = False                     # torch.compile
    # A pass needs a third to half of the memory, for about 30% more time a step.
    gradient_checkpointing: bool = False

    # ----- LoRA -----
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")

    # ----- training -----
    num_steps: int = 500
    seed: int = 42
    # Drop training problems with a longer prompt. One outlier in a pass can decide whether the pass
    # fits in memory. None: keep all. Eval sets are never cut.
    max_prompt_tokens: int | None = None
    # True only if some trained weight can stay unused in a forward pass. LoRA on attention layers
    # always uses all.
    find_unused_parameters: bool = False
    rl: RLConfig = field(default_factory=RLConfig)

    # ----- vLLM -----
    # False: sample with the trainer's own model. That is slow, and for tests.
    use_vllm: bool = True
    # vLLM's share of its GPU: 0.8 when it is alone there. When it takes turns with the trainer, the
    # recipes have 0.65 to 0.7, and 0.42 for the 3B model on 24 GB.
    gpu_memory_utilization: float = 0.4
    enforce_eager: bool = False                     # no CUDA graphs: slower, starts faster
    # The longest prompt + response. None: the model's own limit, which is often too large.
    vllm_max_model_len: int | None = None
    vllm_max_num_seqs: int | None = None            # responses that vLLM writes at the same time
    # How the trained weights get into vLLM. If a recipe does not say it, load_config takes the way
    # that fits the mode. ipc: on one GPU (colocated). nccl: from GPU to GPU (disaggregated).
    # disk: as an adapter in a folder, and vLLM applies it (either mode, LoRA only, slower).
    weight_sync_method: str = "nccl"
    # The folder of `disk`. None: a new one in /dev/shm, which is in memory. The trainer deletes it
    # when it ends.
    weight_sync_disk_path: str | None = None

    # ----- evaluation -----
    eval_n: int = 500                               # problems of each set; 0 or less: all of them
    # Every so many steps. 0 or null: only before and after training. Steps count from 0, so the
    # evaluation "50" comes after 51 steps. The last one has the number num_steps.
    eval_interval: int | None = 50
    eval_batch_size: int = 32                       # only without vLLM
    eval_use_vllm: bool = True

    # ----- what is written -----
    # When a recipe names none, load_config makes up a new one for every run (new_run_dir).
    run_dir: str = "runs/default"
    # Print and chart every so many steps. 0 or null: never.
    log_interval: int | None = 1
    wandb_project: str = "vivace"
    wandb_run_name: str | None = None               # None: the name of run_dir
    # The same for all seeds of a recipe: W&B plots them together.
    wandb_group: str | None = None
    # The settings of ProfilingConfig in vivace/utils/profiling.py. None: off.
    profiling: dict | None = None

    # ----- without effect: places for work that is still to come -----
    checkpoint_interval: int = 100                  # utils/checkpointing.py; now only final_model
    sft_warmup: bool = False                        # algos/sft.py
    sft_warmup_steps: int = 0
    eval_gpus: list[int] = field(default_factory=list)      # a vLLM of its own for the evaluation
    tensor_parallel_size: int = 1                   # several GPUs for one vLLM; only 1 works

    @property
    def train_sets(self) -> list[str]:
        """`env_name` as a list, also when it is one name."""
        return [self.env_name] if isinstance(self.env_name, str) else self.env_name


# The declared types as text: "float", "list[str] | None".
FIELD_TYPES = {f.name: f.type for f in fields(TrainerConfig)}
FIELD_TYPES |= {f"rl.{f.name}": f.type for f in fields(RLConfig)}
DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def merge(old: dict, new: dict) -> dict:
    """`new` wins. A block that is in both (`rl`) is merged key by key.

    A block with nothing behind it changes nothing. YAML reads it as None. Three blocks differ,
    because a run can do without them: `profiling:` takes the profiler of the base away, and
    `env_kwargs:` and `reward_overrides:` do the same.
    """
    merged = {**old, **new}
    for key, value in new.items():
        if value is None and key in ("env_kwargs", "reward_overrides", "profiling"):
            continue
        if isinstance(old.get(key), dict) and isinstance(value, (dict, type(None))):
            merged[key] = merge(old[key], value or {})
    return merged


def read_recipe(path: str) -> dict:
    """A YAML file. An empty one has all the defaults.

    `base: other.yaml` starts from that file in the same folder: a recipe can say only what differs.
    Its block `rl` also beats the rows in the table `algos` of the base.
    """
    with open(path) as f:
        recipe = yaml.safe_load(f) or {}
    base = recipe.pop("base", None)
    if base is None:
        return recipe
    base = read_recipe(os.path.join(os.path.dirname(path), base))
    for row in (base.get("algos") or {}).values():
        for name in recipe.get("rl") or {}:
            (row or {}).pop(name, None)
    return merge(base, recipe)


def choose_algorithm(path: str, recipe: dict, asked: str | None) -> dict:
    """The recipe with the settings of one algorithm in its block `rl`.

    A recipe can hold several: `algos: {dapo: {...}, gspo_long: {...}}` gives each row its own `rl`
    settings. --algo asks for a row, and `algo_name` in the recipe is the row without --algo.

    A recipe without this table has one algorithm, and `algo_name` may only repeat its loss.
    Otherwise a run is called CISPO and trains DAPO, and its numbers go into the wrong row.
    """
    rl, default = recipe.get("rl") or {}, recipe.pop("algo_name", None)
    # str, because YAML reads the name 7 as a number.
    rows = {str(name): row for name, row in (recipe.pop("algos", None) or {}).items()}
    if rows:
        algo = str(default if asked is None else asked)
        if algo not in rows:
            raise ValueError(f"{path}: --algo is one of {', '.join(rows)}, got {algo}")
        rl = merge(rl, rows[algo] or {})
        trained = rl.get("loss_type", RLConfig.loss_type)
        if algo.startswith(LOSS_TYPES) and not algo.startswith(str(trained)):       # also gspo_long
            raise ValueError(f"{path}: the row {algo} of `algos` trains {trained}. "
                             "Each row needs its loss_type, and --algo picks the row")
    else:
        trained = rl.get("loss_type", RLConfig.loss_type)
        if default not in (None, trained):
            raise ValueError(f"{path}: algo_name is {default}, but rl.loss_type is {trained}")
    return {**recipe, "rl": rl}


def typed(name: str, value):
    """`value` in the declared type of field `name`.

    YAML reads 3e-5 as text and 2026-09-01 as a date. It reads `on` and `off` as True and False, so
    a name like that needs quotes in a recipe.
    """
    declared = FIELD_TYPES.get(name)
    if declared is None:
        raise ValueError(f"unknown setting {name!r}")
    kind, *others = declared.split(" | ")
    if value is None and "None" in others:
        return None
    if isinstance(value, list) and others and others[0].startswith("list"):
        kind = others[0]                        # env_name and env_kwargs: one entry for each set

    wanted = "true or false" if kind == "bool" else kind
    got = "no value" if value is None else repr(value)
    wrong = ValueError(f"setting {name!r} expects {wanted}, got {got}")
    # For a switch every text would count as true, also "false".
    if value is None or isinstance(value, bool) != (kind == "bool"):
        raise wrong
    if kind in ("int", "float"):
        try:
            number = float("inf" if value == ".inf" else value)         # YAML writes it with a dot
        except (TypeError, ValueError):
            raise wrong from None
        if kind == "int" and not number.is_integer():
            raise wrong
        return int(number) if kind == "int" else number
    if kind.startswith(("list", "tuple")):
        entries = value if isinstance(value, (list, tuple)) else [value]
        entry_type = {"list[int]": int, "list[dict]": dict}.get(kind, str)
        if any(type(entry) is not entry_type for entry in entries):
            raise wrong
        return tuple(entries) if kind == "tuple" else entries
    if isinstance(value, list) or isinstance(value, dict) != (kind == "dict"):
        raise wrong
    return str(value) if kind == "str" else value


def apply_change(recipe: dict, change: str) -> None:
    """Write one `field=value` into the recipe.

    A dot reaches into a block: `rl.lr=3e-5`, `env_kwargs.min_difficulty=3`. Text and numbers are
    taken as they stand, so a run can be called `[best] run` or `#5`. The rest is YAML: `null`,
    `true`, `[gsm8k, math500]`, `{corpus: deepmath}`.
    """
    name, eq, raw = change.partition("=")
    if not eq:
        raise ValueError(f"--set expects FIELD=VALUE, got: {change!r}")
    if name == "rl":
        raise ValueError("--set rl=... would drop the other settings of the block: write rl.lr=...")
    declared, value = FIELD_TYPES.get(name, ""), raw.strip()
    as_it_stands = declared.startswith(("str", "int", "float")) and value not in ("", "~", "null")
    if not as_it_stands or ("list" in declared and value.startswith("[")):
        value = yaml.safe_load(value)
    *path, key = name.split(".")
    block = recipe
    for part in path:
        if block.get(part) is None:
            block[part] = {}
        block = block[part]
        if not isinstance(block, dict):
            raise ValueError(f"--set {name}: {part!r} is not a block of the recipe")
    block[key] = value


def load_config(path: str, changes: list[str] | tuple = ()) -> TrainerConfig:
    """The settings of a run.

    They come from the recipe, then from a row of its table `algos`, then from the command line.
    """
    recipe = read_recipe(path)
    has_rows = bool(recipe.get("algos"))
    asked = None                                    # by --algo
    settings = []                                   # the other changes
    for change in changes:
        if change.startswith("algo_name="):
            asked = change.removeprefix("algo_name=")
        else:
            settings.append(change)
    recipe = choose_algorithm(path, recipe, asked)
    for change in settings:
        apply_change(recipe, change)

    processes = int(os.environ.get("WORLD_SIZE", "1"))
    colocated = recipe.get("mode", "colocated") == "colocated"
    first = 0 if colocated else processes
    recipe.setdefault("trainer_gpus", list(range(processes)))
    recipe.setdefault("rollout_gpus", list(range(first, first + processes)))
    recipe.setdefault("weight_sync_method", "ipc" if colocated else "nccl")

    rl = RLConfig(**{k: typed(f"rl.{k}", v) for k, v in recipe.pop("rl").items()})
    cfg = TrainerConfig(rl=rl, **{k: typed(k, v) for k, v in recipe.items()})
    if not has_rows and asked not in (None, rl.loss_type):
        raise ValueError(
            f"--algo {asked}: {path} has no table `algos`, and these settings train {rl.loss_type}."
            " Choose the algorithm with --loss and --adv"
        )
    cfg.dtype = DTYPES.get(cfg.dtype, cfg.dtype)
    if "run_dir" not in recipe:
        cfg.run_dir = new_run_dir(path, cfg)
    validate(cfg, processes)
    return cfg


def new_run_dir(path: str, cfg: TrainerConfig) -> str:
    """runs/<recipe>_<loss>_seed<seed>_<date>_<time>_<random number>"""
    recipe = os.path.splitext(os.path.basename(path))[0]
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    # A random number, because a sweep can start two runs in the same second. In two containers even
    # their process numbers can be the same.
    number = secrets.randbelow(10**6)
    return f"runs/{recipe}_{cfg.rl.loss_type}_seed{cfg.seed}_{now}_{number}"


def refuse_used_folder(run_dir: str) -> None:
    """Stop before a run writes over the results of another run."""
    results = ("stats_*.pt", "eval_samples_*.json", "final_model")
    found = [path for name in results for path in glob.glob(name, root_dir=run_dir)]
    if found:
        raise FileExistsError(
            f"{run_dir} holds the {found[0]} of another run, and this run would write over its "
            "results. Give this run a new folder (--run-dir) or move the old folder away."
        )


def validate(cfg: TrainerConfig, processes: int) -> None:
    """Refuse settings that cannot work.

    Everything here can be known before the model and vLLM load.
    """
    def need(ok: bool, message: str) -> None:
        if not ok:
            raise ValueError(message)

    validate_rl_config(cfg.rl)
    dtypes = sorted(DTYPES.values())
    need(cfg.dtype in dtypes, f"dtype must be one of {dtypes}, got {cfg.dtype!r}")
    for name in ("log_interval", "eval_interval"):
        every = getattr(cfg, name)
        need((every or 0) >= 0, f"{name} must be 0 (never) or more, got {every}")

    need(cfg.tensor_parallel_size == 1, "tensor_parallel_size above 1 is not built yet")
    need(cfg.mode in ("colocated", "disaggregated"),
         f"mode must be colocated or disaggregated, got {cfg.mode!r}")
    if cfg.use_vllm:                                # else there is nothing to copy the weights to
        ways = {"colocated": ("ipc", "disk"), "disaggregated": ("nccl", "disk")}[cfg.mode]
        got = f"got {cfg.weight_sync_method!r}"
        need(cfg.weight_sync_method in ways,
             f"weight_sync_method is one of {ways} in mode {cfg.mode}, {got}")
        need(cfg.weight_sync_method != "disk" or cfg.use_lora,
             "weight_sync_method: disk saves the adapter, and without LoRA there is none")
    if cfg.use_vllm and cfg.vllm_max_model_len:
        # vLLM ends a response at this limit, and nothing would count it as cut off.
        budgets = [cfg.rl.max_new_tokens]
        if cfg.eval_use_vllm:
            budgets += cfg.eval_max_new_tokens or []
        prompt, response = cfg.max_prompt_tokens or 1, max(budgets)
        need(prompt + response <= cfg.vllm_max_model_len,
             f"vllm_max_model_len is {cfg.vllm_max_model_len}, too small for a prompt of {prompt} "
             f"and a response of {response} tokens")
    trainers, rollouts = cfg.trainer_gpus, cfg.rollout_gpus
    both = f"got {trainers} and {rollouts}"
    need(len(trainers) == len(rollouts), f"each trainer GPU has its own rollout GPU: {both}")
    need(processes == len(trainers),
         f"trainer_gpus {trainers} needs torchrun --nproc_per_node={len(trainers)}, "
         f"got {processes} process{'es' if processes > 1 else ''}")
    if cfg.mode == "colocated":
        need(trainers == rollouts,
             f"colocated needs the same trainer_gpus and rollout_gpus, {both}")
    else:
        need(not set(trainers) & set(rollouts),
             f"disaggregated: trainer_gpus and rollout_gpus must not overlap, {both}")

    need(len(cfg.train_sets) > 0, "env_name is empty: name the training set")
    need(len(cfg.train_sets) == 1 or cfg.eval_envs, "several training sets: name the eval_envs")
    scored = cfg.eval_envs or cfg.train_sets
    need(len(set(scored)) == len(scored), f"eval_envs names a set twice: {scored}")
    sets = {"env_kwargs": cfg.train_sets, "eval_env_kwargs": scored, "eval_max_new_tokens": scored}
    for key, names in sets.items():
        value = getattr(cfg, key)
        need(not isinstance(value, list) or len(value) == len(names),
             f"{key} needs one entry for each of the sets {names}")
