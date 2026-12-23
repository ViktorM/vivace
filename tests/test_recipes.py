"""The recipes in experiments/, and the older ones that are still in vivace/configs/."""

import glob
import math
import os
import re

import pytest
import yaml

from vivace.config import RLConfig, TrainerConfig, load_config
from vivace.envs import make_env


def rows(path):
    """The rows of the recipe's table `algos`, also of a table that it takes from its `base`."""
    with open(path) as f:
        recipe = yaml.safe_load(f)
    if "base" in recipe and "algos" not in recipe:
        return rows(os.path.join(os.path.dirname(path), recipe["base"]))
    return list(recipe.get("algos", [None]))


FILES = sorted(glob.glob("experiments/*.yaml"))
RECIPES = [(path, algo) for path in FILES for algo in rows(path)]


@pytest.mark.parametrize("path, algo", RECIPES)
def test_every_recipe_trains_the_algorithm_that_was_asked_for(path, algo):
    cfg = load_config(path, [f"algo_name={algo}"] if algo else [])
    assert algo is None or algo.startswith(cfg.rl.loss_type)    # also a row like gspo_long


@pytest.mark.parametrize("path", sorted(glob.glob("vivace/configs/**/*.yaml", recursive=True)))
def test_the_older_recipes_load(path, monkeypatch):
    with open(path) as f:
        monkeypatch.setenv("WORLD_SIZE", str(len(yaml.safe_load(f)["trainer_gpus"])))
    load_config(path)


def test_the_defaults_that_the_recipes_rely_on():
    """A recipe names only what differs from these, so a new default would change every recipe."""
    run = dict(
        dtype="bfloat16", attn_implementation="flash_attention_2", gradient_checkpointing=False,
        lora_rank=16, lora_alpha=32, lora_dropout=0.0,
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        mode="colocated", seed=42, use_vllm=True, eval_use_vllm=True,
    )
    algorithm = dict(
        adaptive_sampling=True, oversample_factor=2.0, min_reward_spread=0.5, top_p=0.95, top_k=-1,
        warmup_steps=10, eta_min_ratio=0.2, lr_restart=False, grad_clip=1.0,
        adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8,
        clip_low=0.2, clip_high=0.2, clip_cispo_low=0.0, clip_cispo_high=5.0,
        cispo_normalization="hybrid", cispo_use_token_mask=False, adv_eps=1e-4,
    )
    for settings, expected in ((TrainerConfig(), run), (RLConfig(), algorithm)):
        assert {name: getattr(settings, name) for name in expected} == expected


def said_at_the_top(path):
    """What the comments of a recipe say about a step and the run: {"samples": "8 problems ..."}."""
    with open(path) as f:
        return dict(re.findall(r"^#   (samples|trains on|reward|trained|lr) +(.*)", f.read(), re.M))


@pytest.mark.parametrize("path", [path for path in FILES if said_at_the_top(path)])
def test_the_comments_at_the_top_of_a_recipe_are_true(path):
    """They hold products of several settings, and defaults that stand nowhere else in the file."""
    cfg = load_config(path)
    rl, pays = cfg.rl, make_env(cfg.env_name)._reward_cfg
    passes, kept = rl.grad_accum_steps, rl.batch_size
    sampled = math.ceil(kept * rl.oversample_factor) if rl.adaptive_sampling else kept
    for_format = pays.strict_format_bonus + pays.soft_format_bonus + pays.xmlcount_max
    true = {
        "samples": f"{passes * sampled} problems with {rl.group_size} responses each",
        "trains on": f"the {passes * kept} with the largest reward differences: "
                     f"{kept} of {sampled} in each of {passes} passes"
                     if rl.adaptive_sampling else f"all of them, in {passes} passes",
        "reward": f"{pays.correct_bonus:g} for the right answer, "
                  f"up to {for_format:g} for the format"
                  + (f", {pays.int_bonus:g} for a whole number" if cfg.env_name == "gsm8k" else ""),
        "trained": f"a LoRA adapter of rank {cfg.lora_rank} on the q, k, v and o matrices "
                   "of every attention layer" if cfg.use_lora else "every weight of the model",
        "lr": f"up to its value in {rl.warmup_steps} steps, "
              f"then a cosine down to {100 * rl.eta_min_ratio:g} % of it",
    }
    assert said_at_the_top(path) == true


def test_the_scaling_recipe_gives_every_gpu_the_same_work(monkeypatch):
    """Runs with 1, 2, 4 and 8 GPUs can be compared only if nothing but their number differs."""
    seen = []
    for gpus in (1, 2, 4, 8):
        monkeypatch.setenv("WORLD_SIZE", str(gpus))
        cfg = load_config("experiments/math_1.5b_80gb.yaml", ["run_dir=runs/x"])
        assert cfg.trainer_gpus == cfg.rollout_gpus == list(range(gpus))
        cfg.trainer_gpus = cfg.rollout_gpus = []
        seen.append(cfg)
    assert all(cfg == seen[0] for cfg in seen)
