"""The settings of a run: the types of their values, the command line, and what is refused."""
import os
import subprocess
import sys
import textwrap

import pytest

from vivace.config import FIELD_TYPES, load_config
from vivace.scripts.train import FLAGS, parse_args, set_environment

COLO = "vivace/configs/gsm8k/dapo_0.5b_colo.yaml"
DISAGG = "vivace/configs/gsm8k/dapo_2x4090.yaml"


def _cfg(*overrides):
    return load_config(COLO, overrides)


@pytest.fixture
def write_recipe(tmp_path):
    def write(text, name="mine.yaml"):
        (tmp_path / name).write_text(textwrap.dedent(text))
        return str(tmp_path / name)

    return write


def test_set_keeps_strings_for_str_fields_and_wraps_scalars_for_list_fields():
    c = _cfg("wandb_group=off", "wandb_run_name=2026-09-01", "eval_envs=math500",
             "lora_target_modules=q_proj", "rl.lr=8.0e-5", "seed=7")
    assert c.wandb_group == "off" and c.wandb_run_name == "2026-09-01"   # yaml 1.1 would give False / date
    assert c.eval_envs == ["math500"] and c.lora_target_modules == ("q_proj",)  # not char-split
    assert c.rl.lr == 8e-5 and c.seed == 7


@pytest.mark.parametrize("change", [
    "use_lora=flase",
    "compile_model='false'",
    "rl.adaptive_sampling=1",
    "eval_max_new_tokens=[null, 1024]",
    "trainer_gpus=[a]",
    "eval_envs=[gsm8k, off]",
    "eval_env_kwargs=[5]",
])
def test_a_switch_and_every_entry_of_a_list_have_their_type(change):
    """Every text counts as true. So `use_lora: flase` trained with LoRA, and nothing said so."""
    name = change.split("=")[0]
    with pytest.raises(ValueError, match=f"setting '{name}' expects"):
        _cfg(change)


@pytest.mark.parametrize("line", [
    "wandb_group: [a, b]",
    "model_name: {name: mine}",
    "env_name: {gsm8k: 1}",
    "env_name: [gsm8k, on]",
    "env_kwargs: easy",
    "profiling: [5, 8]",
])
def test_a_text_is_no_list_and_a_block_is_no_text(write_recipe, line):
    """Only env_name and env_kwargs can also be lists."""
    with pytest.raises(ValueError, match=f"setting '{line.split(':')[0]}' expects"):
        load_config(write_recipe(line))


@pytest.mark.parametrize("name", ["[best] run", "#5", "a: b: c", "- x", "@home", "007"])
def test_a_name_from_the_command_line_is_taken_as_it_stands(name):
    """YAML reads the second one as a comment, so that run would have no name, without a word."""
    path, changes = parse_args(["--config", COLO, "--wandb-run-name", name])
    assert load_config(path, changes).wandb_run_name == name


def test_set_list_literals_and_null_still_parse():
    c = _cfg("eval_envs=[gsm8k,math500]", "wandb_group=null", "wandb_run_name=~")
    assert c.eval_envs == ["gsm8k", "math500"] and c.wandb_group is c.wandb_run_name is None
    assert _cfg("env_name=[gsm8k, math]", "eval_envs=[gsm8k]").env_name == ["gsm8k", "math"]


def test_flags_are_set_with_another_name_and_set_wins():
    argv = ["--config", COLO, "--lr", "3e-5", "--mode", "colocated", "--set", "rl.lr=1e-4"]
    path, changes = parse_args(argv)
    assert (path, changes) == (COLO, ["rl.lr=3e-5", "mode=colocated", "rl.lr=1e-4"])
    assert _cfg(*changes).rl.lr == 1e-4                                   # the later change counts
    assert set(FLAGS.values()) <= set(FIELD_TYPES), "a flag without a setting"


@pytest.mark.parametrize("path, changes, expected", [
    (COLO, [], {"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}),
    (COLO, ["weight_sync_method=disk"], {}),
    (DISAGG, [], {"VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
                  "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
])
def test_the_environment_follows_the_mode_and_the_weight_copy(monkeypatch, path, changes, expected):
    """Expandable segments help a trainer that is alone on its GPU. A colocated vLLM cannot sleep
    with them. And vLLM has to be told that it may take Python functions: ipc and nccl send some,
    disk does not.
    """
    cfg = load_config(path, changes)
    monkeypatch.setattr(os, "environ", {})
    set_environment(cfg)
    assert os.environ == expected


def test_reading_settings_does_not_import_torch():
    # The allocator setting must come before torch. And a mistake in a recipe shows at once.
    code = "import sys, vivace.scripts.train; print(sorted({'torch', 'vllm'} & set(sys.modules)))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


@pytest.mark.parametrize("change, named", [
    ("rl.lr=null", "rl.lr"),
    ("rl.batch_size=two", "rl.batch_size"),
    ("num_stepz=3", "num_stepz"),
])
def test_impossible_settings_are_refused_and_named(change, named):
    with pytest.raises(ValueError, match=named):
        _cfg(change)


def test_set_reaches_into_a_block_also_when_the_recipe_does_not_have_it():
    c = _cfg("env_kwargs.reward_overrides.int_bonus=0", "profiling.start_step=2")
    assert c.env_kwargs == {"reward_overrides": {"int_bonus": 0}}
    assert c.profiling == {"start_step": 2}
    with pytest.raises(ValueError, match="'env_name' is not a block"):
        _cfg("env_name.x=1")


def test_load_config_validates_rl_before_any_model_load():
    with pytest.raises(ValueError):
        _cfg("rl.group_size=1")


def test_numeric_fields_get_their_declared_type():
    # PyYAML reads 3e-5 / 1e-15 (no dot) as strings; they used to reach AdamW as str.
    c = _cfg("rl.lr=3e-5", "rl.adam_eps=1e-15", "rl.kl_coef=5e-3", "rl.batch_size=2.0", "num_steps=20")
    assert (c.rl.lr, c.rl.adam_eps, c.rl.kl_coef) == (3e-5, 1e-15, 5e-3)
    assert all(isinstance(v, float) for v in (c.rl.lr, c.rl.adam_eps, c.rl.kl_coef))
    assert c.rl.batch_size == 2 and isinstance(c.rl.batch_size, int) and c.num_steps == 20
    assert _cfg("seed=010").seed == 10, "YAML reads 010 as 8"


def test_numeric_strings_in_yaml_are_coerced_and_optional_ints_stay_none(write_recipe):
    c = load_config(write_recipe("""\
        weight_sync_method: ipc
        vllm_max_model_len: null
        rl:
          lr: 3e-5       # yaml reads this as a string
        """))
    assert c.rl.lr == 3e-5 and isinstance(c.rl.lr, float) and c.vllm_max_model_len is None


def test_on_in_a_recipe_is_not_the_number_1(write_recipe):
    with pytest.raises(ValueError, match="rl.batch_size"):          # yaml reads True
        load_config(write_recipe("weight_sync_method: ipc\nrl: {batch_size: on}\n"))


def test_unparseable_or_fractional_numeric_fields_fail_before_any_model_load():
    with pytest.raises(ValueError, match="rl.lr"):
        _cfg("rl.lr=fast")
    with pytest.raises(ValueError, match="rl.batch_size"):
        _cfg("rl.batch_size=2.5")
