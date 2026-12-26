"""The settings of a run: the types of their values, the command line, and what is refused."""
import os
import re
import subprocess
import sys
import textwrap

import pytest

from vivace.config import FIELD_TYPES, RLConfig, load_config, refuse_used_folder
from vivace.scripts.train import FLAGS, main, parse_args, set_environment

COLO = "experiments/gsm8k_0.5b.yaml"
DISAGG = "experiments/gsm8k_1.5b_disaggregated.yaml"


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
    path, changes, _ = parse_args(["--config", COLO, "--wandb-run-name", name])
    assert load_config(path, changes).wandb_run_name == name


def test_set_list_literals_and_null_still_parse():
    c = _cfg("eval_envs=[gsm8k,math500]", "wandb_group=null", "wandb_run_name=~")
    assert c.eval_envs == ["gsm8k", "math500"] and c.wandb_group is c.wandb_run_name is None
    assert _cfg("env_name=[gsm8k, math]", "eval_envs=[gsm8k]").env_name == ["gsm8k", "math"]


def test_flags_are_set_with_another_name_and_set_wins():
    argv = ["--config", COLO, "--lr", "3e-5", "--mode", "colocated", "--set", "rl.lr=1e-4"]
    path, changes, _ = parse_args(argv)
    assert (path, changes) == (COLO, ["rl.lr=3e-5", "mode=colocated", "rl.lr=1e-4"])
    assert _cfg(*changes).rl.lr == 1e-4                                   # the later change counts
    assert set(FLAGS.values()) - {"algo_name"} <= set(FIELD_TYPES), "a flag without a setting"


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
    ("mode=disagg", "mode"),
    ("weight_sync_method=nccl", "weight_sync_method"),      # needs two GPUs
    ("tensor_parallel_size=2", "tensor_parallel_size"),
    ("rollout_gpus=[1]", "rollout_gpus"),                   # colocated is one GPU
    ("trainer_gpus=[0, 1]", "rollout GPU"),
    ("eval_interval=-1", "eval_interval"),
    ("eval_max_new_tokens=[1, 2, 3]", "eval_max_new_tokens"),
    ("env_name=[gsm8k, math]", "eval_envs"),                # which of them would be scored?
    ("eval_envs=[math500, math500]", "math500"),            # one result would hide the other
    ("env_name=[]", "env_name"),
    ("dtype=fp8", "dtype"),
    ("vllm_max_model_len=256", "vllm_max_model_len"),       # no room for a prompt
    ("rl.lr=null", "rl.lr"),
    ("rl.batch_size=two", "rl.batch_size"),
    ("num_stepz=3", "num_stepz"),
    ("rl={lr: 1.0e-5}", "rl.lr="),                          # it would drop the rest of the block
])
def test_impossible_settings_are_refused_and_named(change, named):
    with pytest.raises(ValueError, match=named):
        _cfg(change)


def test_the_start_command_tells_a_mistake_without_a_traceback(write_recipe):
    with pytest.raises(SystemExit, match="^vivace-train: unknown setting 'num_stepz'$"):
        main(["--config", COLO, "--set", "num_stepz=3"])
    with pytest.raises(SystemExit, match="^vivace-train: .*no_such_file.yaml"):
        main(["--config", "no_such_file.yaml"])
    with pytest.raises(SystemExit, match="(?s)^vivace-train: .*mine.yaml.*line 2"):
        main(["--config", write_recipe("rl: {lr: 1.0e-5\nseed: 7\n")])     # a bracket is missing


def test_vllm_must_have_room_for_the_longest_prompt_and_response():
    """It ends a response at its own limit, and nothing would count the response as cut off."""
    fits = ("vllm_max_model_len=1024", "max_prompt_tokens=512", "eval_max_new_tokens=512")
    assert _cfg(*fits).vllm_max_model_len == 1024
    with pytest.raises(ValueError, match="1024, too small for a prompt of 512 .* of 513 tokens"):
        _cfg(*fits, "eval_max_new_tokens=513")
    with pytest.raises(ValueError, match="1024, too small for a prompt of 512 .* of 600 tokens"):
        _cfg(*fits, "rl.max_new_tokens=600")
    assert not _cfg(*fits, "eval_max_new_tokens=513", "eval_use_vllm=false").eval_use_vllm


def test_a_dtype_can_be_written_short():
    assert _cfg("dtype=bf16").dtype == "bfloat16"


def test_a_run_has_one_process_for_each_trainer_gpu(monkeypatch):
    two = ("trainer_gpus=[0, 1]", "rollout_gpus=[0, 1]")
    with pytest.raises(ValueError, match="nproc_per_node=2"):
        _cfg(*two)
    monkeypatch.setenv("WORLD_SIZE", "2")                   # as torchrun does
    assert _cfg(*two).trainer_gpus == [0, 1]


def test_a_gpu_of_a_disaggregated_run_is_for_the_trainer_or_for_vllm():
    with pytest.raises(ValueError, match="must not overlap"):
        load_config(DISAGG, ["rollout_gpus=[0]"])


def test_disk_copies_the_adapter_so_there_must_be_one():
    full = ("weight_sync_method=disk", "use_lora=false")
    with pytest.raises(ValueError, match="without LoRA"):
        _cfg(*full)
    assert not _cfg(*full, "use_vllm=false").use_lora       # nothing is copied then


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
    for infinity in ("inf", ".inf"):            # --print-config writes the second one
        assert _cfg(f"rl.clip_cispo_high={infinity}").rl.clip_cispo_high == float("inf")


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


# ---------------------------------------------------------- recipes


def test_a_recipe_can_start_from_another_and_hold_one_row_for_each_algorithm(write_recipe):
    """The order is: the base recipe and its row, the recipe and its row, the command line."""
    base = write_recipe("""\
        num_steps: 9
        seed: 3
        algo_name: gspo
        rl: {lr: 1.0e-5, kl_coef: 0.0}
        algos:
          gspo: {loss_type: gspo, lr: 2.0e-5}
          dapo: {loss_type: dapo, clip_high: 0.28}
        """, name="base.yaml")
    mine = write_recipe("""\
        base: base.yaml
        num_steps: 5
        rl:
          kl_coef: 0.1
        """)
    cfg = load_config(mine)
    assert (cfg.num_steps, cfg.rl.kl_coef) == (5, 0.1), "from the recipe"
    assert cfg.seed == 3, "from the base recipe"
    assert (cfg.rl.loss_type, cfg.rl.lr) == ("gspo", 2e-5), "from the row of gspo"
    lower = write_recipe("base: base.yaml\nrl: {lr: 1.0e-6}\n", name="lower.yaml")
    assert load_config(lower).rl.lr == 1e-6, "a recipe also beats the rows of its base"
    empty = write_recipe("base: base.yaml\nrl:\n", name="empty.yaml")
    assert load_config(empty).rl == load_config(base).rl, "an empty block changes nothing"

    cfg = load_config(mine, ["algo_name=dapo", "rl.lr=3e-5"])
    assert (cfg.rl.loss_type, cfg.rl.clip_high) == ("dapo", 0.28), "from the row of dapo"
    assert cfg.rl.lr == 3e-5, "from the command line"
    with pytest.raises(ValueError, match="--algo is one of gspo, dapo, got rloo"):
        load_config(mine, ["algo_name=rloo"])


def test_null_takes_away_a_block_that_a_run_can_do_without(write_recipe):
    """`profiling: null` means no profiler, whatever the base says. It is so with --set as well."""
    write_recipe("""\
        env_kwargs: {drop_binary: true, reward_overrides: {int_bonus: 0}}
        profiling: {enabled: true}
        """, name="base.yaml")
    cfg = load_config(write_recipe("base: base.yaml\nprofiling: null\nenv_kwargs: null"))
    assert (cfg.profiling, cfg.env_kwargs) == (None, None)
    cfg = load_config(write_recipe("base: base.yaml\nenv_kwargs: {reward_overrides: null}"))
    assert cfg.env_kwargs == {"drop_binary": True, "reward_overrides": None}


def test_an_algorithm_that_the_settings_do_not_train_is_refused(write_recipe):
    """Otherwise a run is called CISPO and trains DAPO, and its numbers go into the wrong row."""
    dapo = write_recipe("algo_name: dapo\nrl: {loss_type: dapo}\n")        # no table `algos`
    with pytest.raises(ValueError, match="--algo cispo.*train dapo"):
        load_config(dapo, ["algo_name=cispo"])
    for changes in (["algo_name=cispo", "rl.loss_type=cispo"], ["rl.loss_type=cispo"]):
        assert load_config(dapo, changes).rl.loss_type == "cispo", "the command line decides"
    for name in ("cispo", "cispo_long", "cispo2"):
        row = write_recipe(f"algo_name: {name}\nalgos: {{{name}: {{lr: 1.0e-5}}}}\n", name="r.yaml")
        with pytest.raises(ValueError, match=f"row {name} of `algos` trains grpo. Each row needs"):
            load_config(row)
    free = write_recipe("algo_name: slow\nalgos: {slow: {lr: 1.0e-5}}\n", name="free.yaml")
    assert load_config(free).rl.loss_type == "grpo", "a name that is no algorithm is free"
    wrong = write_recipe("algo_name: cispo\nrl: {loss_type: dapo}\n", name="wrong.yaml")
    with pytest.raises(ValueError, match="algo_name is cispo, but rl.loss_type is dapo"):
        load_config(wrong)


def test_an_empty_recipe_has_the_defaults(write_recipe):
    assert load_config(write_recipe("# nothing differs from the defaults\n")).rl == RLConfig()


def test_gpus_and_weight_copy_follow_the_mode_and_the_processes(write_recipe, monkeypatch):
    recipe = write_recipe("num_steps: 1\n")
    monkeypatch.setenv("WORLD_SIZE", "2")                   # as torchrun --nproc_per_node=2 does

    def chosen(*changes):
        cfg = load_config(recipe, changes)
        return cfg.trainer_gpus, cfg.rollout_gpus, cfg.weight_sync_method

    assert chosen() == ([0, 1], [0, 1], "ipc")
    assert chosen("mode=disaggregated") == ([0, 1], [2, 3], "nccl")
    with pytest.raises(ValueError, match="nproc_per_node=1"):
        load_config(recipe, ["trainer_gpus=[0]", "rollout_gpus=[0]"])


def test_every_run_gets_a_folder_of_its_own(write_recipe):
    """Also two runs of a sweep that start in the same second."""
    recipe = write_recipe("seed: 7\n")
    folders = {load_config(recipe).run_dir for _ in range(2)}
    assert len(folders) == 2
    for folder in folders:
        assert re.fullmatch(r"runs/mine_grpo_seed7_\d{8}_\d{6}_\d{1,6}", folder)


@pytest.mark.parametrize("result", [
    "stats_gspo_rloo.pt",
    "eval_samples_final_gsm8k.json",
    "final_model",
])
def test_a_run_does_not_start_in_the_folder_of_another_run(tmp_path, result):
    (tmp_path / result).write_text("of the other run")
    refused = re.escape(f"vivace-train: {tmp_path} holds the {result} of another run")
    with pytest.raises(SystemExit, match=refused):
        main(["--config", COLO, "--run-dir", str(tmp_path)])
    assert [p.name for p in tmp_path.iterdir()] == [result]


def test_a_start_that_failed_can_be_repeated_in_its_folder(tmp_path):
    (tmp_path / "run_manifest.json").write_text("written before the model loads")
    refuse_used_folder(str(tmp_path))


def test_the_settings_can_be_printed_and_read_back(write_recipe, capsys):
    main(["--config", COLO, "--lr", "3e-5", "--run-dir", "runs/mine", "--print-config"])
    printed = capsys.readouterr().out
    assert load_config(write_recipe(printed)) == _cfg("rl.lr=3e-5", "run_dir=runs/mine")


def test_with_torchrun_one_process_prints_the_settings(monkeypatch, capsys):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    main(["--config", COLO, "--print-config"])
    assert capsys.readouterr().out == ""
