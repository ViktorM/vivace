"""The whole training script on the CPU: its order, the learning rate, what is trained, logged,
scored and saved, and two GPUs.

toy_run.py does the runs and says what it replaces: the model is tiny and random, and a stand-in
takes the place of vllm.LLM. Each scenario takes about 5 s, in a process of its own (two processes
for two GPUs). What one step computes is guarded by test_stored_values.py.
"""

import json
import math
import os
import statistics
import types

import pytest
import torch
import torch.distributed as dist

from tests.cpu_process import run_on_cpu
from vivace.utils.distributed import init_distributed

TOY_RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy_run.py")
STEPS, EPOCHS, PASSES, LR, BUDGET, TEMPERATURE, TOP_P = 4, 2, 2, 3e-3, 16, 0.8, 0.9
EVAL_SETS = {"toy": 16, "toy_short": 10}  # name and token budget
SETTINGS = dict(
    env_name="toy",
    mode="colocated",
    trainer_gpus=[0],
    rollout_gpus=[0],
    weight_sync_method="shared",
    dtype="float32",
    attn_implementation="sdpa",
    use_lora=True,
    lora_rank=4,
    lora_alpha=8,
    max_prompt_tokens=40,
    num_steps=STEPS,
    log_interval=1,
    eval_interval=2,
    eval_n=-1,
    eval_envs=list(EVAL_SETS),
    eval_max_new_tokens=list(EVAL_SETS.values()),
    rl=dict(
        loss_type="gspo",
        adv_type="rloo",
        batch_size=1,
        group_size=4,
        grad_accum_steps=PASSES,
        optim_epochs=EPOCHS,
        lr=LR,
        warmup_steps=1,
        max_new_tokens=BUDGET,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        kl_coef=0.01,
        adaptive_sampling=True,
        oversample_factor=2.0,
        clip_low=0.002,  # so narrow that some ratios are clipped
        clip_high=0.002,
    ),
)
SCENARIOS = {
    "colocated": dict(),
    "disaggregated": dict(mode="disaggregated", rollout_gpus=[1]),
    "disk": dict(weight_sync_method="disk", log_interval=2),
    "all_weights": dict(use_lora=False),
    "two_gpus": dict(trainer_gpus=[0, 1], rollout_gpus=[0, 1]),
    "two_gpus_disk": dict(
        weight_sync_method="disk", mode="disaggregated", trainer_gpus=[3, 2], rollout_gpus=[1, 0]
    ),
    # No evaluation on the way, and a profiling window that the run never reaches.
    # eval_n is the number of test problems. 0 means all of them, like -1.
    "eval_interval_0": dict(
        eval_interval=0, eval_n=0, profiling=dict(enabled=True, start_step=50, end_step=53)
    ),
}


@pytest.fixture(scope="module", params=SCENARIOS)
def run(request, tmp_path_factory):
    """One finished run: settings, folder, what the process of each GPU wrote down, the charts."""
    settings = {**SETTINGS, **SCENARIOS[request.param]}
    out = tmp_path_factory.mktemp(request.param)
    n_gpus = len(settings["trainer_gpus"])
    run_on_cpu([TOY_RUN, json.dumps(settings), str(out)], out, n_processes=n_gpus)
    results = [json.loads((out / f"result{rank}.json").read_text()) for rank in range(n_gpus)]
    ranks = [types.SimpleNamespace(**result) for result in results]
    charted = [row for row in ranks[0].wandb if "loss" in row]
    return types.SimpleNamespace(settings=settings, out=out, ranks=ranks, charted=charted)


def mean(values):
    values = list(values)
    return sum(values) / len(values)


# ---------------------------------------------------------- vLLM and its weights


def test_the_engine_holds_the_trainers_weights_after_every_sync(run):
    for r in run.ranks:
        assert len(r.sync_error) == STEPS + 1  # one before the first step, one after each
        assert max(r.sync_error) < 1e-6
        assert len(set(r.sync_hash)) == STEPS + 1  # and every step has changed them


def test_every_gpu_starts_its_own_engine(run):
    for rank, r in enumerate(run.ranks):
        assert r.engine == dict(
            gpu=str(run.settings["rollout_gpus"][rank]),
            can_sleep=run.settings["mode"] == "colocated",
            enable_lora=run.settings["weight_sync_method"] == "disk",
            dtype=run.settings["dtype"],  # the copied weights must have the trainer's type
        )


@pytest.mark.parametrize("rollout_gpus, processes, refused", [
    ([1], 1, "colocated needs the same trainer_gpus and rollout_gpus"),
    ([0], 2, "process 1, exit code 1:(.|\n)*needs torchrun --nproc_per_node=1, got 2"),
])
def test_settings_that_were_put_together_in_python_are_checked_too(
    rollout_gpus, processes, refused, tmp_path
):
    """They do not pass through load_config, which checks the settings of a recipe.

    The check comes before the trainers wait for each other. Else one stops and the other waits.
    """
    settings = {**SETTINGS, "rollout_gpus": rollout_gpus}
    with pytest.raises(AssertionError, match=refused):
        run_on_cpu([TOY_RUN, json.dumps(settings), str(tmp_path)], tmp_path, processes, seconds=60)


def test_the_saved_adapter_has_a_folder_of_its_own_and_is_deleted_at_the_end(run):
    """It is in memory, in /dev/shm. Runs of the same name, such as seed0, can go on at one time."""
    if run.settings["weight_sync_method"] != "disk":
        pytest.skip("no adapter is saved")
    for r in run.ranks:  # the run_dir of all these runs ends in "run"
        assert r.adapter_folder.startswith("/dev/shm/vivace_sync_run_")
        assert not os.path.exists(r.adapter_folder)


def test_a_lora_target_that_no_layer_has_is_refused(tmp_path):
    """peft says nothing as long as another name is right. That layer would not be trained."""
    settings = {**SETTINGS, "lora_target_modules": ["q_proj", "o_prj"]}
    with pytest.raises(AssertionError, match="lora_target_modules: no layer of .* is called o_prj"):
        run_on_cpu([TOY_RUN, json.dumps(settings), str(tmp_path)], tmp_path)


def test_a_lora_target_can_be_the_full_name_of_one_layer(tmp_path):
    """peft takes both. The layer is trained, and vLLM gets it."""
    full = "model.layers.1.self_attn.q_proj"
    settings = {**SETTINGS, "num_steps": 1, "lora_target_modules": [full, "v_proj"]}
    run_on_cpu([TOY_RUN, json.dumps(settings), str(tmp_path)], tmp_path)
    result = json.loads((tmp_path / "result0.json").read_text())
    assert max(result["sync_error"]) < 1e-6 and len(set(result["sync_hash"])) == 2


def test_vllm_is_asked_for_the_settings_of_the_recipe(run):
    for r in run.ranks:  # 4 problems (2 are kept), 4 responses to each
        assert r.asked == [[4, 4, TEMPERATURE, TOP_P, BUDGET]] * STEPS


# ---------------------------------------------------------- the loop


def test_everything_happens_in_the_right_order(run):
    step = ["generate", "sleep", "train", "wake", "sync"]
    if run.settings["mode"] == "disaggregated":  # vLLM has a GPU of its own and stays awake
        step = ["generate", "train", "sync"]
    score = ["eval"] * len(EVAL_SETS)
    score_after_step_2 = score if run.settings["eval_interval"] else []
    for r in run.ranks:  # always scored before training and at the end, with the newest weights
        assert r.events == score + ["sync"] + step * 3 + score_after_step_2 + step + score


def test_the_learning_rate_of_every_step(run):
    # one step of warm-up, then a cosine from 1 down to 0.2
    by_hand = [LR * share for share in (0.1, 1.0, 0.8, 0.4)]
    assert [step["lr"] for step in run.ranks[0].steps] == pytest.approx(by_hand)
    charted = {row["step"]: row["perf/lr"] for row in run.charted}
    assert charted == pytest.approx({step: by_hand[step] for step in charted})


def test_every_pass_and_every_weight_is_trained(run):
    for r in run.ranks:
        assert [step["passes"] for step in r.steps] == [PASSES] * STEPS
        assert r.optimizer_steps == STEPS * EPOCHS
        assert r.trainable_but_unchanged == []
        assert r.frozen_but_changed == []


def test_the_reference_of_the_kl_term_stays_the_model_the_run_started_from(run):
    for r in run.ranks:
        assert max(r.reference_error) < 1e-5


def test_two_gpus_train_one_model_on_different_problems(run):
    if len(run.ranks) == 1:
        pytest.skip("one GPU")
    first, second = run.ranks
    assert all(a != b for a, b in zip(first.train_prompts, second.train_prompts))
    assert first.sync_hash == second.sync_hash  # the same weights after every step


def test_two_trainers_take_the_gpus_of_the_recipe(run):
    if len(run.ranks) > 1:
        assert [r.gpu for r in run.ranks] == run.settings["trainer_gpus"]


def test_two_trainers_talk_to_each_other_on_these_gpus(monkeypatch):
    """The group is given one GPU, and NCCL refuses a tensor that is on another one."""
    given = []

    def join(backend, device_id):
        given.append(device_id.index)

    monkeypatch.setattr(torch.cuda, "set_device", given.append)
    monkeypatch.setattr(dist, "init_process_group", join)
    for name, value in dict(RANK="3", LOCAL_RANK="1", WORLD_SIZE="4").items():
        monkeypatch.setenv(name, value)
    assert init_distributed([3, 2]) == (3, 1, 4)
    assert given == [2, 2]


# ---------------------------------------------------------- the charts


def charted_steps(run):
    """For every charted step: its charts, and what the training pass of each GPU got and gave."""
    assert [m["step"] for m in run.charted] == list(range(0, STEPS, run.settings["log_interval"]))
    for m in run.charted:
        yield m, [r.steps[m["step"]] for r in run.ranks]


def over_all_gpus(steps, key):
    return [value for step in steps for value in step[key]]


def test_the_ddp_model_is_gone_when_the_process_group_closes(run):
    """Otherwise a process can hang at the end of its run. `Trainer.train` says why."""
    if len(run.ranks) > 1:
        assert [r.ddp_models_at_the_end for r in run.ranks] == [0, 0]


def test_only_one_gpu_writes_charts(run):
    assert run.ranks[0].wandb
    assert not any(r.wandb for r in run.ranks[1:])


def test_charts_of_the_rewards_and_lengths(run):
    """They are over the responses that were trained on."""
    for m, steps in charted_steps(run):
        rewards, lengths = over_all_gpus(steps, "rewards"), over_all_gpus(steps, "lengths")
        assert m["reward"] == pytest.approx(mean(rewards))
        assert m["reward_dist/std"] == pytest.approx(statistics.stdev(rewards), rel=1e-4)
        advantage_std = statistics.stdev(over_all_gpus(steps, "advantages"))
        assert m["reward_dist/advantage_std"] == pytest.approx(advantage_std, rel=1e-4)
        assert m["format_rate"] == pytest.approx(mean(over_all_gpus(steps, "answered")))
        if len(steps) == 1:  # with two GPUs, the parts of the reward are those of GPU 0 only
            parts = m["reward_components/correct"] + m["reward_components/tail"]
            assert parts == pytest.approx(m["reward"])

        assert m["length/mean"] == pytest.approx(mean(lengths))
        assert m["length/std"] == pytest.approx(statistics.stdev(lengths), rel=1e-4)
        assert m["length/min"] == min(lengths)
        assert m["length/cap_rate"] == pytest.approx(mean(n >= BUDGET for n in lengths))


def test_charts_of_the_choice_of_groups(run):
    """They are over all sampled groups of 4 responses, before the choice."""
    for m, steps in charted_steps(run):
        groups = [step["sampled"][k : k + 4] for step in steps for k in range(0, 16, 4)]
        spreads = [max(group) - min(group) for group in groups]
        assert m["sampling/alive_rate"] == pytest.approx(mean(s > 0.5 for s in spreads))
        assert m["sampling/spread_mean"] == pytest.approx(mean(spreads))


def test_charts_of_the_loss(run):
    curves = run.ranks[0].stats  # of the plots that are drawn at the end
    for m, steps in charted_steps(run):
        for key in ("loss", "kl", "clip_frac", "grad_norm"):
            assert m[key] == pytest.approx(mean(step[key] for step in steps)), key
        assert len({m["loss"], m["kl"], m["clip_frac"], m["grad_norm"]}) == 4  # all different
        assert curves["loss"][m["step"]] == pytest.approx(m["loss"])
        assert curves["kl"][m["step"]] == pytest.approx(m["kl"])
        # The charts are about the last epoch. In the first one every ratio is exactly 1.
        assert m["gspo/seq_ratio_p99"] != 1
        assert m["gspo/seq_ratio_p99"] > mean(step["seq_ratio_p50"] for step in steps)
        # The tiny model has learned next to nothing: all tokens are about equally likely.
        assert m["entropy"] == pytest.approx(math.log(run.ranks[0].vocabulary), rel=0.02)


def test_charts_of_the_times(run):
    for m, steps in charted_steps(run):
        assert 0 < m["perf/rollout_time"] < m["perf/step_time"]
        assert 0 < m["perf/train_time"] < m["perf/step_time"]
        # The speed of sampling, all GPUs together. The time may be that of the whole rollout (with
        # several GPUs, of the slowest one) or that of the vLLM call alone, or something between.
        tokens = [sum(step["lengths"]) for step in steps]
        whole_rollout = sum(tokens) / m["perf/rollout_time"]
        calls = [r.vllm_seconds[m["step"]] for r in run.ranks]
        call_alone = sum(n / seconds for n, seconds in zip(tokens, calls))
        assert 0.999 * whole_rollout < m["perf/tokens_per_sec"] < 1.001 * call_alone


# ---------------------------------------------------------- evaluation and saving


def test_every_evaluation_scores_every_test_problem_once(run):
    first = run.ranks[0]
    for i, (name, budget) in enumerate(EVAL_SETS.items()):
        rows = [row for row in first.wandb if f"eval/{name}/accuracy_pct" in row]
        with_middle = [0, 2, STEPS] if run.settings["eval_interval"] else [0, STEPS]
        assert [row["step"] for row in rows] == with_middle
        for k, row in enumerate(rows):
            parts = [r.evals[k * len(EVAL_SETS) + i] for r in run.ranks]  # one for each GPU
            for part in parts:  # temperature 0: always the likeliest token
                assert (part["budget"], part["temperature"]) == (budget, 0)
            asked = over_all_gpus(parts, "prompts")
            assert sorted(asked) == sorted(first.test_prompts[name])
            for chart, what, scale in (
                ("accuracy_pct", "right", 100),
                ("format_rate_pct", "answered", 100),
                ("cap_rate_pct", "capped", 100),
                ("avg_length_tokens", "lengths", 1),
            ):
                by_hand = scale * mean(over_all_gpus(parts, what))
                assert row[f"eval/{name}/{chart}"] == pytest.approx(by_hand), chart
        accuracies = [row[f"eval/{name}/accuracy_pct"] for row in rows]
        assert any(accuracies)  # with nothing but zeros the comparison would say little
        if i == 0:  # the plots at the end show the first set
            assert first.stats["accuracy"] == accuracies
        for when in ("baseline", "final"):  # the graded answers, for reading
            graded = json.loads((run.out / "run" / f"eval_samples_{when}_{name}.json").read_text())
            n_graded = len(graded["correct"]) + len(graded["incorrect"])
            assert n_graded == len(first.test_prompts[name])


def test_the_saved_model_is_the_trained_one(run):
    assert run.ranks[0].saved_error == 0.0
    assert (run.out / "run" / "final_model" / "tokenizer_config.json").is_file()
