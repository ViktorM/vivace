"""vivace-eval and the rescoring tool, without a GPU and without a download."""

import json
import os
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest

from vivace.envs import make_env
from vivace.envs.base import Example
from vivace.scripts import eval as vivace_eval


def response(answer: str) -> str:
    return f"<think>\nx\n</think>\n<answer>\n{answer}\n</answer>"


# ---------------------------------------------------------- vivace-eval


def test_context_holds_the_longest_prompt_and_the_whole_budget():
    """vLLM ends a response at its context limit. With too small a limit a long answer is cut."""

    def tokenizer(texts):
        return {"input_ids": [list(text) for text in texts]}        # one token for a character

    prompts = ["a" * 900, "b" * 10]
    needed = vivace_eval.context_needed(tokenizer, prompts, max_new_tokens=1024)
    assert needed >= 900 + 1024


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    """adapter(name, rank) makes the folder of an adapter."""
    monkeypatch.chdir(tmp_path)

    def make(name, rank=16, trained_on="m"):
        os.makedirs(name)
        settings = {"r": rank, "base_model_name_or_path": trained_on}
        (tmp_path / name / "adapter_config.json").write_text(json.dumps(settings))
        return name

    return make


@pytest.fixture
def engine_calls(monkeypatch, adapter):
    """vllm.LLM as a stand-in. Every prompt gets the answers 1, 1, 2, with an adapter 3, 1, 1.

    Every set has two problems, with the answers 1 and 2. The adapter `broken` stops the engine.
    The value of the fixture is a list: its start, then its calls as (prompts, budgets, adapter).
    """
    adapter("folder")
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    checkers = []
    monkeypatch.setattr(vivace_eval, "warm_verify_pool", lambda: checkers.append("started"))

    def tokenizer(texts):
        return {"input_ids": [[0]] * len(texts)}

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda name: tokenizer)
    problems = [Example("p", "1"), Example("q", "2")]
    for name in ("math500", "aime24"):
        monkeypatch.setattr(type(make_env(name)), "load_split", lambda self, split: problems)
    calls = []

    class LLM:
        def __init__(self, **settings):
            assert checkers, "vLLM starts threads. After that no process can be forked safely"
            method = os.environ["VLLM_WORKER_MULTIPROC_METHOD"]
            assert method == "spawn", "a forked engine keeps the pipes of the checkers open"
            calls.append("starts in " + settings["dtype"])
            assert settings["seed"] == 0, "the default of --seed"
            self.waits = False

        def collective_rpc(self, method):
            assert method == "end_with_the_run"

        def sleep(self, level):
            assert level == 0, "vLLM only waits: its weights and its cache stay on the GPU"
            self.waits = True

        def wake_up(self, tags):
            assert tags == ["scheduling"], "the call that belongs to sleep(level=0)"
            self.waits = False

        def enqueue(self, prompts, settings, lora_request):
            assert self.waits, (
                "vLLM starts with the first prompts that arrive. How many these are changes from "
                "run to run, and with it the rounding: the same command gives other responses")
            assert not any(hasattr(s, "seed") for s in settings), (
                "sample i of --seed s gets the seed s + i. So --seed 1 would repeat --seed 0")
            if lora_request == ("broken", "folder"):
                raise RuntimeError("this adapter cannot be loaded")
            calls.append((len(prompts), [s.max_tokens for s in settings], lora_request))
            answers = ["3", "1", "1"] if lora_request else ["1", "1", "2"]
            outputs = [SimpleNamespace(text=response(a), token_ids=[0] * 7) for a in answers]
            outputs = outputs[:settings[0].n]
            self.queue = [SimpleNamespace(outputs=outputs) for _ in prompts]

        def wait_for_completion(self):
            assert not self.waits, "vLLM would wait for ever"
            return self.queue

    def lora_request(name, number, path):
        return name, path

    vllm = ModuleType("vllm")
    vllm_lora = ModuleType("vllm.lora.request")
    vllm.LLM = LLM
    vllm.SamplingParams = SimpleNamespace
    vllm_lora.LoRARequest = lora_request
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", vllm_lora)
    return calls


def test_vivace_eval_scores_base_and_adapter_on_all_sets_in_one_call_each(tmp_path, engine_calls):
    """Two sets, and three samples for each problem. Each has 7 tokens, all that math500 allows."""
    out = tmp_path / "scores.json"
    vivace_eval.main([
        "--model", "m",
        "--adapter", "mine=folder",
        "--dtype", "float32",
        "--sets", "math500", "aime24",
        "--max-new-tokens", "7", "100",
        "--samples", "3",
        "--temperature", "1",
        "--out", str(out),
    ])
    longest_first = [100, 100, 7, 7]
    assert engine_calls == [
        "starts in float32",
        (4, longest_first, None),
        (4, longest_first, ("mine", "folder")),
    ], "one call for each model, with the prompts of both sets"

    results = json.loads(out.read_text())["results"]
    # The budget, then in percent: right samples, problems with a right sample, right majorities,
    # and answers that use up the whole budget.
    names = ("max_new_tokens", "mean", "any", "vote", "cut_off")
    scores = [(r["model"], r["set"], *(round(r[name], 1) for name in names)) for r in results]
    assert scores == [
        ("base", "math500", 7, 50, 100, 50, 100),
        ("base", "aime24", 100, 50, 100, 50, 0),
        ("mine", "math500", 7, 33.3, 50, 50, 100),
        ("mine", "aime24", 100, 33.3, 50, 50, 0),
    ]


def test_no_base_scores_only_the_adapters(engine_calls):
    options = ["--samples", "3", "--temperature", "1", "--adapter", "mine=folder", "--no-base"]
    vivace_eval.main(["--model", "m", *options])
    assert [adapter for _, _, adapter in engine_calls[1:]] == [("mine", "folder")]


@pytest.mark.parametrize("n, scored", [("1", 1), ("2", 2), ("0", 2), ("-1", 2)])
def test_vivace_eval_scores_the_first_n_problems(engine_calls, n, scored):
    """0 and less mean all problems, as in the setting `eval_n` of a recipe."""
    vivace_eval.main(["--model", "m", "--samples", "3", "--temperature", "1", "--n", n])
    assert [prompts for prompts, _, _ in engine_calls[1:]] == [scored]
    assert vivace_eval.parse_args(["--model", "m"]).n == 0, "without --n it scores the whole set"


def test_a_model_that_fails_leaves_the_answers_of_the_models_before_it(tmp_path, engine_calls):
    """One model can take an hour. Here the folder of the file is a new one."""
    out = tmp_path / "scores" / "math.json"
    command = ["--model", "m", "--samples", "3", "--temperature", "1", "--out", str(out)]
    with pytest.raises(RuntimeError, match="cannot be loaded"):
        vivace_eval.main([*command, "--adapter", "mine=folder", "--adapter", "broken=folder"])
    assert [r["model"] for r in json.loads(out.read_text())["results"]] == ["base", "mine"]


def test_a_full_disk_leaves_the_answers_that_are_written(tmp_path, engine_calls, monkeypatch):
    """The file is written again after every model, with the answers of all models so far."""
    out, written = tmp_path / "math.json", []
    whole = json.dump

    def dump(content, file, **options):
        written.append(content)
        if len(written) == 2:
            file.write('{"args":')
            raise OSError("No space left on device")
        whole(content, file, **options)

    monkeypatch.setattr(vivace_eval.json, "dump", dump)
    with pytest.raises(OSError, match="No space left"):
        vivace_eval.main(["--model", "m", "--out", str(out), "--adapter", "mine=folder"])
    assert [r["model"] for r in json.loads(out.read_text())["results"]] == ["base"]


@pytest.mark.parametrize("ranks, room", [([16], 16), ([16, 48], 64), ([256, 8], 256)])
def test_vllm_gets_room_for_the_largest_adapter(adapter, ranks, room):
    """It takes only certain sizes. With too little room it stops after the base model's answers."""
    folders = [adapter(f"rank_{rank}", rank) for rank in ranks]
    assert vivace_eval.max_lora_rank(folders) == room


def test_an_adapter_of_another_model_is_named(adapter, engine_calls, capsys):
    """vLLM takes it as long as the sizes fit, for example with the instruct model of that size."""
    adapter("other", trained_on="m-Instruct")
    vivace_eval.main(["--model", "m", "--adapter", "a=folder", "--adapter", "b=other"])
    assert capsys.readouterr().err == "vivace-eval: adapter b was trained on m-Instruct, not on m\n"


def test_an_adapter_of_the_same_folder_is_not_named(tmp_path, adapter, engine_calls, capsys):
    """Training notes the folder of a local model as it was typed. Here it is typed differently."""
    (tmp_path / "models" / "mine").mkdir(parents=True)
    adapter("same", trained_on=str(tmp_path / "models" / "mine"))
    adapter("older", trained_on=None)
    vivace_eval.main(["--model", "models/mine/", "--adapter", "a=same", "--adapter", "b=older"])
    assert capsys.readouterr().err == ""


def test_a_missing_adapter_stops_before_the_engine_starts(engine_calls):
    with pytest.raises(FileNotFoundError, match="no_such_folder/adapter_config.json"):
        vivace_eval.main(["--model", "m", "--adapter", "mine=no_such_folder"])
    assert engine_calls == []


def test_one_greedy_answer_has_one_score(engine_calls, capsys):
    """Without several samples `any` and `vote` would only repeat it."""
    vivace_eval.main(["--model", "m"])
    assert capsys.readouterr().out.split("  ") == [
        "model base", "set math500", "problems 2", "samples 1", "max_new_tokens 1024",
        "mean 50.00", "mean_tokens 7.00", "cut_off 0.00\n",
    ]


def test_a_file_that_cannot_be_written_stops_before_the_engine_starts(tmp_path, engine_calls):
    """Neither the file nor the one beside it, which is written first and then renamed."""
    (tmp_path / "scores.json.new").mkdir()
    for path in (tmp_path, tmp_path / "scores.json"):
        with pytest.raises(IsADirectoryError):
            vivace_eval.main(["--model", "m", "--out", str(path)])
    assert engine_calls == []


@pytest.mark.parametrize("mistake, message", [
    # Greedy answers are all the same. vLLM refuses them too, but only after the model has loaded.
    (["--samples", "3"], "--samples above 1 needs a --temperature above 0"),
    (["--sets", "math500", "aime24", "aime25", "--max-new-tokens", "10", "100"], "one budget, or"),
    (["--adapter", "runs/my_run/final_model"], "NAME=DIR"),
    (["--no-base"], "no model to score"),
], ids=["greedy-samples", "budgets", "adapter", "no-model"])
def test_a_command_that_cannot_work_stops_before_the_engine(engine_calls, capsys, mistake, message):
    """Starting vLLM takes a minute and more."""
    with pytest.raises(SystemExit):
        vivace_eval.main(["--model", "m", *mistake])
    assert message in capsys.readouterr().err
    assert engine_calls == []


# ---------------------------------------------------------- tools/rescore_evals.py


def write_samples(path, correct, incorrect):
    """A file as the trainer writes it. Every sample is given as (reference, answer)."""

    def samples(pairs):
        return [
            {"question": "p", "ground_truth": reference, "response": response(answer)}
            for reference, answer in pairs
        ]

    path.write_text(json.dumps({"correct": samples(correct), "incorrect": samples(incorrect)}))


@pytest.fixture
def rescored(tmp_path, monkeypatch, capsys):
    """rescored() is what the tool prints: {name of the file: the words behind it}."""

    def run(*names):
        files = [str(tmp_path / name) for name in names or ["*.json"]]
        monkeypatch.setattr(sys, "argv", ["rescore_evals.py", *files])
        runpy.run_path("tools/rescore_evals.py", run_name="__main__")
        _, *lines = capsys.readouterr().out.splitlines()
        rows = [line.split() for line in lines]
        return {path.rsplit("/", 1)[1]: words for path, *words in rows}

    return run


def test_rescoring_counts_verdicts_that_changed_in_both_directions(tmp_path, rescored):
    """One verdict up and one down leave the accuracy as it was. The last two columns show them."""
    name = "eval_samples_final_math500.json"
    write_samples(
        tmp_path / name,
        correct=[("5", "5"), ("5", "6")],
        incorrect=[("4", r"\[ 4 \]"), ("4", "5")],
    )
    assert rescored() == {name: ["4", "50.00", "50.00", "1", "1"]}, "n, was %, is %, +, -"


@pytest.mark.parametrize("names", [[], ["nothing_*.json"]])
def test_rescoring_says_that_no_file_matches(monkeypatch, names):
    """An empty table would look like a result."""
    monkeypatch.setattr(sys, "argv", ["rescore_evals.py", *names])
    with pytest.raises(SystemExit, match="no file matches"):
        runpy.run_path("tools/rescore_evals.py", run_name="__main__")


def test_rescoring_takes_several_files(tmp_path, rescored):
    """Without quotes the shell hands over the names of all files and not the pattern."""
    names = ["eval_samples_final_gsm8k.json", "eval_samples_final_math500.json"]
    for name in names:
        write_samples(tmp_path / name, correct=[("5", "5")], incorrect=[])
    assert list(rescored(*names)) == names
    with pytest.raises(SystemExit, match=r"no file matches \['.*/typo_\*.json'\]"):
        rescored(*names, "typo_*.json")


def test_rescoring_takes_a_file_whose_folder_looks_like_a_pattern(tmp_path, rescored):
    (tmp_path / "[best]_run").mkdir()
    name = "eval_samples_final_gsm8k.json"
    write_samples(tmp_path / "[best]_run" / name, correct=[("5", "5")], incorrect=[])
    assert list(rescored(f"[best]_run/{name}")) == [name]


def test_rescoring_uses_the_rule_of_the_set_in_the_file_name(tmp_path, rescored):
    """GSM8K accepts the last number of a text and a difference below 0.001. MATH does not."""
    pairs = [("4", "4 inches per second"), ("0.33333", "0.3333"), (42.0, "42")]
    for name in ("final_gsm8k", "baseline_math500", "final"):
        write_samples(tmp_path / f"eval_samples_{name}.json", correct=[], incorrect=pairs)
    printed = rescored()
    assert printed["eval_samples_final_gsm8k.json"] == ["3", "0.00", "100.00", "3", "0"]
    assert printed["eval_samples_baseline_math500.json"] == ["3", "0.00", "33.33", "1", "0"]
    assert printed["eval_samples_final.json"][:2] == ["left", "out:"], "it names no set"


def test_rescoring_reads_a_missing_reference_from_the_set(tmp_path, rescored, monkeypatch):
    """Old files hold no reference that is not a number. Compared with nothing, every answer to such
    a problem would count as wrong."""
    math500 = type(make_env("math500"))
    monkeypatch.setattr(math500, "load_split", lambda self, split: [Example("p", r"\frac{1}{2}")])
    name = "eval_samples_final_math500.json"
    write_samples(tmp_path / name, correct=[], incorrect=[(None, "0.5"), (None, "2")])
    assert rescored() == {name: ["2", "0.00", "50.00", "1", "0"]}
