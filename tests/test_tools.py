"""tools/ scripts: the parts that run without a GPU."""

import importlib.util
import json
import runpy
import sys
from pathlib import Path

import pytest

from vivace.envs import make_env
from vivace.envs.base import Example
from vivace.envs.gsm8k import GSM8KEnv


def response(answer: str) -> str:
    return f"<think>\nx\n</think>\n<answer>\n{answer}\n</answer>"


def _load_tool(name: str):
    path = Path(__file__).resolve().parents[1] / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pass_at_k_tool_scores_gsm8k_like_the_env():
    tool = _load_tool("pass_at_k")
    # A MATH-trained policy answers GSM8K with a box inside the answer block.
    # GSM8KEnv.is_correct accepts it (the matcher behind eval/gsm8k/accuracy_pct);
    # the tool reports a number meant to be compared with that one.
    resp = "<think>\n6 * 3 = 18\n</think>\n<answer>\nShe makes \\boxed{18} dollars.\n</answer>"
    assert GSM8KEnv().is_correct(resp, Example(problem="p", answer="18"))
    assert tool.is_correct("gsm8k", resp, "18")


def test_pass_at_k_tool_sizes_the_context_from_token_counts():
    tool = _load_tool("pass_at_k")

    class _CharTokenizer:                      # one token a character: three times the old chars/3 estimate
        def __call__(self, texts):
            return {"input_ids": [list(range(len(t))) for t in texts]}

    # The longest prompt (900 tokens) plus the whole output budget must fit.
    assert tool.context_needed(_CharTokenizer(), ["a" * 900, "b" * 10], max_new_tokens=1024) >= 900 + 1024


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
