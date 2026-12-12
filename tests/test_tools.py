"""tools/ scripts: the parts that run without a GPU."""

import importlib.util
from pathlib import Path

from vivace.envs.base import Example
from vivace.envs.gsm8k import GSM8KEnv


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
