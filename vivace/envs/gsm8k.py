"""GSM8K environment.

Loads `openai/gsm8k` (HF datasets), splits the `####`-delimited answer field
into reasoning + final answer, and exposes train/test as `Example` lists. The
system prompt requests `<think>...</think><answer>...</answer>`, which is what
the format rewards in `vivace/rewards.py` score.
"""

from __future__ import annotations

import hashlib
import re
from typing import Callable

from vivace.envs.base import Env, Example
from vivace.envs.math import _extract_boxed
from vivace.envs.revisions import DATASET_REVISIONS
from vivace.rewards import (
    DEFAULT_REWARD_CONFIG,
    RewardConfig,
    _math_correct,
    answer_match,
    extract_answer,
    gsm8k_reward_batch,
    gsm8k_reward_single,
)

# A number inside a sentence: digits, thousands commas, a decimal part. A minus sign counts only when it
# does not follow a word character, so "5-7" reads as 5 and 7.
_NUMBER_IN_TEXT = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?")


def _last_number(text: str) -> str | None:
    """The last number written in `text`, as written (commas kept for `to_float`), or None."""
    found = _NUMBER_IN_TEXT.findall(text)
    return found[-1].rstrip(",") if found else None


SYSTEM_PROMPT = """\
Respond in the following format:
<think>
...
</think>
<answer>
...
</answer>
"""


def make_prompt(question: str) -> str:
    return f"{SYSTEM_PROMPT}\nProblem: {question}\n"


def parse_gsm8k_row(row: dict) -> Example:
    """Split GSM8K's `answer` field into reasoning + final answer."""
    parts = row["answer"].split("####")
    reasoning = parts[0].strip() if len(parts) > 1 else ""
    answer = parts[-1].strip().replace(",", "")
    return Example(
        problem=row["question"],
        answer=answer,
        # sha1, not hash(): str hashes are salted per process, so ids would differ across ranks and runs.
        metadata={"reasoning": reasoning,
                  "id": hashlib.sha1(row["question"].encode()).hexdigest()[:12]},
    )


class GSM8KEnv(Env):
    """OpenAI GSM8K grade-school math word problems.

    Usage:
        env = GSM8KEnv()
        train = env.load_split("train")     # ~7.5K examples
        eval_ = env.load_split("eval")      # ~1.3K examples
        prompt = env.format_prompt(train[0])
    """

    name = "gsm8k"

    def __init__(self, n_eval: int | None = None, reward_overrides: dict | None = None):
        self.n_eval = n_eval
        self._splits: dict[str, list[Example]] = {}
        if reward_overrides:
            base = DEFAULT_REWARD_CONFIG.__dict__
            self._reward_cfg: RewardConfig = RewardConfig(**{**base, **reward_overrides})
        else:
            self._reward_cfg = DEFAULT_REWARD_CONFIG

    def _load(self) -> None:
        if self._splits:
            return
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", revision=DATASET_REVISIONS["openai/gsm8k"])
        self._splits["train"] = [parse_gsm8k_row(ex) for ex in ds["train"]]
        eval_examples = [parse_gsm8k_row(ex) for ex in ds["test"]]
        if self.n_eval is not None:
            eval_examples = eval_examples[: self.n_eval]
        self._splits["eval"] = eval_examples

    def load_split(self, split: str) -> list[Example]:
        self._load()
        if split not in self._splits:
            raise ValueError(f"unknown split: {split!r} (expected 'train' or 'eval')")
        return self._splits[split]

    def format_prompt(self, example: Example) -> str:
        return make_prompt(example.problem)

    def is_correct(self, response: str, example: Example) -> bool:
        """Eval matcher: a bare number, else the last \\boxed{}, else the last number in the block.

        MATH-trained policies write the worked solution inside <answer> and end with
        \\boxed{N}; a base model, and a trained one on some checkpoints, answers a word
        problem with a sentence ("Sally spends a total of $32."). The whole-block float
        coercion the training reward uses scores both 0. Loosening-only: a bare number
        still matches first, so gsm8k-trained results are unchanged, and a \\boxed{} in
        the block is never replaced by another number. The training reward is not changed."""
        block = extract_answer(response)
        if answer_match(example.answer, block):
            return True
        boxed = _extract_boxed(block)   # brace-balanced last \\boxed{}, shared with MATH
        if boxed is not None:
            return _math_correct(str(example.answer), boxed)
        last = _last_number(block)
        return last is not None and answer_match(example.answer, last)

    @property
    def reward_fn(self) -> Callable:
        cfg = self._reward_cfg
        if cfg is DEFAULT_REWARD_CONFIG:
            return gsm8k_reward_single   # fast path — no closure when no override
        def _scored(
            response: str, example,
            response_token_count: int | None = None,
            max_new_tokens: int | None = None,
        ) -> float:
            tokens = [response_token_count] if response_token_count is not None else None
            return gsm8k_reward_batch(
                [response], [example.answer], cfg,
                response_token_counts=tokens, max_new_tokens=max_new_tokens,
            )[0]
        return _scored

    def reward_breakdown(self, responses, examples, response_token_counts=None, max_new_tokens=None):
        return gsm8k_reward_batch(
            responses, [ex.answer for ex in examples], self._reward_cfg,
            response_token_counts=response_token_counts,
            max_new_tokens=max_new_tokens,
            return_components=True,
        )
