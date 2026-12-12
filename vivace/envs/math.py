"""MATH training environment.

Loads competition-math training data via the `corpus` parameter:

    corpus="hendrycks"  → EleutherAI/hendrycks_math (7 subject configs, ~7.5K train)
    corpus="deepmath"   → zwhe99/DeepMath-103K (103K, difficulty 3-9 in 0.5 steps)
    corpus="numina"     → not yet wired

The eval counterpart is `MATH500Env` (500-problem held-out subset of the MATH
test split). Training on MATH-500 leaks the eval set, so this env intentionally
does not expose the test split — pair it with MATH500Env for evaluation.

Hendrycks ground truths are extracted from the `\\boxed{...}` block at the end of
each problem's `solution` field — the standard answer-marker convention used
across MATH-derivative datasets. DeepMath ships a `final_answer` column; 18 % of
those are Yes/No/True/False (50 % at difficulty >= 8) — see `drop_binary`.
"""

from __future__ import annotations

import re
from typing import Callable

from vivace.envs.base import Env, Example
from vivace.envs.math_prompt import make_prompt
from vivace.envs.revisions import DATASET_REVISIONS
from vivace.rewards import (
    DEFAULT_REWARD_CONFIG,
    RewardConfig,
    _math_correct,
    extract_answer,
    math_correct_batch,
    math_reward_batch,
    math_reward_single,
)

_HENDRYCKS_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def _extract_boxed(text: str) -> str | None:
    """Pull the contents of the last \\boxed{...} in `text`.

    Brace-balanced — naive regex misses nested braces (\\boxed{\\frac{1}{2}}).
    Returns None if no \\boxed{ token is present.
    """
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:i]
            depth -= 1
    return None


_DEEPMATH = "zwhe99/DeepMath-103K"
_BINARY_ANSWERS = frozenset({"yes", "no", "true", "false"})


def parse_deepmath_row(row: dict) -> Example | None:
    """One DeepMath-103K row → Example; None when there is no answer to verify against."""
    answer = (row["final_answer"] or "").strip()
    if not answer:
        return None
    return Example(
        problem=row["question"],
        answer=answer,
        difficulty=row["difficulty"] if row["difficulty"] >= 0 else None,   # -1.0 = unrated
        topic=row["topic"],
    )


def _level_to_float(level: str | None) -> float | None:
    """'Level 5' → 5.0; missing or malformed → None."""
    if not level:
        return None
    m = re.search(r"\d+", level)
    return float(m.group()) if m else None


class MATHEnv(Env):
    """Competition-math training corpus. Defaults to Hendrycks MATH train.

    `reward_overrides` lets a yaml override individual RewardConfig fields
    (e.g. `{"correct_bonus": 5.0, "strict_format_bonus": 0.05}`) without
    needing a new env class. Configure via `env_kwargs` in the trainer yaml.

    `min_difficulty` / `max_difficulty` (inclusive) keep rows by `Example.difficulty`
    — Hendrycks levels 1-5, DeepMath 3-9; unrated rows are dropped when either is set.
    `drop_binary` removes Yes/No/True/False answers, which a guess gets right.
    `n_train` truncates after these filters.
    """

    name = "math"

    def __init__(
        self,
        corpus: str = "hendrycks",
        n_train: int | None = None,
        reward_overrides: dict | None = None,
        min_difficulty: float | None = None,
        max_difficulty: float | None = None,
        drop_binary: bool = False,
    ):
        self.corpus = corpus
        self.n_train = n_train
        self.min_difficulty = min_difficulty
        self.max_difficulty = max_difficulty
        self.drop_binary = drop_binary
        if reward_overrides:
            base = DEFAULT_REWARD_CONFIG.__dict__
            self._reward_cfg: RewardConfig = RewardConfig(**{**base, **reward_overrides})
        else:
            self._reward_cfg = DEFAULT_REWARD_CONFIG
        self._train: list[Example] | None = None

    def _load(self) -> None:
        if self._train is not None:
            return
        if self.corpus == "hendrycks":
            rows = self._load_hendrycks()
        elif self.corpus == "deepmath":
            rows = self._load_deepmath()
        elif self.corpus == "numina":
            raise NotImplementedError("corpus='numina' not yet wired")
        else:
            raise ValueError(f"unknown corpus: {self.corpus!r}")

        lo, hi = self.min_difficulty, self.max_difficulty
        if lo is not None or hi is not None:
            rows = [ex for ex in rows if ex.difficulty is not None
                    and (lo is None or ex.difficulty >= lo)
                    and (hi is None or ex.difficulty <= hi)]
        if self.drop_binary:
            rows = [ex for ex in rows if ex.answer.lower() not in _BINARY_ANSWERS]
        self._train = rows[: self.n_train] if self.n_train is not None else rows

    def _load_hendrycks(self) -> list[Example]:
        from datasets import load_dataset
        rows: list[Example] = []
        for subj in _HENDRYCKS_SUBJECTS:
            ds = load_dataset("EleutherAI/hendrycks_math", subj, split="train",
                              revision=DATASET_REVISIONS["EleutherAI/hendrycks_math"])
            for r in ds:
                ans = _extract_boxed(r["solution"])
                if ans is None:
                    # Skip rare rows whose solution doesn't end in \boxed{}
                    # (parser would have nothing to verify against).
                    continue
                rows.append(Example(
                    problem=r["problem"],
                    answer=ans,
                    difficulty=_level_to_float(r.get("level")),
                    topic=r.get("type") or subj,
                    metadata={"subject": subj},
                ))
        return rows

    def _load_deepmath(self) -> list[Example]:
        from datasets import load_dataset
        # columns=: the three R1 solution columns are 2.1 GB and unused; without them
        # the first load reads ~30 MB (about 2 minutes), then it is cached.
        ds = load_dataset(_DEEPMATH, split="train", revision=DATASET_REVISIONS[_DEEPMATH],
                          columns=["question", "final_answer", "difficulty", "topic"])
        return [ex for ex in map(parse_deepmath_row, ds) if ex is not None]

    def load_split(self, split: str) -> list[Example]:
        if split == "eval":
            raise ValueError(
                "MATHEnv is train-only — use MATH500Env for evaluation "
                "(MATH-500 is the canonical held-out subset of the MATH test set)"
            )
        if split != "train":
            raise ValueError(f"unknown split: {split!r}")
        self._load()
        return self._train  # type: ignore[return-value]

    def format_prompt(self, example: Example) -> str:
        return make_prompt(example.problem)

    @property
    def reward_fn(self) -> Callable:
        cfg = self._reward_cfg
        if cfg is DEFAULT_REWARD_CONFIG:
            return math_reward_single   # fast path — no closure when no override
        def _scored(
            response: str, example,
            response_token_count: int | None = None,
            max_new_tokens: int | None = None,
        ) -> float:
            tokens = [response_token_count] if response_token_count is not None else None
            return math_reward_batch(
                [response], [example.answer], cfg,
                response_token_counts=tokens, max_new_tokens=max_new_tokens,
            )[0]
        return _scored

    def is_correct(self, response: str, example: Example) -> bool:
        # LaTeX ground truths — sympy-backed equivalence, same as the reward path.
        return _math_correct(example.answer, extract_answer(response))

    def is_correct_batch(self, responses: list[str], examples: list[Example]) -> list[bool]:
        return math_correct_batch([ex.answer for ex in examples],
                                  [extract_answer(r) for r in responses])

    def reward_breakdown(self, responses, examples, response_token_counts=None, max_new_tokens=None):
        return math_reward_batch(
            responses, [ex.answer for ex in examples], self._reward_cfg,
            response_token_counts=response_token_counts,
            max_new_tokens=max_new_tokens,
            return_components=True,
        )
