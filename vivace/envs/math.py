"""The maths data sets: one row in `SETS` for each, one class for all of them.

To add a set, add its row. `revision` pins the data, so that a result refers to fixed problems even
when the repository on the Hub is uploaded again. The number of problems is compared with those that
were loaded. To move a pin, copy the new `sha` from
https://huggingface.co/api/datasets/<repo> and run the baselines again. `run_manifest.json` records
the pins of a run.

A set without `train` refuses to be trained on, because that would leak the test.

The MathArena sets were held after Qwen2.5 was released (19 September 2024), so that family cannot
have seen them. Check the date for any other base model. Their licence is CC BY-NC-SA 4.0: they are
loaded from the Hub and not copied into this repository.

SmallMath adapts problems from AIME 2026 and HMMT 2026 among others. Do not pool it with `aime26` or
`hmmt_feb26`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Callable

from vivace.envs.base import Env, Example
from vivace.rewards import (
    RewardConfig,
    check_numbers,
    extract_answer,
    extract_boxed,
    gsm8k_reward_batch,
    math_correct_batch,
    math_reward_batch,
)

HENDRYCKS_SUBJECTS = (
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
    "prealgebra", "precalculus",
)
BINARY_ANSWERS = frozenset({"yes", "no", "true", "false"})
# Columns that say which problem it is. They are kept in `Example.metadata`.
ID_COLUMNS = ("problem_idx", "stable_id", "source_competition", "unique_id", "ID")


# --- One row of a data set as an Example -------------------------------------------------

def first_of(row: dict, *names: str):
    """The value of the first of these columns that the row has."""
    return next((row[n] for n in names if row.get(n) is not None), None)


def difficulty_of(row: dict) -> float | None:
    """6.5, 5 or "Level 5" as a number. DeepMath writes -1.0 for a problem without a rating."""
    number = re.search(r"-?\d+(?:\.\d+)?", str(first_of(row, "difficulty", "level")))
    return float(number[0]) if number and float(number[0]) >= 0 else None


def parse_row(row: dict) -> Example | None:
    """A row of a set with an answer column. None without a problem, or without an answer to it."""
    problem = first_of(row, "problem", "Problem", "question")
    answer = first_of(row, "answer", "Answer", "final_answer")
    if problem is None or answer is None or not str(answer).strip():
        return None
    topic = first_of(row, "topic", "subject", "type", "problem_type")
    if isinstance(topic, list):
        topic = ", ".join(t.strip() for t in topic)
    return Example(
        problem=problem,
        answer=str(answer).strip(),
        difficulty=difficulty_of(row),
        topic=topic,
        metadata={name: row[name] for name in ID_COLUMNS if name in row},
    )


def parse_hendrycks_row(row: dict) -> Example | None:
    """The reference is the last \\boxed{} of the solution. A row without one is skipped.

    Two of the 7,498 rows have an empty box, which no answer matches. They stay: leaving them out
    would change which problems every seed draws.
    """
    answer = extract_boxed(row["solution"])
    if answer is None:
        return None
    return Example(
        problem=row["problem"],
        answer=answer,
        difficulty=difficulty_of(row),
        topic=row.get("type"),
    )


def parse_gsm8k_row(row: dict) -> Example:
    """GSM8K's answer column is `reasoning #### number`."""
    reasoning, _, answer = row["answer"].rpartition("####")
    # sha1 and not hash(): Python salts the hash of a text in every process, so the ids would differ
    # between ranks and runs.
    question_id = hashlib.sha1(row["question"].encode()).hexdigest()[:12]
    return Example(
        problem=row["question"],
        answer=answer.strip().replace(",", ""),
        metadata={"reasoning": reasoning.strip(), "id": question_id},
    )


# --- The sets ----------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class MathSet:
    repo: str
    revision: str
    # The split on the Hub to train on and the one to evaluate on, each with its number of problems.
    # None: the set is not for that. Many test sets call their only split "train".
    train: tuple[str, int] | None = None
    eval: tuple[str, int] | None = None
    configs: tuple[str | None, ...] = (None,)
    columns: tuple[str, ...] | None = None      # read only these columns
    parse: Callable[[dict], Example | None] = parse_row
    # Every reference is a whole number. Training pays only for an answer that is nothing but the
    # number, and `int_bonus` for a whole number. The test is not that strict: `check_numbers` also
    # reads a box and a text that ends in the number.
    whole_numbers: bool = False


SETS: dict[str, MathSet] = {
    "gsm8k": MathSet(
        "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
        train=("train", 7473), eval=("test", 1319), configs=("main",),
        parse=parse_gsm8k_row, whole_numbers=True,
    ),
    "math": MathSet(
        "EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3",
        train=("train", 7498), configs=HENDRYCKS_SUBJECTS, parse=parse_hendrycks_row,
    ),
    # Difficulty 1 to 10, almost all 3 to 9. The three columns with solutions are 2.1 GB and unused.
    # Without them the first load reads about 30 MB.
    "deepmath": MathSet(
        "zwhe99/DeepMath-103K", "5cf055d1fe3d7a2eb19719ac020211469736ae44",
        train=("train", 103020), columns=("question", "final_answer", "difficulty", "topic"),
    ),
    "math500": MathSet(
        "HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", eval=("test", 500)
    ),
    "aime24": MathSet(
        "Maxwell-Jia/AIME_2024", "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792", eval=("train", 30)
    ),
    "aime25": MathSet(
        "opencompass/AIME2025", "a6ad95f611d72cf628a80b58bd0432ef6638f958",
        eval=("test", 30), configs=("AIME2025-I", "AIME2025-II"),
    ),
    "aime26": MathSet(
        "MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112", eval=("train", 30)
    ),
    "hmmt_feb25": MathSet(
        "MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1", eval=("train", 30)
    ),
    "hmmt_nov25": MathSet(
        "MathArena/hmmt_nov_2025", "118dbfb45c4c9467c672268ed55166642897aa46", eval=("train", 30)
    ),
    "hmmt_feb26": MathSet(
        "MathArena/hmmt_feb_2026", "589a53fe152febc0f4f99f3e561007bf8da8e664", eval=("train", 33)
    ),
    "brumo25": MathSet(
        "MathArena/brumo_2025", "6de9bc0987f5710c6376ee980e1483dbeb55cfda", eval=("train", 30)
    ),
    "smt25": MathSet(
        "MathArena/smt_2025", "d8e99d83f1583842f46d4953cd960eea5d887e45", eval=("train", 53)
    ),
    "cmimc25": MathSet(
        "MathArena/cmimc_2025", "7b3ca7c4b417d31b1f97f781f39fc4f97f1b9185", eval=("train", 40)
    ),
    "smallmath": MathSet(
        "MathArena/smallmath", "13ef9727659718de8bcba221cfe8f8a65bf88a99", eval=("train", 600)
    ),
}
# Older recipes chose the training problems of `math` with `corpus:`.
CORPUS = {"hendrycks": "math", "deepmath": "deepmath"}


def check_size(name: str, split: str, loaded: int, size: int) -> None:
    """A set must not lose problems without a word, for example when its revision changes."""
    if loaded != size:
        raise ValueError(
            f"{name}: {loaded} problems of {split!r} were loaded, and its row in SETS says {size}. "
            "A row of the data without a problem or an answer is left out. Columns with other "
            "names need a `parse` of their own"
        )


class MathSetEnv(Env):
    """One set of the table.

    reward_overrides    change single weights of `RewardConfig`
    min_difficulty      keep the problems from this difficulty on
    max_difficulty      keep the problems up to this difficulty
                        MATH has levels 1 to 5, DeepMath 1 to 10, almost all 3 to 9. When one of
                        the two is set, problems without a rating go.
    drop_binary         drop the problems whose answer is yes, no, true or false. A guess is often
                        right. They are 18 % of DeepMath, and 50 % of its problems from difficulty 8
                        on.
    n_train, n_eval     keep the first n of what is left; 0 or less: all of them
    """

    def __init__(
        self,
        name: str = "math",
        *,
        corpus: str | None = None,
        reward_overrides: dict | None = None,
        min_difficulty: float | None = None,
        max_difficulty: float | None = None,
        drop_binary: bool = False,
        n_train: int | None = None,
        n_eval: int | None = None,
    ):
        if corpus is not None:
            if name != "math":
                raise ValueError(f"corpus chooses the problems of `math`, not those of {name!r}")
            if corpus not in CORPUS:
                raise ValueError(f"unknown corpus {corpus!r}; known: {', '.join(CORPUS)}")
            name = CORPUS[corpus]
        self.name = name
        self.set = SETS[name]
        self.reward_cfg = RewardConfig(**(reward_overrides or {}))
        self.min_difficulty = min_difficulty
        self.max_difficulty = max_difficulty
        self.drop_binary = drop_binary
        self.keep = {"train": n_train, "eval": n_eval}
        for split, n in self.keep.items():
            if n is not None and getattr(self.set, split) is None:
                raise ValueError(f"{name} has no {split!r} split: n_{split} would do nothing")
        self._splits: dict[str, list[Example]] = {}

    def reward_breakdown(
        self, responses, examples, response_token_counts=None, max_new_tokens=None
    ):
        reward_batch = gsm8k_reward_batch if self.set.whole_numbers else math_reward_batch
        return reward_batch(
            responses, [example.answer for example in examples], self.reward_cfg,
            response_token_counts=response_token_counts, max_new_tokens=max_new_tokens,
            return_components=True,
        )

    def reward_fn(self, response, example, response_token_count=None, max_new_tokens=None) -> float:
        counts = None if response_token_count is None else [response_token_count]
        return self.reward_breakdown([response], [example], counts, max_new_tokens)[0][0]

    def is_correct_batch(self, responses: list[str], examples: list[Example]) -> list[bool]:
        """All answers are checked in one call, which uses several processes."""
        check = check_numbers if self.set.whole_numbers else math_correct_batch
        return check([example.answer for example in examples],
                     [extract_answer(response) for response in responses])

    def is_correct(self, response: str, example: Example) -> bool:
        return self.is_correct_batch([response], [example])[0]

    def load_split(self, split: str) -> list[Example]:
        if split not in self.keep:
            raise ValueError(f"unknown split {split!r}: expected 'train' or 'eval'")
        if getattr(self.set, split) is None:
            only = "eval-only" if split == "train" else "train-only, evaluate on math500"
            raise ValueError(f"{self.name} has no {split!r} split: it is {only}")
        if split not in self._splits:
            from datasets import load_dataset
            hub_split, size = getattr(self.set, split)
            options = {"split": hub_split, "revision": self.set.revision}
            if self.set.columns:
                options["columns"] = list(self.set.columns)
            examples = []
            for config in self.set.configs:
                where = [self.set.repo, config] if config else [self.set.repo]
                for row in load_dataset(*where, **options):
                    example = self.set.parse(row)
                    if example is not None:
                        examples.append(example)
            check_size(self.name, split, len(examples), size)
            examples = [example for example in examples if self._wanted(example)]
            if not examples:
                raise ValueError(
                    f"{self.name}: no problem of {split!r} is left with "
                    f"min_difficulty={self.min_difficulty}, max_difficulty={self.max_difficulty}, "
                    f"drop_binary={self.drop_binary}. Most test sets have no ratings"
                )
            n = self.keep[split] or 0
            self._splits[split] = examples[:n] if n > 0 else examples
        return self._splits[split]

    def _wanted(self, ex: Example) -> bool:
        if self.drop_binary and ex.answer.lower() in BINARY_ANSWERS:
            return False
        if self.min_difficulty is None and self.max_difficulty is None:
            return True
        low = self.min_difficulty if self.min_difficulty is not None else 0
        high = self.max_difficulty if self.max_difficulty is not None else float("inf")
        return ex.difficulty is not None and low <= ex.difficulty <= high
