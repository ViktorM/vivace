"""Env tests: row parsing, registry names, pinned loads, train filters.

No network: `datasets.load_dataset` is stubbed, and the rows are made up (the
MathArena sets are CC BY-NC-SA, so none of their problems are copied here).
"""

import datasets
import pytest

from vivace.envs import ENV_REGISTRY, Env, Example, make_env
from vivace.envs.math import parse_deepmath_row
from vivace.envs.matharena import parse_matharena_row
from vivace.envs.revisions import DATASET_REVISIONS

DEEPMATH = "zwhe99/DeepMath-103K"
MATHARENA = {
    "hmmt_feb25": "MathArena/hmmt_feb_2025",
    "hmmt_nov25": "MathArena/hmmt_nov_2025",
    "hmmt_feb26": "MathArena/hmmt_feb_2026",
    "brumo25":    "MathArena/brumo_2025",
    "smt25":      "MathArena/smt_2025",
    "cmimc25":    "MathArena/cmimc_2025",
    "smallmath":  "MathArena/smallmath",
}


@pytest.fixture
def hub(monkeypatch):
    """Stub `datasets.load_dataset`: serves `hub.rows[repo]`, records each call."""
    class Hub:
        def __init__(self):
            self.rows, self.calls = {}, []

    h = Hub()

    def fake_load_dataset(repo, *args, **kwargs):
        h.calls.append((repo, kwargs))
        return h.rows[repo]

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    return h


def _dm(answer="7", difficulty=6.0, question="q"):
    return {"question": question, "final_answer": answer, "difficulty": difficulty,
            "topic": "Mathematics -> Algebra -> Other"}


# --- DeepMath-103K (corpus of `math`) ----------------------------------------

def test_deepmath_row_maps_fields():
    ex = parse_deepmath_row(_dm(answer=" \\dfrac{1}{2} ", difficulty=6.5, question="Evaluate x."))
    assert ex.problem == "Evaluate x."
    assert ex.answer == "\\dfrac{1}{2}"
    assert ex.difficulty == 6.5
    assert ex.topic == "Mathematics -> Algebra -> Other"


def test_deepmath_row_without_answer_is_skipped():
    assert parse_deepmath_row(_dm(answer="  ")) is None


def test_deepmath_row_unrated_difficulty_is_none():
    # The dataset marks its few unrated rows with -1.0.
    assert parse_deepmath_row(_dm(difficulty=-1.0)).difficulty is None


def test_deepmath_loads_pinned_revision_without_solution_columns(hub):
    hub.rows[DEEPMATH] = [_dm(answer="1"), _dm(answer=""), _dm(answer="3")]
    train = make_env("math", corpus="deepmath").load_split("train")
    assert [ex.answer for ex in train] == ["1", "3"]
    repo, kwargs = hub.calls[0]
    assert repo == DEEPMATH
    assert kwargs["split"] == "train"
    assert kwargs["revision"] == DATASET_REVISIONS[DEEPMATH]
    # The three R1 solution columns are most of the download and are never used.
    assert kwargs["columns"] == ["question", "final_answer", "difficulty", "topic"]


def test_difficulty_bounds_filter_train_rows(hub):
    hub.rows[DEEPMATH] = [_dm(answer=str(i), difficulty=d)
                          for i, d in enumerate([3.0, 5.0, 6.5, 7.0, 8.0, -1.0])]
    env = make_env("math", corpus="deepmath", min_difficulty=5, max_difficulty=7)
    assert [ex.difficulty for ex in env.load_split("train")] == [5.0, 6.5, 7.0]


def test_one_sided_difficulty_bound(hub):
    hub.rows[DEEPMATH] = [_dm(answer=str(i), difficulty=d) for i, d in enumerate([3.0, 5.0, 8.0])]
    env = make_env("math", corpus="deepmath", max_difficulty=5)
    assert [ex.difficulty for ex in env.load_split("train")] == [3.0, 5.0]


def test_drop_binary_removes_yes_no_true_false(hub):
    answers = ["Yes", "no", "True", "FALSE", "12", "\\frac{1}{2}"]
    hub.rows[DEEPMATH] = [_dm(answer=a) for a in answers]
    kept = make_env("math", corpus="deepmath", drop_binary=True).load_split("train")
    assert [ex.answer for ex in kept] == ["12", "\\frac{1}{2}"]
    hub.rows[DEEPMATH] = [_dm(answer=a) for a in answers]
    assert len(make_env("math", corpus="deepmath").load_split("train")) == 6   # off by default


def test_n_train_applies_after_the_filters(hub):
    hub.rows[DEEPMATH] = [_dm(answer=str(i), difficulty=d)
                          for i, d in enumerate([3.0, 6.0, 6.0, 6.0])]
    env = make_env("math", corpus="deepmath", min_difficulty=5, n_train=2)
    assert [ex.answer for ex in env.load_split("train")] == ["1", "2"]


# --- MathArena competition sets (eval-only) ----------------------------------

def test_matharena_row_maps_fields():
    ex = parse_matharena_row({"problem_idx": 3, "problem": "Compute x.", "answer": " \\frac{1}{2} ",
                              "problem_type": ["Combinatorics", " Number Theory"]})
    assert ex.problem == "Compute x."
    assert ex.answer == "\\frac{1}{2}"
    assert ex.topic == "Combinatorics, Number Theory"
    assert ex.difficulty is None
    assert ex.metadata == {"problem_idx": 3}


@pytest.mark.parametrize("extra", [{}, {"problem_type": None}])
def test_matharena_row_without_problem_type(extra):
    # hmmt_nov_2025 has no such column; smallmath leaves it null on some rows.
    ex = parse_matharena_row({"problem_idx": 1, "problem": "p", "answer": "3", **extra})
    assert ex.topic is None


def test_smallmath_row_carries_level_and_stable_id():
    # problem_idx repeats across source competitions there; stable_id is the unique key.
    ex = parse_matharena_row({"problem_idx": 15, "problem": "p", "answer": "83", "level": 6,
                              "stable_id": "some_meet_2026_15",
                              "source_competition": "Some Meet 2026", "problem_type": None})
    assert ex.difficulty == 6.0
    assert ex.metadata == {"problem_idx": 15, "stable_id": "some_meet_2026_15",
                           "source_competition": "Some Meet 2026"}


@pytest.mark.parametrize("name", MATHARENA)
def test_matharena_env_is_registered_and_eval_only(name):
    env = make_env(name)
    assert env.name == name
    with pytest.raises(ValueError, match="eval-only"):
        env.load_split("train")


@pytest.mark.parametrize("name,repo", MATHARENA.items())
def test_matharena_env_loads_its_pinned_repo(hub, name, repo):
    hub.rows[repo] = [{"problem_idx": 1, "problem": "p1", "answer": "2^{9}"},
                      {"problem_idx": 2, "problem": "p2", "answer": "5"}]
    examples = make_env(name).load_split("eval")
    assert [(ex.problem, ex.answer) for ex in examples] == [("p1", "2^{9}"), ("p2", "5")]
    assert hub.calls == [(repo, {"split": "train", "revision": DATASET_REVISIONS[repo]})]


def test_every_problem_set_gets_its_own_settings():
    from vivace.config import TrainerConfig
    from vivace.train.trainer import Trainer

    two = dict(env_name=["math", "math"], eval_envs=["gsm8k", "math"])
    deep = {"corpus": "deepmath"}
    cfg = TrainerConfig(**two, env_kwargs=[deep, {}], eval_env_kwargs=[{}, deep])
    trained, scored = Trainer._build_envs(cfg)
    assert [env.corpus for env in trained] == ["deepmath", "hendrycks"]
    assert [(name, env.name) for name, env in scored] == [("gsm8k", "gsm8k"), ("math", "math")]
    assert scored[1][1].corpus == "deepmath"

    trained, scored = Trainer._build_envs(TrainerConfig(**two, env_kwargs=deep))
    assert [env.corpus for env in trained] == ["deepmath"] * 2, "one block is for all sets"
    assert scored[1][1].corpus == "hendrycks", "and not for the evaluation"


# --- The prompt ---------------------------------------------------------------

def test_every_set_and_an_env_of_your_own_ask_in_the_same_words():
    """All runs so far used these words. With other words, results cannot be compared."""

    class Own(Env):
        def load_split(self, split):
            return []

        @property
        def reward_fn(self):
            return lambda response, example: 0.0

    words = ("Respond in the following format:\n<think>\n...\n</think>\n<answer>\n...\n</answer>\n"
             "\nProblem: 1 + 1?\n")
    envs = [Own(), *(make_env(name) for name in ENV_REGISTRY)]
    assert {env.format_prompt(Example("1 + 1?", "2")) for env in envs} == {words}
