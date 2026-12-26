"""The table of data sets: row parsing, pinned loads, train filters.

No network: `datasets.load_dataset` is stubbed, and the rows are made up (the
MathArena sets are CC BY-NC-SA, so none of their problems are copied here).
"""

import re

import datasets
import pytest

import vivace.envs.math
from vivace.envs import ENV_REGISTRY, Env, Example, make_env
from vivace.envs.math import SETS, parse_gsm8k_row, parse_hendrycks_row, parse_row

DEEPMATH = SETS["deepmath"].repo
EVAL_ONLY = [name for name, s in SETS.items() if s.train is None]


@pytest.fixture
def hub(monkeypatch):
    """Stub `datasets.load_dataset`: serves `hub.rows[repo]`, records each call."""
    class Hub:
        def __init__(self):
            self.rows, self.calls = {}, []

    h = Hub()

    def fake_load_dataset(repo, *args, **kwargs):
        h.calls.append((repo, *args, kwargs))
        return h.rows[repo]

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    # A test makes up a few rows, and the table tells the size of the real set.
    monkeypatch.setattr(vivace.envs.math, "check_size", lambda *args: None)
    return h


def _dm(answer="7", difficulty=6.0, question="q"):
    return {"question": question, "final_answer": answer, "difficulty": difficulty,
            "topic": "Mathematics -> Algebra -> Other"}


# --- DeepMath-103K (corpus of `math`) ----------------------------------------

def test_deepmath_row_maps_fields():
    ex = parse_row(_dm(answer=" \\dfrac{1}{2} ", difficulty=6.5, question="Evaluate x."))
    assert ex.problem == "Evaluate x."
    assert ex.answer == "\\dfrac{1}{2}"
    assert ex.difficulty == 6.5
    assert ex.topic == "Mathematics -> Algebra -> Other"


def test_deepmath_row_without_answer_is_skipped():
    assert parse_row(_dm(answer="  ")) is None


def test_deepmath_row_unrated_difficulty_is_none():
    # The dataset marks its few unrated rows with -1.0.
    assert parse_row(_dm(difficulty=-1.0)).difficulty is None


def test_deepmath_loads_pinned_revision_without_solution_columns(hub):
    hub.rows[DEEPMATH] = [_dm(answer="1"), _dm(answer=""), _dm(answer="3")]
    train = make_env("math", corpus="deepmath").load_split("train")
    assert [ex.answer for ex in train] == ["1", "3"]
    repo, kwargs = hub.calls[0]
    assert repo == DEEPMATH
    assert kwargs["split"] == "train"
    assert kwargs["revision"] == SETS["deepmath"].revision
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


@pytest.mark.parametrize("n", [0, -1, None])
def test_zero_or_less_keeps_all_problems(hub, n):
    """As eval_n does in a recipe."""
    hub.rows[DEEPMATH] = [_dm(answer=str(i)) for i in range(3)]
    assert len(make_env("deepmath", n_train=n).load_split("train")) == 3


# --- MathArena competition sets (eval-only) ----------------------------------

def test_matharena_row_maps_fields():
    ex = parse_row({"problem_idx": 3, "problem": "Compute x.", "answer": " \\frac{1}{2} ",
                    "problem_type": ["Combinatorics", " Number Theory"]})
    assert ex.problem == "Compute x."
    assert ex.answer == "\\frac{1}{2}"
    assert ex.topic == "Combinatorics, Number Theory"
    assert ex.difficulty is None
    assert ex.metadata == {"problem_idx": 3}


@pytest.mark.parametrize("extra", [{}, {"problem_type": None}])
def test_matharena_row_without_problem_type(extra):
    # hmmt_nov_2025 has no such column; smallmath leaves it null on some rows.
    ex = parse_row({"problem_idx": 1, "problem": "p", "answer": "3", **extra})
    assert ex.topic is None


def test_smallmath_row_carries_level_and_stable_id():
    # problem_idx repeats across source competitions there; stable_id is the unique key.
    ex = parse_row({"problem_idx": 15, "problem": "p", "answer": "83", "level": 6,
                    "stable_id": "some_meet_2026_15",
                    "source_competition": "Some Meet 2026", "problem_type": None})
    assert ex.difficulty == 6.0
    assert ex.metadata == {"problem_idx": 15, "stable_id": "some_meet_2026_15",
                           "source_competition": "Some Meet 2026"}


# --- Every set of the table --------------------------------------------------

def test_rows_of_the_other_sets_give_the_same_fields():
    # AIME 2024: capital letters, and the answer is an integer. 0 is an answer too.
    ex = parse_row({"ID": "2024-I-1", "Problem": "p", "Answer": 204})
    assert (ex.problem, ex.answer) == ("p", "204")
    assert parse_row({"Problem": "p", "Answer": 0}).answer == "0"
    # MATH: the answer is the box of the solution. The two rows with an empty box stay, because
    # without them every seed would draw other problems than in all runs before.
    row = {"problem": "p", "solution": "so \\boxed{\\frac{1}{2}}."}
    ex = parse_hendrycks_row({**row, "level": "Level 5", "type": "Algebra"})
    assert (ex.answer, ex.difficulty, ex.topic) == ("\\frac{1}{2}", 5.0, "Algebra")
    assert parse_hendrycks_row({"problem": "p", "solution": "\\boxed{}"}).answer == ""
    assert parse_hendrycks_row({"problem": "p", "solution": "no box"}) is None
    # GSM8K: "reasoning #### number"
    ex = parse_gsm8k_row({"question": "q", "answer": "3 + 4 = 7\n#### 1,007"})
    assert (ex.answer, ex.metadata["reasoning"]) == ("1007", "3 + 4 = 7")


@pytest.mark.parametrize("name", SETS)
def test_a_set_loads_its_pinned_revision(hub, name):
    """A branch such as "main" can hold other problems tomorrow, so `revision` is a commit."""
    s = SETS[name]
    assert re.fullmatch(r"[0-9a-f]{40}", s.revision)
    # every set can read this row
    row = {"question": "q", "problem": "p", "solution": r"\boxed{5}", "answer": "#### 5"}
    hub.rows[s.repo] = [row]
    make_env(name).load_split("eval" if s.eval else "train")
    options = {"split": (s.eval or s.train)[0], "revision": s.revision}
    if s.columns:
        options["columns"] = list(s.columns)
    assert hub.calls == [(s.repo, *([config] if config else []), options) for config in s.configs]


def test_only_these_sets_can_be_trained_on():
    """A `train` in the row of a test set would leak the test."""
    assert {name for name, s in SETS.items() if s.train} == {"gsm8k", "math", "deepmath"}


@pytest.mark.parametrize("name", EVAL_ONLY)
def test_evaluation_sets_refuse_to_be_trained_on(name):
    with pytest.raises(ValueError, match="eval-only"):
        make_env(name).load_split("train")


@pytest.mark.parametrize("name, option", [
    ("math500", "n_train"), ("aime26", "n_train"), ("math", "n_eval"),
])
def test_a_number_of_problems_for_a_split_that_the_set_does_not_have_is_refused(name, option):
    """`n_train: 50` for math500, in place of n_eval, would score all 500 problems."""
    with pytest.raises(ValueError, match=f"{name} has no .*{option} would do nothing"):
        make_env(name, **{option: 50})


def test_a_corpus_that_does_not_fit_is_refused_before_anything_loads():
    """`--env gsm8k` with such a recipe would train on MATH and call it gsm8k."""
    with pytest.raises(ValueError, match="corpus.*`math`.*'gsm8k'"):
        make_env("gsm8k", corpus="hendrycks")
    with pytest.raises(ValueError, match="unknown corpus 'hendryks'; known: hendrycks, deepmath"):
        make_env("math", corpus="hendryks")


def test_a_filter_that_leaves_no_problem_stops_the_run(hub):
    """An empty set would be scored with 0 %, as if every answer were wrong."""
    hub.rows[SETS["aime26"].repo] = [{"problem": "p", "answer": "5"}]
    with pytest.raises(ValueError, match="aime26: no problem of 'eval'.*min_difficulty=3"):
        make_env("aime26", min_difficulty=3).load_split("eval")


@pytest.mark.parametrize("last_row", [
    {"problem": "p", "answer": None},                       # its answer is lost
    {"prompt": "p", "answer": "5"},                         # a column with another name
])
def test_a_set_that_lost_a_problem_stops_the_run(monkeypatch, last_row):
    """With 30 problems, one of them is 3.3 points of the score."""
    rows = [{"problem": "p", "answer": "5"}] * 30
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **options: rows)
    assert len(make_env("aime26").load_split("eval")) == 30
    rows[-1] = last_row
    with pytest.raises(ValueError, match="aime26: 29 problems of 'eval'.*SETS says 30"):
        make_env("aime26").load_split("eval")


@pytest.mark.parametrize("value", ["1e0", None, True])
def test_a_reward_that_is_no_number_is_refused_before_anything_loads(value):
    """YAML reads 1e0 as text. Without this check the first right answer stops the run."""
    with pytest.raises(ValueError, match="reward_overrides: correct_bonus must be a number"):
        make_env("math", reward_overrides={"correct_bonus": value})


def test_every_problem_set_gets_its_own_settings():
    from vivace.config import TrainerConfig
    from vivace.train.trainer import Trainer

    two = dict(env_name=["math", "math"], eval_envs=["gsm8k", "math"])
    deep = {"corpus": "deepmath"}
    cfg = TrainerConfig(**two, env_kwargs=[deep, {}], eval_env_kwargs=[{}, deep])
    trained, scored = Trainer._build_envs(cfg)
    assert [env.name for env in trained] == ["deepmath", "math"]
    # The charts keep the name that the recipe gives, here `math`.
    assert [(name, env.name) for name, env in scored] == [("gsm8k", "gsm8k"), ("math", "deepmath")]

    trained, scored = Trainer._build_envs(TrainerConfig(**two, env_kwargs=deep))
    assert [env.name for env in trained] == ["deepmath"] * 2, "one block is for all sets"
    assert scored[1][1].name == "math", "and not for the evaluation"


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
