"""Env tests: row parsing, pinned loads, train filters.

No network: `datasets.load_dataset` is stubbed, and the rows are made up.
"""

import datasets
import pytest

from vivace.envs.math import MATHEnv, parse_deepmath_row
from vivace.envs.revisions import DATASET_REVISIONS

DEEPMATH = "zwhe99/DeepMath-103K"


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


# --- DeepMath-103K (MATHEnv corpus) ------------------------------------------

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
    train = MATHEnv(corpus="deepmath").load_split("train")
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
    env = MATHEnv(corpus="deepmath", min_difficulty=5, max_difficulty=7)
    assert [ex.difficulty for ex in env.load_split("train")] == [5.0, 6.5, 7.0]


def test_one_sided_difficulty_bound(hub):
    hub.rows[DEEPMATH] = [_dm(answer=str(i), difficulty=d) for i, d in enumerate([3.0, 5.0, 8.0])]
    env = MATHEnv(corpus="deepmath", max_difficulty=5)
    assert [ex.difficulty for ex in env.load_split("train")] == [3.0, 5.0]


def test_drop_binary_removes_yes_no_true_false(hub):
    answers = ["Yes", "no", "True", "FALSE", "12", "\\frac{1}{2}"]
    hub.rows[DEEPMATH] = [_dm(answer=a) for a in answers]
    kept = MATHEnv(corpus="deepmath", drop_binary=True).load_split("train")
    assert [ex.answer for ex in kept] == ["12", "\\frac{1}{2}"]
    hub.rows[DEEPMATH] = [_dm(answer=a) for a in answers]
    assert len(MATHEnv(corpus="deepmath").load_split("train")) == 6   # off by default


def test_n_train_applies_after_the_filters(hub):
    hub.rows[DEEPMATH] = [_dm(answer=str(i), difficulty=d)
                          for i, d in enumerate([3.0, 6.0, 6.0, 6.0])]
    env = MATHEnv(corpus="deepmath", min_difficulty=5, n_train=2)
    assert [ex.answer for ex in env.load_split("train")] == ["1", "2"]
