"""An answer that breaks its checker loses its own reward and nothing else.

The LaTeX answers of a step are compared in a few worker processes. A worker can hang, or be killed
because the comparison takes too much memory. Neither may stop the run, and no such answer may be
compared inside the trainer itself.
"""

import multiprocessing
import os
import signal
import threading
import time

# A new worker is a copy of this process. With the library loaded here it is ready at once.
# Otherwise it loads it first, and on a busy machine that takes longer than the test waits.
import math_verify  # noqa: F401
import pytest

import vivace.rewards as rewards

TRAINER = os.getpid()  # a worker is a copy of this process and keeps this number

# The first test calls from a second thread, so that a call that never ends can be given up.
pytestmark = pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")


def check_that_can_break(reference, answer):
    """Takes the place of the comparison of two LaTeX answers."""
    if answer in (r"\hang", r"\kill"):
        assert os.getpid() != TRAINER, "the answer was compared inside the trainer"
        time.sleep(30) if answer == r"\hang" else os.kill(os.getpid(), signal.SIGKILL)
    return reference == answer


@pytest.mark.parametrize("bad", [r"\hang", r"\kill"])
def test_an_answer_that_breaks_its_checker_loses_only_its_own_reward(monkeypatch, bad):
    monkeypatch.setattr(rewards, "_math_correct", check_that_can_break)
    monkeypatch.setattr(rewards, "VERIFY_LIMIT_S", 1.0, raising=False)
    monkeypatch.setattr(rewards, "_VERIFY_POOL", None)
    references = [rf"\pi^{i}" for i in range(40)]
    answers = [bad if i in (5, 20) else reference for i, reference in enumerate(references)]
    outcome = []

    def call():
        try:
            outcome.append(rewards.math_correct_batch(references, answers))
        except AssertionError as error:
            outcome.append(str(error))

    thread = threading.Thread(target=call, daemon=True)  # a call that waits for ever ends with it
    thread.start()
    thread.join(timeout=15)
    for worker in multiprocessing.active_children():
        worker.kill()
    assert outcome, "40 answers were still not checked after 15 s"
    assert outcome[0] == [i not in (5, 20) for i in range(40)]


def test_workers_that_die_between_two_calls_cost_no_reward(monkeypatch):
    monkeypatch.setattr(rewards, "_VERIFY_POOL", None)
    answers = [rf"\frac{{{i}}}{{7}}" for i in range(1, 7)]
    assert rewards.math_correct_batch(answers, answers) == [True] * 6
    pool = rewards._VERIFY_POOL
    for worker in list(pool._processes.values()):
        worker.kill()
    while not pool._broken:  # until the pool has noticed
        time.sleep(0.01)
    assert rewards.math_correct_batch(answers, answers) == [True] * 6
