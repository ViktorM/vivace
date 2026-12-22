"""An answer that breaks its checker loses its own reward and nothing else.

The LaTeX answers of a step are compared in a few worker processes. A worker can hang, or be killed
because the comparison takes too much memory. Neither may stop the run, and no such answer may be
compared inside the trainer itself. And when the run is stopped, its workers end with it.
"""

import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time

# A new worker is a copy of this process. With the library loaded here it is ready at once.
# Otherwise it loads it first, and on a busy machine that takes longer than the test waits.
import math_verify  # noqa: F401
import pytest

import vivace.rewards as rewards
from tests.cpu_process import REPO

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


A_RUN = r"""
import os, signal, time
from concurrent.futures import ProcessPoolExecutor
import math_verify                      # the workers are copies: they need not load it again
import vivace.rewards as rewards

def compare_for_long(reference, answer):
    time.sleep(1000)

HALF = r"\frac{1}{2}"
signal.signal(signal.SIGINT, signal.default_int_handler)    # a shell can switch Ctrl-C off
rewards.warm_verify_pool()
print("ready", flush=True)
"""
TRAINS = "time.sleep(1000)"
CHECKS = """
rewards._math_correct = compare_for_long
rewards.math_correct_batch([HALF] * 20, [HALF] * 20)
"""


STOPS_WHILE_THEY_START = """
start_one = ProcessPoolExecutor._spawn_process

def start_and_stop(pool):
    start_one(pool)
    if len(pool._processes) == 3:
        time.sleep(0.2)                 # now this worker ignores Ctrl-C, as it should
        os.killpg(0, signal.SIGINT)

ProcessPoolExecutor._spawn_process = start_and_stop
rewards._VERIFY_POOL = None
rewards.warm_verify_pool()
"""


def ctrl_c(run):
    """In a terminal it reaches the run and its workers."""
    os.killpg(run.pid, signal.SIGINT)


def killed(run):
    """`kill -9`, or Linux when the memory runs out: only the run itself."""
    run.kill()


def errors_until_all_have_ended(doing, stop=None):
    """Start a run with workers of its own and stop it. Fails when one of them is still there."""
    run = subprocess.Popen(
        [sys.executable, "-c", A_RUN + doing],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # a group of its own, as in a terminal
    )
    try:
        assert run.stdout.readline() == "ready\n"
        if stop:
            time.sleep(0.5)
            stop(run)
        # The workers hold the same pipes, so this returns when the last of them has ended.
        return run.communicate(timeout=15)[1]
    except subprocess.TimeoutExpired:
        pytest.fail("a process of the run is still there after 15 s")
    finally:
        try:
            os.killpg(run.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # the usual case: everything has ended by itself


@pytest.mark.parametrize("doing", [TRAINS, CHECKS], ids=["trains", "checks"])
@pytest.mark.parametrize("stop", [ctrl_c, killed])
def test_the_workers_end_with_the_run(doing, stop):
    errors = errors_until_all_have_ended(doing, stop)
    assert errors.count("Traceback") <= 1, f"the workers print errors too:\n{errors}"


def test_ctrl_c_while_the_workers_start_ends_the_run():
    """At its end Python waits for every process that has started, and these wait for work."""
    assert "KeyboardInterrupt" in errors_until_all_have_ended(STOPS_WHILE_THEY_START)
