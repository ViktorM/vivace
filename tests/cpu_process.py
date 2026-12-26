"""Starts a script on the CPU, in one process or in several at once, and waits for its end."""

import os
import signal
import subprocess
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The package beside these tests, whatever is installed and wherever pytest was started.
PYTHONPATH = os.pathsep.join(p for p in (REPO, os.environ.get("PYTHONPATH")) if p)
FROM_THE_SHELL = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "WANDB_MODE")  # not wanted in the children


def run_on_cpu(command, folder, n_processes=1, seconds=180, **more_env):
    """Runs `python <command>`. With several processes, each one gets its rank as torchrun gives it.

    If a process fails or takes too long, the assertion shows the last lines of all of them.
    The limit is generous: a run needs 8 seconds, and up to 45 on a very busy machine.
    """
    env = {k: v for k, v in os.environ.items() if k not in FROM_THE_SHELL}
    env.update(
        PYTHONPATH=PYTHONPATH,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        GLOO_SOCKET_IFNAME="lo",
        **more_env,
    )
    logs = [os.path.join(folder, f"errors{rank}.txt") for rank in range(n_processes)]
    processes = []
    for rank, log in enumerate(logs):
        if n_processes > 1:
            env.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(n_processes))
        with open(log, "w") as f:
            processes.append(
                subprocess.Popen(
                    [sys.executable, *command],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=f,
                    start_new_session=True,  # so that it can be stopped with its own children
                )
            )
    errors = ""
    try:
        for process in processes:
            process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:  # it is stopped below, and then the assertion fails
        errors = f"\nstopped, because it had not ended after {seconds} seconds"
    finally:
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # the usual case: everything has ended by itself
            process.wait()
    for rank, log in enumerate(logs):
        with open(log) as f:
            errors += f"\n---- process {rank}, exit code {processes[rank].returncode}:\n"
            errors += f.read()[-3000:]
    assert all(process.returncode == 0 for process in processes), errors


def ctrl_c(run):
    """In a terminal it reaches the run and all its processes."""
    os.killpg(run.pid, signal.SIGINT)


def killed(run):
    """`kill -9`, or Linux when the memory runs out: only the run itself."""
    run.kill()


def terminated(run):
    """A plain `kill`. Python ends at once, as after `kill -9`."""
    run.terminate()


def errors_until_all_have_ended(program, stop=None):
    """Starts a run with processes of its own and stops it. Fails when one of them is still there.

    The program is a text, or a list with a file and its arguments. It prints "ready" when it can
    be stopped. Without `stop` it stops itself.
    """
    run = subprocess.Popen(
        [sys.executable, *(["-c", program] if isinstance(program, str) else program)],
        cwd=REPO,
        env=os.environ | {"PYTHONPATH": PYTHONPATH},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # a group of its own, as in a terminal
    )
    try:
        assert run.stdout.readline() == "ready\n", run.communicate(timeout=15)[1]
        if stop:
            time.sleep(0.5)
            stop(run)
        # All of them hold the same pipes, so this returns when the last one has ended.
        return run.communicate(timeout=15)[1]
    except subprocess.TimeoutExpired:
        pytest.fail("a process of the run is still there after 15 s")
    finally:
        try:
            os.killpg(run.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # the usual case: everything has ended by itself
