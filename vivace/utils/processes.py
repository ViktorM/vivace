"""The end of a run's processes: those that check answers, vLLM's, and the trainers of torchrun."""

from __future__ import annotations

import ctypes
import multiprocessing
import signal
import sys


def end_with_the_run() -> None:
    """Such a process calls this itself. Linux then ends it with the run, also when that is killed.

    To be exact: with the thread that started it. In vivace and in torchrun that is the main thread.
    """
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 1 is PR_SET_PDEATHSIG


def end_vllm_with_the_run() -> None:
    """For the top of a start script. It does something in vLLM's processes only, not in the run.

    Python reads the start script first in each of these processes, and vLLM loads after that. So
    vLLM ends with the run also when the run is killed while vLLM still starts.
    """
    # The names that vLLM gives its processes.
    if multiprocessing.current_process().name.startswith(("EngineCore", "VllmWorker")):
        end_with_the_run()
