"""The end of a run's other processes: those that check answers, and vLLM's."""

from __future__ import annotations

import ctypes
import signal
import sys


def end_with_the_run() -> None:
    """Such a process calls this itself. Linux then ends it with the run, also when that is killed.

    To be exact: with the thread that started it, and in vivace that is always the main thread.
    """
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 1 is PR_SET_PDEATHSIG
