"""Logging helpers — wandb wrapper + console formatter.

wandb is optional. If `wandb` isn't installed or `WANDB_MODE=disabled`
in the env, all wandb calls turn into no-ops and training works exactly
the same. The console logger is always available.

Main-process gating is the caller's responsibility — pass
`is_main=True` only on rank 0 in distributed runs.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, is_dataclass
from typing import Any


_WANDB_RUN = None
_WANDB_OK = False


def init_wandb(
    cfg: Any,
    project: str = "vivace",
    run_name: str | None = None,
    group: str | None = None,
    is_main: bool = True,
) -> None:
    """Initialise a wandb run if available + enabled + main process.

    `cfg` may be a dataclass (turned into a dict) or a plain dict.
    `group` clusters runs together in the wandb UI (e.g. seed sweeps).
    """
    global _WANDB_RUN, _WANDB_OK
    if not is_main:
        return
    if os.environ.get("WANDB_MODE", "").lower() == "disabled":
        return
    try:
        import wandb
    except ImportError:
        return

    cfg_dict = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
    _WANDB_RUN = wandb.init(project=project, name=run_name, group=group, config=cfg_dict)
    _WANDB_OK = True


def log_metrics(metrics: dict[str, float], step: int, is_main: bool = True) -> None:
    """Log metrics to wandb (no-op if disabled / not main)."""
    if not is_main or not _WANDB_OK:
        return
    import wandb

    wandb.log(metrics, step=step)


# Eval-result fields that are not charted. Each was a straight line or a second
# copy of another chart on the 1,000-step 7B run of 2026-12-12 (six eval sets):
#   n             the size of the eval set; constant, kept once in the run config
#   n_correct     = accuracy_pct    * n / 100
#   n_format_ok   = format_rate_pct * n / 100
#   n_capped      = cap_rate_pct    * n / 100
#   eval_backend  text; the config already has `eval_use_vllm`
#   label         text; the step and the set name, both already on the chart
# The fields stay in the eval result itself (console table, eval_samples files).
EVAL_FIELDS_NOT_CHARTED = frozenset(
    {"n", "n_correct", "n_format_ok", "n_capped", "eval_backend", "label"}
)


def eval_metrics_for_wandb(env_name: str, metrics: dict[str, Any]) -> dict[str, float]:
    """The fields of one eval result that are charted, keyed `eval/<set>/<field>`."""
    return {
        f"eval/{env_name}/{k}": v
        for k, v in metrics.items()
        if k not in EVAL_FIELDS_NOT_CHARTED
    }


def log_eval_metrics(
    env_name: str, metrics: dict[str, Any], step: int, is_main: bool = True
) -> None:
    """Log one eval set's result at `step` (no-op if disabled / not main).

    The set size goes to the run config as `eval_n_<set>` instead of a chart:
    it shows whether the eval ran on the whole set, and it never changes.
    """
    if not is_main or not _WANDB_OK:
        return
    import wandb

    if "n" in metrics:
        wandb.config.update({f"eval_n_{env_name}": int(metrics["n"])}, allow_val_change=True)
    wandb.log(eval_metrics_for_wandb(env_name, metrics), step=step)


def finish_wandb(is_main: bool = True) -> None:
    """Close the wandb run if active."""
    global _WANDB_OK
    if not is_main or not _WANDB_OK:
        return
    import wandb

    wandb.finish()
    _WANDB_OK = False


class ConsoleLogger:
    """Cheap step-rate console logger.

    Per-step print line:
        [label] Step 0042 | loss=0.123 reward=1.456 kl=0.012 | 1234 tok/s 12.3s/step | 12s
    """

    def __init__(self, label: str, is_main: bool = True):
        self.label = label
        self.is_main = is_main
        self.t0 = time.time()

    # Keys to show in the console. Everything else is logged to wandb/stats only.
    CONSOLE_KEYS = ("loss", "reward", "kl", "clip_frac", "grad_norm", "entropy", "length_mean")

    def log(self, step: int, perf: dict | None = None, **metrics: float) -> None:
        if not self.is_main:
            return
        bits = " ".join(
            f"{k}={v:.4f}" for k, v in metrics.items() if k in self.CONSOLE_KEYS
        )
        elapsed = int(time.time() - self.t0)
        perf_str = ""
        if perf:
            tok_s = perf.get("tokens_per_sec", 0)
            step_t = perf.get("step_time", 0)
            perf_str = f" | {tok_s:.0f} tok/s {step_t:.1f}s/step"
        print(f"  [{self.label}] Step {step:04d} | {bits}{perf_str} | {elapsed}s")
