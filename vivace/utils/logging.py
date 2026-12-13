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
from typing import Any, Iterable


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


# Eval-result fields that are not charted. Each was a straight line, a second
# copy of another chart, or a mix of two charts on the 1,000-step 7B run of
# 2026-12-12 (six eval sets, eleven evals):
#   n                 the size of the eval set; constant, kept once in the run config
#   n_correct         = accuracy_pct    * n / 100
#   n_format_ok       = format_rate_pct * n / 100
#   n_capped          = cap_rate_pct    * n / 100
#   eval_backend      text; the config already has `eval_use_vllm`
#   label             text; the step and the set name, both already on the chart
#   avg_length_chars  follows avg_length_tokens (2.6 to 3.3 characters a token)
#   avg_reward        correctness plus the format terms; accuracy_pct and
#                     format_rate_pct chart the two apart
#   eval_time_s       charted once for the round, see `log_eval_time_total`
# The fields stay in the eval result itself (console table, eval_samples files).
EVAL_FIELDS_NOT_CHARTED = frozenset({
    "n", "n_correct", "n_format_ok", "n_capped", "eval_backend", "label",
    "avg_length_chars", "avg_reward", "eval_time_s",
})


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


def log_eval_time_total(
    per_set: Iterable[dict[str, Any]], step: int, is_main: bool = True
) -> None:
    """Chart the time of one eval round, all sets together, as `eval/eval_time_s`."""
    log_metrics({"eval/eval_time_s": sum(m.get("eval_time_s", 0.0) for m in per_set)}, step, is_main)


# Reward components that are not charted: on the 1,000-step 7B run the three
# format terms sat at their maxima on 61 to 63 % of the steps, and `format_rate`
# already charts whether responses keep the format.
REWARD_COMPONENTS_NOT_CHARTED = frozenset({"format_soft", "format_strict", "xmlcount"})


def step_metrics_for_wandb(
    metrics: dict[str, float],
    perf: dict[str, float],
    *,
    rollout_time: float,
    train_time: float,
    step_time: float,
    tokens_per_sec: float,
    lr: float,
    kl_measured: bool,
    adaptive_sampling: bool,
    reward_components: dict[str, float] | None = None,
) -> dict[str, float]:
    """Everything one training step charts, keyed as it appears in wandb.

    `metrics` is the loss function's result, `perf` the step's rollout stats.
    Left out because each was flat, an extreme of one batch, or a copy of a
    chart that stays (1,000-step 7B GSPO run of 2026-12-12): reward_dist/max
    and /min, gspo/seq_ratio_p50, length/max, sampling/spread_max,
    perf/samples_per_sec, a moving average of `kl`, and the format terms in
    `REWARD_COMPONENTS_NOT_CHARTED`.
    """
    out = {
        "loss": metrics["loss"],
        "reward": metrics["reward"],
        "clip_frac": metrics["clip_frac"],
        "grad_norm": metrics["grad_norm"],
        "entropy": metrics["entropy"],
        "format_rate": metrics["format_rate"],
    }
    # KL is only MEASURED when a ref forward runs (kl_coef != 0). Omit it
    # otherwise: a flat 0 on a dashboard reads as "no drift" when it means
    # "not measured".
    if kl_measured:
        out["kl"] = metrics["kl"]
    # GSPO sequence ratio, upper tail (only present for loss_type=gspo)
    if "seq_ratio_p99" in metrics:
        out["gspo/seq_ratio_p99"] = metrics["seq_ratio_p99"]
    out["length/mean"] = metrics["length_mean"]
    out["length/std"] = metrics["length_std"]
    out["length/min"] = metrics["length_min"]
    out["length/cap_rate"] = perf["cap_rate"]
    out["reward_dist/std"] = metrics["reward_std"]
    out["reward_dist/advantage_std"] = metrics["advantage_std"]
    # Per-component reward means (none for envs without a breakdown)
    for name, v in (reward_components or {}).items():
        if name not in REWARD_COMPONENTS_NOT_CHARTED:
            out[f"reward_components/{name}"] = v
    if adaptive_sampling:
        out["sampling/alive_rate"] = perf["alive_rate"]
        out["sampling/spread_mean"] = perf["spread_mean"]
    out["perf/rollout_time"] = rollout_time
    out["perf/train_time"] = train_time
    out["perf/step_time"] = step_time
    out["perf/tokens_per_sec"] = tokens_per_sec
    out["perf/lr"] = lr
    return out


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
