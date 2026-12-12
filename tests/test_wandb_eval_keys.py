"""What an eval result sends to wandb.

Measured on the 1,000-step 7B run of 2026-12-12: of the 13 fields an eval
result carries, six never change a chart. The set size is constant, the three
counts repeat the percentages (count = pct * n / 100), and the two text fields
repeat the config and the step. These tests pin that only the other seven are
charted and that the set size is kept once, in the run config.
"""

import sys
import types

import pytest

from vivace.utils import logging as vlog


def _eval_result() -> dict:
    """The fields Trainer._run_eval returns for one eval set."""
    return {
        "n": 500, "accuracy_pct": 71.8, "format_rate_pct": 92.4, "cap_rate_pct": 8.2,
        "avg_reward": 2.31, "avg_length_tokens": 540.2, "avg_length_chars": 1422.0,
        "n_correct": 359, "n_format_ok": 462, "n_capped": 41,
        "eval_time_s": 40.7, "eval_backend": "vllm", "label": "step_0100_math500",
    }


def test_eval_charts_are_the_seven_fields_that_vary():
    charted = vlog.eval_metrics_for_wandb("math500", _eval_result())
    assert set(charted) == {
        "eval/math500/accuracy_pct", "eval/math500/format_rate_pct", "eval/math500/cap_rate_pct",
        "eval/math500/avg_reward", "eval/math500/avg_length_tokens", "eval/math500/avg_length_chars",
        "eval/math500/eval_time_s",
    }
    assert charted["eval/math500/accuracy_pct"] == 71.8


def test_every_charted_eval_field_is_a_number():
    charted = vlog.eval_metrics_for_wandb("aime24", _eval_result())
    assert all(isinstance(v, (int, float)) for v in charted.values())


def test_the_dropped_counts_are_recoverable_from_what_is_charted():
    m = _eval_result()
    charted = vlog.eval_metrics_for_wandb("math500", m)
    assert round(charted["eval/math500/accuracy_pct"] * m["n"] / 100) == m["n_correct"]
    assert round(charted["eval/math500/format_rate_pct"] * m["n"] / 100) == m["n_format_ok"]
    assert round(charted["eval/math500/cap_rate_pct"] * m["n"] / 100) == m["n_capped"]


class _FakeWandb(types.ModuleType):
    def __init__(self):
        super().__init__("wandb")
        self.logged, self.config_updates = [], []
        self.config = types.SimpleNamespace(update=self._update)

    def _update(self, d, allow_val_change=False):
        self.config_updates.append((dict(d), allow_val_change))

    def log(self, metrics, step=None):
        self.logged.append((dict(metrics), step))


@pytest.fixture
def fake_wandb(monkeypatch):
    fake = _FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setattr(vlog, "_WANDB_OK", True)
    return fake


def test_log_eval_metrics_charts_seven_fields_at_the_step(fake_wandb):
    vlog.log_eval_metrics("math500", _eval_result(), step=100)
    (metrics, step), = fake_wandb.logged
    assert step == 100
    assert len(metrics) == 7 and "eval/math500/n" not in metrics


def test_log_eval_metrics_keeps_the_set_size_in_the_run_config(fake_wandb):
    vlog.log_eval_metrics("math500", _eval_result(), step=0)
    vlog.log_eval_metrics("math500", _eval_result(), step=100)
    assert fake_wandb.config_updates == [({"eval_n_math500": 500}, True)] * 2


def test_log_eval_metrics_is_silent_off_the_main_rank(fake_wandb):
    vlog.log_eval_metrics("math500", _eval_result(), step=0, is_main=False)
    assert fake_wandb.logged == [] and fake_wandb.config_updates == []


def test_log_eval_metrics_is_silent_when_wandb_is_off(monkeypatch):
    monkeypatch.setattr(vlog, "_WANDB_OK", False)
    vlog.log_eval_metrics("math500", _eval_result(), step=0)   # must not import or call wandb
