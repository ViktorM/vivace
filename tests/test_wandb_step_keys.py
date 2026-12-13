"""What a training step sends to wandb.

Measured on the 1,000-step 7B GSPO run of 2026-12-12. Ten chart groups were
removed because each was flat, an extreme of one batch, or a second copy of a
chart that stays:

  reward_dist/max             3.0 on all 1,000 steps
  gspo/seq_ratio_p50          between 0.9990 and 1.0008; seq_ratio_p99 stays
  length/max                  the 2,048 budget on 52 % of the steps; length/cap_rate stays
  kl_to_ref_ema               the 0.95 moving average of `kl`, to the last digit; the chart's own smoothing does it
  reward_dist/min             the lowest of 64 rewards
  sampling/spread_max         the widest of 8 groups, 3.0 on 53 % of the steps; spread_mean stays
  reward_components/format_*  and xmlcount: at their maxima on 61 to 63 % of the steps; format_rate stays
  perf/samples_per_sec        sequences a second; perf/tokens_per_sec stays

These tests pin what is charted for a step and that the ten stay out.
"""

import pytest

from vivace.utils import logging as vlog


def _step(**over):
    """What the trainer holds at the end of a GSPO step with a KL term and adaptive sampling."""
    kw = dict(
        metrics={
            "loss": -0.0005, "reward": 2.25, "clip_frac": 0.0, "grad_norm": 0.02, "entropy": 0.08,
            "format_rate": 0.98, "kl": 0.018, "seq_ratio_p50": 1.0001, "seq_ratio_p99": 1.004,
            "length_mean": 602.0, "length_std": 410.0, "length_max": 2048.0, "length_min": 97.0,
            "reward_std": 1.1, "reward_max": 3.0, "reward_min": 0.0, "advantage_std": 0.9,
        },
        perf={"cap_rate": 0.016, "alive_rate": 0.375, "spread_mean": 0.75, "spread_max": 2.81},
        rollout_time=21.5, train_time=33.1, step_time=58.9, tokens_per_sec=1099.0, lr=4e-5,
        kl_measured=True, adaptive_sampling=True,
        reward_components={"correct": 1.5, "format_strict": 0.49, "format_soft": 0.245, "xmlcount": 0.247},
    )
    kw.update(over)
    metrics, perf = kw.pop("metrics"), kw.pop("perf")
    return vlog.step_metrics_for_wandb(metrics, perf, **kw)


REMOVED = [
    "reward_dist/max", "gspo/seq_ratio_p50", "length/max", "kl_to_ref_ema", "reward_dist/min",
    "sampling/spread_max", "reward_components/format_soft", "reward_components/format_strict",
    "reward_components/xmlcount", "perf/samples_per_sec",
]


def test_a_gspo_step_charts_these_22_keys():
    assert set(_step()) == {
        "loss", "reward", "clip_frac", "grad_norm", "entropy", "format_rate", "kl",
        "gspo/seq_ratio_p99",
        "length/mean", "length/std", "length/min", "length/cap_rate",
        "reward_dist/std", "reward_dist/advantage_std",
        "reward_components/correct",
        "sampling/alive_rate", "sampling/spread_mean",
        "perf/rollout_time", "perf/train_time", "perf/step_time", "perf/tokens_per_sec", "perf/lr",
    }


@pytest.mark.parametrize("key", REMOVED)
def test_a_removed_chart_stays_removed(key):
    assert key not in _step()


def test_values_reach_the_chart_unchanged():
    charted = _step()
    assert charted["reward"] == 2.25 and charted["kl"] == 0.018
    assert charted["gspo/seq_ratio_p99"] == 1.004
    assert charted["length/min"] == 97.0 and charted["length/cap_rate"] == 0.016
    assert charted["reward_dist/advantage_std"] == 0.9
    assert charted["sampling/alive_rate"] == 0.375 and charted["sampling/spread_mean"] == 0.75
    assert charted["perf/step_time"] == 58.9 and charted["perf/tokens_per_sec"] == 1099.0
    assert charted["perf/lr"] == 4e-5


def test_kl_is_charted_only_when_it_was_measured():
    # With kl_coef 0 no reference forward runs; a flat 0 would read as "no drift".
    assert "kl" not in _step(kl_measured=False)


def test_no_gspo_chart_for_a_loss_without_sequence_ratios():
    m = {k: v for k, v in {
        "loss": 0.1, "reward": 1.0, "clip_frac": 0.2, "grad_norm": 0.5, "entropy": 0.3, "format_rate": 0.9,
        "kl": 0.01, "length_mean": 300.0, "length_std": 100.0, "length_max": 768.0, "length_min": 40.0,
        "reward_std": 1.0, "reward_max": 3.0, "reward_min": 0.0, "advantage_std": 1.0}.items()}
    assert not [k for k in _step(metrics=m) if k.startswith("gspo/")]


def test_no_sampling_charts_without_adaptive_sampling():
    assert not [k for k in _step(adaptive_sampling=False) if k.startswith("sampling/")]


def test_every_other_reward_component_is_charted():
    charted = _step(reward_components={"correct": 1.2, "int": 0.2, "format_soft": 0.25})
    assert charted["reward_components/correct"] == 1.2 and charted["reward_components/int"] == 0.2
    assert "reward_components/format_soft" not in charted


def test_an_env_without_a_reward_breakdown_charts_no_components():
    assert not [k for k in _step(reward_components=None) if k.startswith("reward_components/")]
    assert not [k for k in _step(reward_components={}) if k.startswith("reward_components/")]


def test_every_charted_step_value_is_a_number():
    assert all(isinstance(v, (int, float)) for v in _step().values())
