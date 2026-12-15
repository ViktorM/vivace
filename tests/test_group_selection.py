"""What vivace.algos.group_selection.select_groups must return (adaptive sampling).

Two words used in the test names:

spread   the highest minus the lowest reward among the G answers to one problem
         (a "prompt" in the code).
dead     a problem with spread 0. Every answer got the same reward, so every
         advantage is 0 and training on the problem teaches nothing.

SPREAD below holds eight sampled problems. With scope_size=2 they compete in pairs.
"""
import pytest
import torch

from vivace.algos.group_selection import select_groups
from vivace.algos.types import RLConfig, validate_rl_config

#                       pair 0      pair 1      pair 2      pair 3
SPREAD = torch.tensor([0.0, 3.0,   2.0, 1.0,   0.0, 0.0,   1.0, 2.5])


def test_micro_batch_scope_keeps_the_wider_prompt_of_each_pair():
    assert select_groups(SPREAD, keep_per_scope=1, scope_size=2) == [1, 2, 4, 7]


def test_micro_batch_scope_trains_a_dead_prompt_when_its_whole_pair_is_dead():
    kept = select_groups(SPREAD, keep_per_scope=1, scope_size=2)
    assert SPREAD[kept[2]] == 0.0          # pair 2 had nothing better to offer
    assert 3 not in kept                   # while prompt 3 (spread 1.0) lost its pair and is dropped


def test_step_scope_keeps_the_widest_spreads_of_everything_sampled():
    assert select_groups(SPREAD, keep_per_scope=4, scope_size=8) == [1, 2, 3, 7]


def test_step_scope_trains_no_dead_prompt_while_a_live_one_was_dropped():
    spread = torch.tensor([1.0, 1.5,   0.0, 0.0,   2.0, 0.5,   0.0, 0.0])
    assert select_groups(spread, keep_per_scope=1, scope_size=2) == [1, 2, 4, 6]   # two dead prompts trained on
    assert select_groups(spread, keep_per_scope=4, scope_size=8) == [0, 1, 4, 5]   # none


def test_equal_spreads_go_to_the_prompt_sampled_first():
    assert select_groups(torch.tensor([1.0, 1.0, 1.0, 1.0]), keep_per_scope=2, scope_size=4) == [0, 1]
    assert select_groups(torch.tensor([0.0, 0.0, 0.0, 0.0]), keep_per_scope=1, scope_size=2) == [0, 2]


def test_too_few_live_prompts_still_fill_every_slot():
    spread = torch.tensor([0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    assert select_groups(spread, keep_per_scope=3, scope_size=6) == [0, 1, 2]


def test_keeping_a_whole_scope_keeps_every_prompt_in_sampling_order():
    assert select_groups(torch.tensor([0.5, 2.0, 0.0, 1.0]), keep_per_scope=2, scope_size=2) == [0, 1, 2, 3]


def test_several_prompts_per_micro_batch():
    spread = torch.tensor([0.0, 3.0, 1.0, 2.0,   0.2, 0.1, 0.4, 0.3])   # batch_size 2, oversample 2.0
    assert select_groups(spread, keep_per_scope=2, scope_size=4) == [1, 3, 6, 7]
    assert select_groups(spread, keep_per_scope=4, scope_size=8) == [1, 2, 3, 6]


def test_returns_plain_ints_and_leaves_the_spread_untouched():
    spread = SPREAD.clone()
    kept = select_groups(spread, keep_per_scope=4, scope_size=8)
    assert all(type(k) is int for k in kept) and kept == sorted(kept)
    assert torch.equal(spread, SPREAD)


@pytest.mark.parametrize("keep, scope", [(1, 3), (0, 2), (3, 2)])
def test_rejects_scopes_that_do_not_fit(keep, scope):
    with pytest.raises(ValueError):
        select_groups(SPREAD, keep_per_scope=keep, scope_size=scope)


def test_selection_scope_is_a_validated_setting_that_defaults_to_today():
    assert RLConfig().selection_scope == "micro_batch"
    validate_rl_config(RLConfig(selection_scope="step"))
    with pytest.raises(ValueError, match="selection_scope"):
        validate_rl_config(RLConfig(selection_scope="pooled"))


def test_selection_scope_can_be_set_from_the_command_line():
    from vivace.scripts.train import _apply_set_overrides, build_trainer_config, load_config
    d = load_config("vivace/configs/gsm8k/dapo_0.5b_colo.yaml")
    _apply_set_overrides(d, ["rl.selection_scope=step"])
    assert build_trainer_config(d).rl.selection_scope == "step"
