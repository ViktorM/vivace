"""Specification of vivace.algos.pbt: who copies whom (choose_source) and how settings
are perturbed (perturb). Viktor writes both; PBTConfig and its validation are finished.

Every member answers the same N scoring problems. A result is 1.0 (right) or 0.0
(wrong) per problem, in the same order for every member; a member's score is the mean.
"""
import random

import numpy as np
import pytest

from vivace.algos.pbt import (
    NOT_REPORTED,
    NOT_WORST,
    SELF_MUTATION,
    TOO_FEW_REPORTED,
    TRANSFER,
    PBTConfig,
    choose_source,
    perturb,
    validate_pbt_config,
)

N = 100


def solved(*ranges):
    """Results of a member that solves the problems in the given [first, end) ranges."""
    r = np.zeros(N)
    for first, end in ranges:
        r[first:end] = 1.0
    return r


#                         score
A = solved((0, 60))     # 0.60
B = solved((0, 55))     # 0.55
C = solved((0, 50))     # 0.50
D = solved((0, 40))     # 0.40
POP = {0: A, 1: B, 2: C, 3: D}

# one member may be replaced, one member is the donor: no chance in who is drawn
ONE_BEST = PBTConfig(num_members=4, replace_fraction_worst=0.25, replace_fraction_best=0.25)


def rng(seed=0):
    return random.Random(seed)


# --------------------------------------------------------------------------- choose_source


def test_a_member_outside_the_worst_group_keeps_training():
    for member in (0, 1, 2):
        assert choose_source(member, POP, ONE_BEST, rng()) == (None, NOT_WORST)


def test_the_worst_member_copies_the_best_when_the_lead_is_clear():
    # D trails A by 0.20; they differ on 20 problems, se = 0.040: a lead of 5 se
    assert choose_source(3, POP, ONE_BEST, rng()) == (0, TRANSFER)


def test_the_worst_group_is_rounded_up():
    cfg = PBTConfig(num_members=4, replace_fraction_worst=0.3, replace_fraction_best=0.25)   # ceil(1.2) = 2
    assert choose_source(2, POP, cfg, rng()) == (0, TRANSFER)      # C trails A by 0.10 = 3.3 se
    assert choose_source(1, POP, cfg, rng()) == (None, NOT_WORST)


def test_the_donor_is_drawn_from_the_best_group_only():
    cfg = PBTConfig(num_members=4, replace_fraction_worst=0.25, replace_fraction_best=0.5)   # A and B
    donors = [choose_source(3, POP, cfg, rng(seed)) for seed in range(200)]
    assert {outcome for _, outcome in donors} == {TRANSFER}        # D trails B by 0.15 = 4.2 se
    assert {donor for donor, _ in donors} == {0, 1}


def test_the_same_seed_draws_the_same_donor():
    cfg = PBTConfig(num_members=4, replace_fraction_worst=0.25, replace_fraction_best=0.5)
    for seed in range(20):
        assert choose_source(3, POP, cfg, rng(seed)) == choose_source(3, POP, cfg, rng(seed))


def lead_of_four_points(member):
    """Donor 0.54, two members between, `member` 0.50 last."""
    return {0: solved((0, 54)), 1: solved((0, 53)), 2: solved((0, 52)), 3: member}


def test_a_small_lead_copies_when_the_two_members_agree_on_the_other_problems():
    # the member solves a subset of what the donor solves: they differ on 4 problems,
    # se = 0.0197, and the lead of 0.04 is 2.03 se
    pop = lead_of_four_points(solved((0, 50)))
    assert choose_source(3, pop, ONE_BEST, rng()) == (0, TRANSFER)                 # default: 2.0 se


def test_the_same_lead_does_not_copy_when_they_disagree_on_many_problems():
    # same scores, 0.54 and 0.50, but 20 problems only the donor solves and 16 only
    # the member solves: se = 0.060, and the lead of 0.04 is 0.66 se
    pop = lead_of_four_points(solved((20, 70)))
    assert choose_source(3, pop, ONE_BEST, rng()) == (3, SELF_MUTATION)


def test_the_standard_error_threshold_is_a_setting():
    pop = lead_of_four_points(solved((0, 50)))                                     # lead = 2.03 se
    strict = PBTConfig(num_members=4, replace_fraction_worst=0.25, replace_fraction_best=0.25,
                       replace_threshold_se=2.5)
    assert choose_source(3, pop, strict, rng()) == (3, SELF_MUTATION)
    disagreeing = lead_of_four_points(solved((20, 70)))                            # lead = 0.66 se
    loose = PBTConfig(num_members=4, replace_fraction_worst=0.25, replace_fraction_best=0.25,
                      replace_threshold_se=0.5)
    assert choose_source(3, disagreeing, loose, rng()) == (0, TRANSFER)


def test_a_copy_also_needs_the_absolute_lead():
    pop = lead_of_four_points(solved((0, 50)))                                     # lead = 0.04
    above = PBTConfig(num_members=4, replace_fraction_worst=0.25, replace_fraction_best=0.25,
                      replace_threshold_absolute=0.05)
    below = PBTConfig(num_members=4, replace_fraction_worst=0.25, replace_fraction_best=0.25,
                      replace_threshold_absolute=0.03)
    assert choose_source(3, pop, above, rng()) == (3, SELF_MUTATION)
    assert choose_source(3, pop, below, rng()) == (0, TRANSFER)


def test_equal_members_rank_by_index_and_the_last_one_perturbs_its_own_settings():
    pop = {0: C.copy(), 1: C.copy(), 2: C.copy(), 3: C.copy()}
    assert choose_source(0, pop, ONE_BEST, rng()) == (None, NOT_WORST)
    assert choose_source(3, pop, ONE_BEST, rng()) == (3, SELF_MUTATION)            # lead 0 is not above 0


def test_a_member_without_results_keeps_training():
    pop = {0: A, 1: B, 2: None, 3: D}
    assert choose_source(2, pop, ONE_BEST, rng()) == (None, NOT_REPORTED)


def test_members_without_results_are_not_ranked():
    assert choose_source(3, {0: A, 1: B, 2: None, 3: D}, ONE_BEST, rng()) == (0, TRANSFER)
    # C is the worst of those that reported
    assert choose_source(2, {0: A, 1: B, 2: C, 3: None}, ONE_BEST, rng()) == (0, TRANSFER)
    assert choose_source(1, {0: A, 1: B, 2: C, 3: None}, ONE_BEST, rng()) == (None, NOT_WORST)


def test_too_few_reported_members_keep_training():
    # 4 members: more than max(2, 4 // 2) = 2 must have reported
    assert choose_source(3, {0: A, 1: None, 2: None, 3: D}, ONE_BEST, rng()) == (None, TOO_FEW_REPORTED)
    # 8 members: more than 4
    cfg = PBTConfig(num_members=8)
    four = {0: A, 1: B, 2: C, 3: D, 4: None, 5: None, 6: None, 7: None}
    assert choose_source(3, four, cfg, rng()) == (None, TOO_FEW_REPORTED)
    five = {**four, 4: solved((0, 45))}
    assert choose_source(3, five, cfg, rng())[1] == TRANSFER


def test_results_of_different_length_are_refused():
    with pytest.raises(ValueError):
        choose_source(3, {0: A, 1: B, 2: C, 3: D[:50]}, ONE_BEST, rng())


# --------------------------------------------------------------------------- perturb

SETTINGS = {"lr": 4e-5, "kl_coef": 0.01, "group_size": 8}
WIDE = {"lr": (1e-7, 1e-2), "kl_coef": (1e-5, 1.0)}


def factor(new, old):
    return new / old if new > old else old / new


def test_rate_zero_changes_nothing():
    cfg = PBTConfig(mutation=WIDE, mutation_rate=0.0)
    out = perturb(SETTINGS, cfg, rng())
    assert out == SETTINGS
    assert out is not SETTINGS


def test_rate_one_changes_every_listed_setting_by_a_factor_from_the_range():
    cfg = PBTConfig(mutation=WIDE, mutation_rate=1.0, change_range=(1.1, 1.5))
    for seed in range(50):
        out = perturb(SETTINGS, cfg, rng(seed))
        for name in WIDE:
            assert 1.1 - 1e-9 <= factor(out[name], SETTINGS[name]) <= 1.5 + 1e-9
        assert out["group_size"] == 8                      # not listed: untouched
        assert set(out) == set(SETTINGS)


def test_changes_go_up_and_down():
    cfg = PBTConfig(mutation=WIDE, mutation_rate=1.0)
    lrs = [perturb(SETTINGS, cfg, rng(seed))["lr"] for seed in range(100)]
    assert any(lr > SETTINGS["lr"] for lr in lrs)
    assert any(lr < SETTINGS["lr"] for lr in lrs)


def test_each_setting_gets_its_own_draw():
    cfg = PBTConfig(mutation=WIDE, mutation_rate=0.5)
    outs = [perturb(SETTINGS, cfg, rng(seed)) for seed in range(400)]
    changed_lr = [o["lr"] != SETTINGS["lr"] for o in outs]
    changed_kl = [o["kl_coef"] != SETTINGS["kl_coef"] for o in outs]
    assert 0.4 <= sum(changed_lr) / 400 <= 0.6
    assert any(a and not b for a, b in zip(changed_lr, changed_kl))
    assert any(b and not a for a, b in zip(changed_lr, changed_kl))


def test_the_result_stays_inside_the_bounds():
    # 4e-5 times at least 1.4 is above 5e-5, divided by at least 1.4 is below 3e-5
    cfg = PBTConfig(mutation={"lr": (3e-5, 5e-5)}, mutation_rate=1.0, change_range=(1.4, 1.5))
    lrs = {perturb(SETTINGS, cfg, rng(seed))["lr"] for seed in range(50)}
    assert lrs == {3e-5, 5e-5}


def test_the_input_is_not_modified():
    settings = dict(SETTINGS)
    perturb(settings, PBTConfig(mutation=WIDE, mutation_rate=1.0), rng())
    assert settings == SETTINGS


def test_the_same_seed_gives_the_same_settings():
    cfg = PBTConfig(mutation=WIDE, mutation_rate=0.5)
    for seed in range(20):
        assert perturb(SETTINGS, cfg, rng(seed)) == perturb(SETTINGS, cfg, rng(seed))


def test_a_listed_setting_missing_from_the_input_is_refused():
    cfg = PBTConfig(mutation={"temperature": (0.3, 1.2)}, mutation_rate=1.0)
    with pytest.raises(ValueError, match="temperature"):
        perturb(SETTINGS, cfg, rng())


# --------------------------------------------------------------------------- settings (finished)


def test_the_default_settings_are_valid():
    validate_pbt_config(PBTConfig())
    validate_pbt_config(PBTConfig(num_members=8, mutation=WIDE))


@pytest.mark.parametrize("field, value", [
    ("num_members", 1),
    ("interval", 0),
    ("replace_fraction_worst", 0.0),
    ("replace_fraction_worst", 1.5),
    ("replace_fraction_best", 0.0),
    ("replace_threshold_se", -1.0),
    ("replace_threshold_absolute", -0.1),
    ("mutation_rate", 1.5),
    ("change_range", (1.0, 1.5)),      # a factor of 1 changes nothing
    ("change_range", (1.5, 1.1)),
])
def test_a_bad_setting_is_refused_by_name(field, value):
    with pytest.raises(ValueError, match=field):
        validate_pbt_config(PBTConfig(**{field: value}))


def test_worst_and_best_groups_may_not_overlap():
    with pytest.raises(ValueError, match="both groups"):
        validate_pbt_config(PBTConfig(num_members=4, replace_fraction_worst=0.5, replace_fraction_best=0.75))


@pytest.mark.parametrize("bounds", [(0.0, 1.0), (-1.0, 1.0), (2.0, 1.0)])
def test_mutation_bounds_must_be_positive_and_ordered(bounds):
    with pytest.raises(ValueError, match="lr"):
        validate_pbt_config(PBTConfig(mutation={"lr": bounds}))
