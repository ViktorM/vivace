"""Population-based training (PBT): which member copies which, and how settings change.

Background
----------
Several copies of the training run at the same time. They are called members. All
train on the same task, each with its own settings (for example its own learning
rate). Every `interval` steps each member answers the scoring problems, which are
the same for every member. Then it asks `choose_source` what to do next:

- go on training,
- start again from the weights of a better member, or
- keep its own weights and change its settings a little (`perturb`).

The rule
--------
It is the rule of DexPBT (`select_dexpbt` in rl_games), with one change.

DexPBT: only the worst members may copy, they copy from a member drawn from the best
ones, and only when that member's lead is large enough. "Large enough" is a fraction
of the spread of all members' scores. With four members that spread is computed from
four numbers, which is too few to trust.

Here: every member answers the same problems, so two members can be compared problem
by problem. The lead of one over the other then has a standard error, the standard
error of the per-problem differences. A copy needs the lead to be larger than
`replace_threshold_se` of these standard errors.

Viktor writes `choose_source` and `perturb`. tests/test_pbt_exchange.py says exactly
what they must return. `PBTConfig` and `validate_pbt_config` are finished.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

# What `choose_source` reports next to the member to restart from.
NOT_REPORTED = "not_reported"            # this member has no results yet: keep training
TOO_FEW_REPORTED = "too_few_reported"    # not enough members to rank against: keep training
NOT_WORST = "not_worst"                  # not in the worst group: keep training
TRANSFER = "transfer"                    # restart from the returned member's weights
SELF_MUTATION = "self_mutation"          # lead too small: own weights, perturbed settings


@dataclass
class PBTConfig:
    num_members: int = 4

    interval: int = 25
    """Training steps between two exchanges."""

    replace_fraction_worst: float = 0.125
    """Share of the population (rounded up) that may be replaced: the members ranked
    last among those that reported. 1 of 4, 1 of 8, 2 of 16."""

    replace_fraction_best: float = 0.3
    """Share of the population (rounded up) a donor is drawn from. 2 of 4, 3 of 8."""

    replace_threshold_se: float = 2.0
    """A copy needs the donor's lead to be larger than this many standard errors of the
    per-problem differences between donor and member. Why 2.0: among four members of
    equal strength the best still leads the worst by 1.5 standard errors on average,
    by luck alone. Such a lucky lead is above 2.0 about one time in five, and above
    2.6 about one time in twenty."""

    replace_threshold_absolute: float = 0.0
    """A copy also needs a lead above this, in score units (share of problems solved)."""

    mutation: dict[str, tuple[float, float]] = field(default_factory=dict)
    """The settings `perturb` may change: name → (lowest, highest) value allowed."""

    mutation_rate: float = 0.25
    """Chance that `perturb` changes each listed setting."""

    change_range: tuple[float, float] = (1.1, 1.5)
    """A changed setting is multiplied or divided by a factor drawn from this range."""


def validate_pbt_config(cfg: PBTConfig) -> None:
    """Raise ValueError, naming the setting, for a population that cannot work."""

    def require(ok: bool, name: str, rule: str) -> None:
        if not ok:
            raise ValueError(f"pbt.{name} = {getattr(cfg, name)!r}: must be {rule}")

    require(cfg.num_members >= 2, "num_members", ">= 2")
    require(cfg.interval >= 1, "interval", ">= 1")
    for name in ("replace_fraction_worst", "replace_fraction_best"):
        require(0.0 < getattr(cfg, name) <= 1.0, name, "in (0, 1]")
    for name in ("replace_threshold_se", "replace_threshold_absolute"):
        require(getattr(cfg, name) >= 0.0, name, ">= 0")
    require(0.0 <= cfg.mutation_rate <= 1.0, "mutation_rate", "in [0, 1]")

    low, high = cfg.change_range
    require(1.0 < low <= high, "change_range", "two factors with 1 < first <= second (a factor of 1 changes nothing)")

    worst = math.ceil(cfg.replace_fraction_worst * cfg.num_members)
    best = math.ceil(cfg.replace_fraction_best * cfg.num_members)
    if worst + best > cfg.num_members:
        raise ValueError(
            f"pbt.replace_fraction_worst and pbt.replace_fraction_best give {worst} worst and {best} best "
            f"of {cfg.num_members} members: a member would be in both groups"
        )

    for name, (lowest, highest) in cfg.mutation.items():
        if not 0.0 < lowest <= highest:
            raise ValueError(
                f"pbt.mutation[{name!r}] = ({lowest!r}, {highest!r}): must be 0 < lowest <= highest "
                "(settings change by a factor, so they stay positive)"
            )


def choose_source(
    member: int,
    results: dict[int, Sequence[float] | None],
    cfg: PBTConfig,
    rng: random.Random,
) -> tuple[int | None, str]:
    """Decide what `member` does at an exchange. Returns (member to restart from, outcome).

    Argument `results`
    ------------------
    member index -> that member's result on every scoring problem, or None for a
    member that has not reported yet. A result is 1.0 (right) or 0.0 (wrong) for each
    problem; the problems and their order are the same for every member. The score of
    a member is the mean of its results.

    What it returns
    ---------------
      (None, NOT_REPORTED)       `member` itself has no results. It goes on training.
      (None, TOO_FEW_REPORTED)   max(2, num_members // 2) members or fewer have
                                 reported. It goes on training.
      (None, NOT_WORST)          `member` is not in the worst group. It goes on training.
      (donor, TRANSFER)          `member` starts again from the weights of `donor`.
      (member, SELF_MUTATION)    `member` keeps its weights and perturbs its settings.

    The rule, step by step
    ----------------------
    1. Rank the members that reported by score, best first. When two scores are
       equal, the member with the lower index ranks better.
    2. The worst group is the last ceil(replace_fraction_worst * num_members) members
       of that ranking. The best group is its first
       ceil(replace_fraction_best * num_members) members.
    3. A member of the worst group draws one donor from the best group with
       `rng.choice`, called on the best group in ranking order.
    4. lead = score of the donor - score of the member.
       se   = standard deviation of the per-problem differences (donor minus member,
              ddof=1) / sqrt(number of problems).
    5. TRANSFER when lead > replace_threshold_se * se and
       lead > replace_threshold_absolute. Otherwise SELF_MUTATION.

    Raises ValueError when the reported results do not all have the same length.
    """
    raise NotImplementedError("choose_source is Viktor's to write; see tests/test_pbt_exchange.py")


def perturb(settings: dict[str, float], cfg: PBTConfig, rng: random.Random) -> dict[str, float]:
    """Return a copy of `settings` in which some settings are changed a little.

    Only the settings named in `cfg.mutation` can change. For each of these names, in
    the order of `cfg.mutation`:

    1. Decide whether it changes: it does when `rng.random() < cfg.mutation_rate`.
    2. If it changes, draw a factor with `rng.uniform(*cfg.change_range)`.
    3. Multiply the setting by the factor or divide it by the factor, each with
       probability one half.
    4. Clamp the result into the range (lowest, highest) given in `cfg.mutation[name]`.

    Every other entry of `settings` comes back unchanged. `settings` itself is not
    modified.

    Raises ValueError when a name in `cfg.mutation` is missing from `settings`.
    """
    raise NotImplementedError("perturb is Viktor's to write; see tests/test_pbt_exchange.py")
