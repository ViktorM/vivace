"""Population-based training: who copies whom, and how settings are perturbed.

A population of members trains the same task, each with its own settings. Every
`interval` steps a member answers the scoring problems, the same ones for every
member, and asks `choose_source` what to do: keep training, restart from a better
member's weights, or keep its own weights and perturb its settings (`perturb`).

The rule follows DexPBT (rl_games `select_dexpbt`): the worst members may copy a
member drawn from the best ones, and only when the lead is large enough. One
change: every member answers the same problems, so the lead of one member over
another has a standard error (of the per-problem differences), and a copy needs
the lead to exceed `replace_threshold_se` of them. DexPBT's threshold, a fraction
of the spread of the population's scores, would rest on four numbers here.

Viktor writes `choose_source` and `perturb`; tests/test_pbt_exchange.py is their
specification. `PBTConfig` and `validate_pbt_config` are finished.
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
    """A copy needs the donor's lead to exceed this many standard errors of the
    per-problem differences between donor and member. Among four members of equal
    strength the best leads the worst by 1.5 standard errors on average; that lead
    passes 2.0 about one time in five and 2.6 about one time in twenty."""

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
    """What `member` does at an exchange: (member to restart from, outcome).

    results: member index → its result on every scoring problem (1.0 right, 0.0
             wrong; the same problems in the same order for every member), or
             None for a member that has not reported. A member's score is the mean.

    Returns
      (None, NOT_REPORTED)       `member` itself has no results.
      (None, TOO_FEW_REPORTED)   max(2, num_members // 2) members or fewer reported.
      (None, NOT_WORST)          `member` is not in the worst group.
      (donor, TRANSFER)          restart from `donor`'s weights.
      (member, SELF_MUTATION)    keep own weights, perturb own settings.

    Ranking: reported members by score, best first; equal scores: the lower index
    ranks better. The worst group is the last ceil(replace_fraction_worst *
    num_members) of that ranking, the best group its first ceil(replace_fraction_best
    * num_members).

    A member of the worst group draws one donor from the best group with
    `rng.choice` (best group in ranking order). lead = donor's score minus the
    member's. se = standard deviation of the per-problem differences (donor minus
    member, ddof=1) / sqrt(number of problems). TRANSFER when
    lead > replace_threshold_se * se and lead > replace_threshold_absolute,
    otherwise SELF_MUTATION.

    Raises ValueError when the reported results differ in length.
    """
    raise NotImplementedError("choose_source is Viktor's to write; see tests/test_pbt_exchange.py")


def perturb(settings: dict[str, float], cfg: PBTConfig, rng: random.Random) -> dict[str, float]:
    """A copy of `settings` with the settings listed in `cfg.mutation` perturbed.

    For each name in cfg.mutation, in that order: with probability
    cfg.mutation_rate (`rng.random() < mutation_rate`) draw a factor with
    `rng.uniform(*cfg.change_range)`, then multiply by it or divide by it with
    even odds, and clamp the result into the (lowest, highest) of cfg.mutation[name].
    Every other entry of `settings` comes back as it went in; `settings` itself is
    not modified.

    Raises ValueError when a name in cfg.mutation is missing from `settings`.
    """
    raise NotImplementedError("perturb is Viktor's to write; see tests/test_pbt_exchange.py")
