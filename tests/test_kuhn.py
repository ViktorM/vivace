"""Exact numbers for a Kuhn poker exploitability evaluator, written before it.

Kuhn poker: three cards J < Q < K, two players, one card each, one chip ante
each. Seat 1 checks or bets one chip. Facing a bet, a player folds or calls.
After a check, seat 2 may bet, and seat 1 then folds or calls. A hand ends in
one of five ways:

    history   what happened          seat 1 wins
    pp        check, check           +1 or -1 (higher card)
    bp        bet, fold              +1
    bb        bet, call              +2 or -2 (higher card)
    pbp       check, bet, fold       -1
    pbb       check, bet, call       +2 or -2 (higher card)

"p" is the passive move (check or fold), "b" the aggressive one (bet or call).

A policy is twelve probabilities of playing "b", one per information set: the
player's own card followed by the moves so far. "" and "pb" are seat 1's turns,
"p" and "b" are seat 2's.

The evaluator, at a proposed place and with proposed names (`vivace/eval/kuhn.py`):

    game_value(first, second)            seat 1's expected chips per hand
    best_response_value(opponent, seat)  what the best possible player wins in `seat`
    exploitability(policy)               mean of the two best-response values

Until the module exists these tests report as xfailed; `--runxfail` shows them red.
"""

import importlib
import random

import pytest
from pytest import approx

pytestmark = pytest.mark.xfail(raises=ImportError, strict=False,
                               reason="vivace/eval/kuhn.py is not written yet")

INFOSETS = [card + history for card in "JQK" for history in ("", "p", "b", "pb")]
ALWAYS_B = dict.fromkeys(INFOSETS, 1.0)   # bets and calls every time
ALWAYS_P = dict.fromkeys(INFOSETS, 0.0)   # checks and folds every time
UNIFORM = dict.fromkeys(INFOSETS, 0.5)


def nash(alpha: float) -> dict[str, float]:
    """Kuhn's equilibria: one for every alpha in [0, 1/3]."""
    return {
        # seat 1 opens: bluff the jack with alpha, check the queen, bet the king with 3 alpha
        "J": alpha, "Q": 0.0, "K": 3 * alpha,
        # seat 1 facing a bet after checking: fold J, call Q with alpha + 1/3, call K
        "Jpb": 0.0, "Qpb": alpha + 1 / 3, "Kpb": 1.0,
        # seat 2 after a check: bluff the jack a third of the time, check Q, bet K
        "Jp": 1 / 3, "Qp": 0.0, "Kp": 1.0,
        # seat 2 facing a bet: fold J, call Q a third of the time, call K
        "Jb": 0.0, "Qb": 1 / 3, "Kb": 1.0,
    }


class _Evaluator:
    """Imports on first use, so a missing module fails each test, not the collection."""

    def __getattr__(self, name):
        return getattr(importlib.import_module("vivace.eval.kuhn"), name)


kuhn = _Evaluator()


# --- the value of a pair of policies -------------------------------------------

def test_betting_into_a_player_who_always_folds_wins_the_ante_every_hand():
    assert kuhn.game_value(ALWAYS_B, ALWAYS_P) == approx(1)


def test_checking_then_folding_to_a_bet_loses_the_ante_every_hand():
    assert kuhn.game_value(ALWAYS_P, ALWAYS_B) == approx(-1)


def test_two_players_who_always_bet_and_call_break_even():
    assert kuhn.game_value(ALWAYS_B, ALWAYS_B) == approx(0)


def test_uniform_random_play_is_worth_an_eighth_to_seat_1():
    assert kuhn.game_value(UNIFORM, UNIFORM) == approx(1 / 8)


@pytest.mark.parametrize("alpha", [0, 1 / 6, 1 / 3])
def test_equilibrium_costs_seat_1_an_eighteenth_of_a_chip(alpha):
    assert kuhn.game_value(nash(alpha), nash(alpha)) == approx(-1 / 18)


# --- best responses and exploitability ------------------------------------------

@pytest.mark.parametrize("alpha", [0, 1 / 6, 1 / 3])
def test_equilibrium_cannot_be_exploited(alpha):
    assert kuhn.best_response_value(nash(alpha), seat=1) == approx(-1 / 18)
    assert kuhn.best_response_value(nash(alpha), seat=2) == approx(1 / 18)
    assert kuhn.exploitability(nash(alpha)) == approx(0, abs=1e-12)


def test_best_responses_to_uniform_random_play():
    assert kuhn.best_response_value(UNIFORM, seat=1) == approx(1 / 2)
    assert kuhn.best_response_value(UNIFORM, seat=2) == approx(5 / 12)
    assert kuhn.exploitability(UNIFORM) == approx(11 / 24)


def test_always_betting_and_calling_is_exploitable_by_a_third():
    assert kuhn.exploitability(ALWAYS_B) == approx(1 / 3)


def test_always_checking_and_folding_gives_up_the_ante_every_hand():
    assert kuhn.exploitability(ALWAYS_P) == approx(1)


def test_a_flaw_that_self_play_cannot_see_still_shows():
    # Equilibrium, except seat 2 never bluffs with the jack after a check.
    policy = nash(0) | {"Jp": 0.0}
    assert kuhn.game_value(policy, policy) == approx(-1 / 18)   # same as equilibrium
    assert kuhn.exploitability(policy) == approx(1 / 18)


def test_a_best_response_never_does_worse_than_the_policy_itself():
    rng = random.Random(0)
    for _ in range(50):
        policy = {infoset: rng.random() for infoset in INFOSETS}
        value = kuhn.game_value(policy, policy)
        assert kuhn.best_response_value(policy, seat=1) >= value - 1e-12
        assert kuhn.best_response_value(policy, seat=2) >= -value - 1e-12
