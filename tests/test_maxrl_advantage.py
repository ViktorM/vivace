"""What `adv_type: maxrl` must compute: the advantage of Maximum Likelihood RL (MaxRL).

Paper: Tajwar et al., arXiv 2602.02710.

Who writes what
---------------
The `maxrl` branch in `compute_advantages` is Viktor's to write. Until it exists, every test here
fails with "unknown adv_type 'maxrl'", except the test of the settings.

The idea
--------
Take a reward that is 1 for a right answer and 0 for a wrong one. Call p the pass rate of a problem:
the share of right answers the model gives to it. In the code a problem is a "prompt", and its N
answers are a "group" of `group_size` responses.

- Plain policy gradient raises p. Its gradient is grad p.
- Maximum likelihood raises log p. Its gradient is (1/p) * grad p. So a problem the model rarely
  solves counts 1/p times more.

MaxRL estimates the second gradient from the N answers to one problem (Algorithm 1 of the paper):

    advantage_i = (r_i - mean(r)) / mean(r)        and 0 when no answer is right

Example: when K of the N answers are right, a right answer gets (N - K) / K and a wrong one gets -1.

How it compares with the advantages the repo already has: they start from the same difference
r_i - mean(r). GRPO divides it by the standard deviation of the group's rewards. RLOO does not
divide it. MaxRL divides it by the mean.

How exact the estimate is (Theorem 5 of the paper): it is unbiased for the objective cut off at
order N - 1. Its weight on grad p is (1 - (1 - p)^(N - 1)) / p. At N = 2 that weight is 1, which is
plain policy gradient. As N grows it tends to 1/p.

What the branch must do
-----------------------
The paper does not say how to divide when the mean is 0. My proposal is to use the epsilon the
config already has:

    mean      = the mean reward of the group
    advantage = (r - mean) / (mean + cfg.adv_eps)

A negative reward is refused with a ValueError, because the division needs rewards >= 0.
"""
from math import comb

import pytest
import torch

from vivace.algos.policy_gradient import compute_advantages
from vivace.algos.types import RLConfig, validate_rl_config

EXACT = 1e-8          # an epsilon small enough for hand values


def maxrl(rewards, G, eps=EXACT):
    return compute_advantages(torch.as_tensor(rewards, dtype=torch.float32), RLConfig(adv_type="maxrl", group_size=G, adv_eps=eps)).view(-1, G)


def group(K, G):
    """K right answers, then G - K wrong ones."""
    return [1.0] * K + [0.0] * (G - K)


@pytest.mark.parametrize("K", [1, 2, 4, 7])
def test_right_answer_gets_wrong_over_right_and_wrong_answer_minus_one(K):
    G = 8
    adv = maxrl([group(K, G)], G)[0]
    assert torch.allclose(adv[:K], torch.full((K,), (G - K) / K), atol=1e-5)
    assert torch.allclose(adv[K:], torch.full((G - K,), -1.0), atol=1e-5)


def test_no_right_answer_and_all_right_give_zero_at_the_default_epsilon():
    G = 8
    adv = compute_advantages(torch.tensor([group(0, G), group(G, G)]), RLConfig(adv_type="maxrl", group_size=G))
    assert torch.isfinite(adv).all()
    assert adv.abs().max() < 1e-3


def test_advantages_of_a_group_sum_to_zero():
    G = 16
    adv = maxrl([group(K, G) for K in range(1, G)], G)
    assert torch.allclose(adv.sum(dim=1), torch.zeros(G - 1), atol=1e-4)


def test_same_gradient_as_the_papers_estimator():
    """Mean over the group of advantage_i * score_i  ==  mean score of the right answers - mean score of all (Eq. 10)."""
    torch.manual_seed(0)
    G, K = 16, 3
    r = torch.tensor(group(K, G))
    score = torch.randn(G, 5)                                       # stand-in for grad log pi of each response
    ours = (maxrl([group(K, G)], G)[0].unsqueeze(1) * score).mean(dim=0)
    paper = (r.unsqueeze(1) * score).sum(dim=0) / K - score.mean(dim=0)
    assert torch.allclose(ours, paper, atol=1e-5)


@pytest.mark.parametrize("N,p", [(2, 0.3), (4, 0.1), (8, 0.25), (16, 0.05), (16, 0.9)])
def test_expected_weight_on_the_pass_rate_is_the_objective_cut_at_N_minus_1(N, p):
    """Exact expectation over the number of right answers, for a policy whose only parameter is its pass rate p.

    The score of a right answer is 1/p and of a wrong one -1/(1 - p). Plain policy gradient has expected
    weight 1 on grad p; maximum likelihood has 1/p; MaxRL with N responses has (1 - (1 - p)^(N - 1)) / p.
    """
    expected = 0.0
    for K in range(N + 1):
        adv = maxrl([group(K, N)], N)[0]
        score = torch.tensor([1 / p] * K + [-1 / (1 - p)] * (N - K))
        expected += comb(N, K) * p**K * (1 - p) ** (N - K) * float((adv * score).mean())
    assert expected == pytest.approx((1 - (1 - p) ** (N - 1)) / p, rel=1e-4)
    if N == 2:
        assert expected == pytest.approx(1.0, rel=1e-4)            # two responses: plain policy gradient


def test_rare_success_counts_more_and_a_lone_failure_less_than_with_grpo():
    G = 8
    def adv(t, K):
        return compute_advantages(torch.tensor([group(K, G)]), RLConfig(adv_type=t, group_size=G, adv_eps=EXACT))
    # one right answer of 8: 7 with MaxRL, sqrt(7) with GRPO, 1 with RLOO
    assert adv("maxrl", 1)[0] == pytest.approx(7.0, abs=1e-4)
    assert adv("maxrl", 1)[0] > adv("grpo", 1)[0] > adv("rloo", 1)[0]
    # seven right of 8: GRPO gives the one wrong answer -sqrt(7), MaxRL gives it -1 and each right answer 1/7
    assert adv("maxrl", 7)[-1] == pytest.approx(-1.0, abs=1e-4)
    assert adv("grpo", 7)[-1] == pytest.approx(-(7 ** 0.5), abs=1e-3)
    assert adv("maxrl", 7)[0] == pytest.approx(1 / 7, abs=1e-4)


def test_the_scale_of_the_reward_does_not_matter():
    G = 8
    one = maxrl([group(3, G)], G)
    assert torch.allclose(maxrl([[2.0 * x for x in group(3, G)]], G), one, atol=1e-5)    # correct_bonus is 2.0
    assert torch.allclose(maxrl([[0.25 * x for x in group(3, G)]], G), one, atol=1e-5)


def test_rewards_that_are_not_right_or_wrong_use_the_same_formula():
    """The paper's extension to rewards >= 0 (its appendix on non-binary rewards): (r - mean) / mean."""
    r = [3.0, 1.0, 1.0, 1.0, 0.25, 0.0, 1.0, 0.75]                  # one right answer with full format, the rest format only
    mean = sum(r) / 8
    assert torch.allclose(maxrl([r], 8)[0], torch.tensor([(x - mean) / mean for x in r]), atol=1e-5)


def test_a_negative_reward_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        maxrl([[1.0, -0.5, 0.0, 0.0]], 4)


def test_groups_do_not_mix_and_the_result_is_flat_and_detached():
    G = 4
    a, b = [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]
    both = torch.tensor([a, b], requires_grad=True)
    cfg = RLConfig(adv_type="maxrl", group_size=G, adv_eps=EXACT)
    out = compute_advantages(both, cfg)
    assert out.shape == (2 * G,) and not out.requires_grad
    assert torch.allclose(out.view(2, G)[0], maxrl([a], G)[0]) and torch.allclose(out.view(2, G)[1], maxrl([b], G)[0])
    assert torch.allclose(compute_advantages(torch.tensor(a + b), cfg), out)           # a flat [B*G] input is the same


def test_settings_accept_maxrl_and_still_refuse_an_unknown_name():
    validate_rl_config(RLConfig(adv_type="maxrl", group_size=8))
    with pytest.raises(ValueError, match="unknown adv_type"):
        validate_rl_config(RLConfig(adv_type="maxrl2", group_size=8))
