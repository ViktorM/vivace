"""Reward function tests."""

import pytest

from vivace.envs import Example, make_env
from vivace.rewards import (
    DEFAULT_REWARD_CONFIG,
    RewardConfig,
    gsm8k_reward_batch,
    math_reward_batch,
    overlong_penalty_reward,
)


def test_overlong_penalty_disabled_by_default():
    """Default RewardConfig has overlong_penalty=0.0 — penalty is always 0."""
    assert overlong_penalty_reward([0, 500, 1024, 2048], 1024) == [0.0, 0.0, 0.0, 0.0]


def test_overlong_penalty_zero_in_safe_zone():
    """Tokens at or below max_new_tokens - buffer get no penalty."""
    cfg = RewardConfig(overlong_penalty=1.0, overlong_buffer_tokens=256)
    # safe zone for max=1024 is [0, 768]
    assert overlong_penalty_reward([0, 100, 500, 768], 1024, cfg) == [0.0, 0.0, 0.0, 0.0]


def test_overlong_penalty_linear_in_buffer():
    """Linear ramp from 0 at safe edge to -1 at max."""
    cfg = RewardConfig(overlong_penalty=1.0, overlong_buffer_tokens=256)
    # midpoint of buffer (n=896) → penalty = -0.5
    assert overlong_penalty_reward([896], 1024, cfg) == [-0.5]
    # quarter into buffer (n=832) → -0.25
    assert overlong_penalty_reward([832], 1024, cfg) == [-0.25]


def test_overlong_penalty_capped_at_max():
    """At or above max_new_tokens, penalty is -overlong_penalty (clipped at the floor)."""
    cfg = RewardConfig(overlong_penalty=1.0, overlong_buffer_tokens=256)
    assert overlong_penalty_reward([1024, 2000], 1024, cfg) == [-1.0, -1.0]


def test_overlong_penalty_scales_with_weight():
    """overlong_penalty acts as a multiplier on the [-1, 0] base shape."""
    cfg = RewardConfig(overlong_penalty=0.5, overlong_buffer_tokens=256)
    assert overlong_penalty_reward([1024], 1024, cfg) == [-0.5]
    assert overlong_penalty_reward([896], 1024, cfg) == [-0.25]


def test_math_reward_batch_backward_compatible():
    """Existing call sites without token kwargs continue to work."""
    cfg = RewardConfig(overlong_penalty=1.0, overlong_buffer_tokens=256)
    base = math_reward_batch([r"\boxed{42}"], ["42"], DEFAULT_REWARD_CONFIG)
    # Same result when overlong cfg is on but no token counts provided
    with_cfg_no_tokens = math_reward_batch([r"\boxed{42}"], ["42"], cfg)
    assert base == with_cfg_no_tokens


def test_math_reward_batch_applies_penalty_when_enabled():
    """When cfg.overlong_penalty>0 AND token counts given, penalty is subtracted."""
    cfg = RewardConfig(overlong_penalty=1.0, overlong_buffer_tokens=256)
    no_penalty = math_reward_batch(
        [r"\boxed{42}"], ["42"], cfg,
        response_token_counts=[500], max_new_tokens=1024,
    )[0]
    with_penalty = math_reward_batch(
        [r"\boxed{42}"], ["42"], cfg,
        response_token_counts=[1024], max_new_tokens=1024,
    )[0]
    # At capped length, total reward is base - 1.0
    assert abs((no_penalty - with_penalty) - 1.0) < 1e-6


@pytest.mark.parametrize("name, points", [("gsm8k", 3.25), ("math", 3.0)])
def test_reward_fn_pays_one_response_like_a_list(name, points):
    """GSM8K pays 0.25 more, for a whole number. The last of 1,024 tokens costs the full penalty."""
    env = make_env(name, reward_overrides={"overlong_penalty": 1.0, "overlong_buffer_tokens": 256})
    ex = Example("p", "7")
    assert env.reward_fn(REAL, ex) == points
    assert env.reward_fn(REAL, ex, response_token_count=1024, max_new_tokens=1024) == points - 1
    totals, _ = env.reward_breakdown([REAL, REAL], [ex] * 2, [500, 1024], 1024)
    assert totals == [points, points - 1]


def test_gsm8k_reward_batch_components_sum_to_total():
    """return_components=True must give a breakdown whose sum equals the total."""
    cfg = RewardConfig(overlong_penalty=1.0, overlong_buffer_tokens=64)
    responses = [
        "<think>\nx\n</think>\n<answer>\n42\n</answer>\n",   # correct + format + int
        "guess 99",                                          # wrong, no format
    ]
    totals, comps = gsm8k_reward_batch(
        responses, ["42", "42"], cfg,
        response_token_counts=[20, 200], max_new_tokens=192,
        return_components=True,
    )
    assert set(comps) == {"correct", "int", "format_strict", "format_soft", "xmlcount", "overlong"}
    for i in range(2):
        assert abs(sum(comps[k][i] for k in comps) - totals[i]) < 1e-9


def test_math_reward_batch_components_sum_to_total():
    """Math variant has no `int` component; everything else mirrors gsm8k."""
    cfg = RewardConfig(overlong_penalty=1.0, overlong_buffer_tokens=64)
    responses = ["<think>\nx\n</think>\n<answer>\n42\n</answer>\n"]
    totals, comps = math_reward_batch(
        responses, ["42"], cfg,
        response_token_counts=[20], max_new_tokens=192,
        return_components=True,
    )
    assert "int" not in comps
    assert set(comps) == {"correct", "format_strict", "format_soft", "xmlcount", "overlong"}
    assert abs(sum(c[0] for c in comps.values()) - totals[0]) < 1e-9


def test_gsm8k_reward_batch_backward_compatible():
    """Default call (return_components=False) returns a flat list[float]."""
    out = gsm8k_reward_batch(["x"], ["1"])
    assert isinstance(out, list) and isinstance(out[0], float)


def test_to_float_strips_valid_thousands_grouping():
    from vivace.rewards import to_float
    assert to_float("1,200") == 1200.0
    assert to_float("+12,345.67") == 12345.67
    assert to_float("-1,000,000") == -1000000.0
    assert to_float(" 1,200 ") == 1200.0
    # Invalid groupings must NOT silently collapse ("1,2" is not 12).
    assert to_float("1,2") is None
    assert to_float("12,34") is None
    assert to_float("2, 3") is None
    # Non-string and plain paths unchanged.
    assert to_float(72) == 72.0
    assert to_float("72.5") == 72.5
    assert to_float("inf") is None
    assert to_float(None) is None


def test_answer_match_accepts_comma_formatted_prediction():
    from vivace.rewards import answer_match
    assert answer_match("1200", "1,200")
    assert answer_match("18000", "18,000.00")
    assert not answer_match("12", "1,2")


def test_gsm8k_correctness_rewards_comma_formatted_answer():
    """int_format_reward grants the int bonus for comma-grouped answers;
    the correctness component must agree they're correct."""
    _, comps = gsm8k_reward_batch(
        ["<think>\nx\n</think>\n<answer>\n1,200\n</answer>\n"], ["1200"],
        return_components=True,
    )
    assert comps["correct"][0] == DEFAULT_REWARD_CONFIG.correct_bonus
    assert comps["int"][0] == DEFAULT_REWARD_CONFIG.int_bonus


def test_overlong_penalty_rejects_buffer_wider_than_budget():
    import pytest
    from vivace.rewards import RewardConfig, overlong_penalty_reward
    cfg = RewardConfig(overlong_penalty=1.0, overlong_buffer_tokens=256)
    with pytest.raises(ValueError):
        overlong_penalty_reward([10], max_new_tokens=192, cfg=cfg)   # safe zone would be empty
    assert overlong_penalty_reward([100, 1024], max_new_tokens=1024, cfg=cfg) == [0.0, -1.0]


def test_xmlcount_zero_weight_disables_junk_penalty():
    from vivace.rewards import RewardConfig, xmlcount_reward
    resp = "<think>\nx\n</think>\n<answer>\n4\n</answer>\n" + "junk " * 100
    assert xmlcount_reward([resp])[0] < 0.25                                # default: trailing junk is penalised
    assert xmlcount_reward([resp], RewardConfig(xmlcount_max=0.0)) == [0.0]  # switched off: nothing, not a penalty


def test_strict_format_fires_without_trailing_newline():
    from vivace.rewards import strict_format_reward
    shaped = "<think>\nx\n</think>\n<answer>\n4\n</answer>"
    assert strict_format_reward([shaped, shaped + "\n"]) == [0.5, 0.5]        # EOS strips the final \n
    assert strict_format_reward(["<think>x</think><answer>4</answer>"]) == [0.0]


def test_soft_format_is_not_anchored_to_position_zero():
    from vivace.rewards import soft_format_reward
    assert soft_format_reward(["Sure.\n<think>x</think>\n<answer>4</answer>"]) == [0.25]
    assert soft_format_reward(["<think>x</think> no answer tag"]) == [0.0]


def test_xmlcount_junk_penalty_is_capped_and_needs_the_closing_tag():
    from vivace.rewards import xmlcount_reward
    perfect = "<think>\nx\n</think>\n<answer>\n4\n</answer>"
    assert xmlcount_reward([perfect]) == [0.25]                                 # no phantom -0.044
    junk = xmlcount_reward([perfect + "\n" + "junk " * 2000])[0]
    assert junk == 0.25 - 0.0625                                                # capped at one tag's credit
    capped = "<think>\nx\n</think>\n<answer>\n" + "reasoning " * 800             # generation cap hit, no </answer>
    assert xmlcount_reward([capped]) == [0.1875]                                # three tags, no length charge


def test_gsm8k_is_correct_boxed_first():
    env, ex = make_env("gsm8k"), Example(problem="p", answer="42", metadata={})
    assert env.is_correct("<think>x</think>\n<answer>\n42\n</answer>", ex)                       # gsm8k style
    assert env.is_correct("<think>x</think>\n<answer>\nSo the total is \\boxed{42}.\n</answer>", ex)  # MATH style
    assert env.is_correct("<answer>\nThus \\boxed{\\$42} dollars.\n</answer>", ex)                  # LaTeX in the box
    assert not env.is_correct("<answer>\nFirst \\boxed{42}, finally \\boxed{41}.\n</answer>", ex)   # last box counts
    assert env.is_correct("<answer>\nThe answer is 42 dollars.\n</answer>", ex)                     # prose, no box: the last number (a miss before Dec 2026)
    assert env.is_correct("<answer>\nSo \\boxed{\\frac{84}{2}}.\n</answer>", ex)                       # nested braces
    assert not env.is_correct("<answer>\n\\boxed{42} then \\boxed{\\frac{82}{2}}.\n</answer>", ex)     # nested last box wins
    assert env.is_correct("<answer>\n\\boxed{42}\n</answer>", Example(problem="p", answer=42.0, metadata={}))  # float GT (old dumps)


def test_warm_verify_pool_starts_its_workers():
    # The point of warming is to fork before CUDA / vLLM / NCCL threads exist; an
    # executor that has only been constructed has forked nothing yet.
    import vivace.rewards as rewards
    rewards.warm_verify_pool()
    assert len(rewards._VERIFY_POOL._processes) >= 1
    assert all(p.is_alive() for p in rewards._VERIFY_POOL._processes.values())


def test_math_correct_compares_large_integers_exactly():
    # 3*2**60 - 1 and its neighbour are the same float; SmallMath has 19-digit answers.
    from vivace.rewards import _math_correct, math_correct_batch
    gt = "3458764513820540927"
    assert _math_correct(gt, gt)
    assert not _math_correct(gt, "3458764513820540928")
    assert math_correct_batch([gt, gt], [gt, "3458764513820540928"]) == [True, False]


def test_math_correct_numeric_formatting_variants_still_match():
    from vivace.rewards import _math_correct
    assert _math_correct("72", "72.0")
    assert _math_correct("0.5", "+0.50")
    assert not _math_correct("72", "72.001")


def test_math_correct_on_competition_answer_shapes():
    # Shapes in the MathArena sets. Pins what math_verify does with them, so a
    # math_verify upgrade that shifts those eval numbers shows up here.
    from vivace.rewards import _math_correct
    assert _math_correct("13,14,18", "18, 14, 13")               # value lists: order-free
    assert not _math_correct("13,14,18", "13, 14")
    assert _math_correct("2^{99}", "633825300114114700748351602688")
    assert not _math_correct("2^{99}", "633825300114114700748351602689")
    assert _math_correct("74^\\circ", "74")
    assert _math_correct("\\frac{\\sqrt{1740}}{3}", "\\frac{2\\sqrt{435}}{3}")


# ---------------------------------------------------------------- the prompt's own placeholder
# The system prompt shows the format as "<think>\n...\n</think>\n<answer>\n...\n</answer>". On 13 Dec 2026 two small models
# (Qwen2.5-0.5B, Qwen3-0.6B) on GSM8K collapsed onto copying that template: 15 tokens, reward 1.0 on every response, no gradient.

TEMPLATE = "<think>\n...\n</think>\n<answer>\n...\n</answer>"
REAL = "<think>\n3 + 4 = 7\n</think>\n<answer>\n7\n</answer>"


def test_the_prompts_template_copied_back_earns_nothing():
    from vivace.envs.base import SYSTEM_PROMPT
    assert TEMPLATE in SYSTEM_PROMPT                                           # the test follows the prompt if it changes
    for batch in (gsm8k_reward_batch, math_reward_batch):
        total, parts = batch([TEMPLATE, TEMPLATE + "\n"], ["7", "7"], return_components=True)
        assert total == [0.0, 0.0]
        assert all(v == [0.0, 0.0] for v in parts.values()), parts


def test_a_placeholder_in_either_block_earns_no_format_reward():
    from vivace.rewards import soft_format_reward, strict_format_reward, xmlcount_reward
    think_only = "<think>\n...\n</think>\n<answer>\n7\n</answer>"              # no reasoning, a guessed number
    answer_only = "<think>\n3 + 4 = 7\n</think>\n<answer>\n...\n</answer>"
    one_char = "<think>\n…\n</think>\n<answer>\n7\n</answer>"              # the single-character ellipsis
    for fn in (strict_format_reward, soft_format_reward, xmlcount_reward):
        assert fn([think_only, answer_only, one_char]) == [0.0, 0.0, 0.0], fn.__name__


def test_a_right_answer_after_a_placeholder_think_block_still_scores_as_right():
    total, parts = gsm8k_reward_batch(["<think>\n...\n</think>\n<answer>\n7\n</answer>"], ["7"], return_components=True)
    assert parts["correct"] == [2.0] and parts["int"] == [0.25]                # correctness is not a format reward
    assert total == [2.25]


def test_real_blocks_keep_the_full_format_reward():
    from vivace.rewards import soft_format_reward, strict_format_reward, xmlcount_reward
    dots_inside = "<think>\n1 + 2 + ... + 10 = 55\n</think>\n<answer>\n55\n</answer>"   # dots within real text are not the placeholder
    for resp in (REAL, dots_inside):
        assert strict_format_reward([resp]) == [0.5]
        assert soft_format_reward([resp]) == [0.25]
        assert xmlcount_reward([resp]) == [0.25]
    assert gsm8k_reward_batch([REAL], ["7"]) == [3.25]                         # 2.0 right + 0.25 integer + 1.0 format
    assert math_reward_batch([REAL], ["7"]) == [3.0]
