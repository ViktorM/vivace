"""Eval-harness correctness: env-owned verification + canonical maj@k voting.

These pin the P0 fix from the 2026-06-09 review: eval accuracy / pass@k /
maj@k previously used float-only matching, scoring every non-numeric (LaTeX)
ground truth as wrong regardless of the response.
"""

from vivace.envs.base import Example
from vivace.envs.gsm8k import GSM8KEnv
from vivace.envs.math500 import MATH500Env
from vivace.eval.runner import maj_at_k, pass_at_k


def _resp(answer: str) -> str:
    return f"<think>\nreasoning\n</think>\n<answer>\n{answer}\n</answer>"


def _ex(answer: str) -> Example:
    return Example(problem="p", answer=answer)


# --- env.is_correct -----------------------------------------------------------

def test_math_is_correct_exact_latex():
    env = MATH500Env()
    assert env.is_correct(_resp("\\frac{14}{3}"), _ex("\\frac{14}{3}"))
    assert not env.is_correct(_resp("\\frac{14}{5}"), _ex("\\frac{14}{3}"))


def test_math_is_correct_latex_equivalence():
    env = MATH500Env()
    # The exact failure mode of the float-only matcher: equivalent but
    # non-identical forms of a non-float ground truth.
    assert env.is_correct(_resp("0.5"), _ex("\\frac{1}{2}"))
    assert env.is_correct(_resp("14/3"), _ex("\\frac{14}{3}"))
    assert env.is_correct(_resp("2\\sqrt{3}"), _ex("\\sqrt{12}"))


def test_math_is_correct_no_answer_tag():
    env = MATH500Env()
    assert not env.is_correct("free-form text, no tags", _ex("\\frac{1}{2}"))


def test_gsm8k_is_correct_numeric_tolerance():
    env = GSM8KEnv()
    assert env.is_correct(_resp("72"), _ex("72"))
    assert env.is_correct(_resp("72.0"), _ex("72"))
    assert not env.is_correct(_resp("71"), _ex("72"))
    assert not env.is_correct("no tags", _ex("72"))


# --- pass@k / maj@k -----------------------------------------------------------

def test_pass_at_k_uses_env_verifier():
    env = MATH500Env()
    samples = [_resp("1"), _resp("\\sqrt{2}")]
    assert pass_at_k([samples], [_ex("\\sqrt{2}")], env, k=2) == 1.0
    assert pass_at_k([samples], [_ex("\\sqrt{2}")], env, k=1) == 0.0


def test_maj_at_k_merges_numeric_formatting_variants():
    env = GSM8KEnv()
    # Three formatting variants of the correct answer vs two identical wrong
    # votes. Raw-string voting elects '13' (2 > 1+1+1); canonical voting pools
    # the correct variants (3 > 2).
    samples = [_resp("72.0"), _resp("72"), _resp("72.00"), _resp("13"), _resp("13")]
    assert maj_at_k([samples], [_ex("72")], env, k=5) == 1.0


def test_maj_at_k_winner_verified_with_env_verifier():
    env = MATH500Env()
    # Majority answer is LaTeX-equivalent to the ground truth — the winning
    # bucket must be scored by math_verify, not float comparison.
    samples = [_resp("\\frac{1}{2}"), _resp("\\frac{1}{2}"), _resp("3")]
    assert maj_at_k([samples], [_ex("0.5")], env, k=3) == 1.0


def test_maj_at_k_no_parseable_answers_scores_zero():
    env = GSM8KEnv()
    assert maj_at_k([["junk", "junk"]], [_ex("72")], env, k=2) == 0.0


def test_gsm8k_is_correct_comma_formatted():
    env = GSM8KEnv()
    assert env.is_correct(_resp("18,000"), _ex("18000"))
    assert not env.is_correct(_resp("1,2"), _ex("12"))   # invalid grouping stays wrong


def test_maj_at_k_pools_comma_variant_votes():
    env = GSM8KEnv()
    # '1,200' and '1200' must share a vote bucket and outvote the wrong '13's.
    samples = [_resp("1,200"), _resp("1200"), _resp("13"), _resp("13")]
    # tie 2-2 broken first-seen -> correct bucket; make it strict with a 3rd variant
    samples.append(_resp("1200.0"))
    assert maj_at_k([samples], [_ex("1200")], env, k=5) == 1.0


def test_maj_at_k_does_not_pool_distinct_large_integers():
    env = MATH500Env()
    # Neighbouring 19-digit integers are the same float. A float vote key pools
    # all three, and the wrong first sample then stands for the bucket.
    gt = "3458764513820540927"
    samples = [_resp("3458764513820540928"), _resp(gt), _resp(gt)]
    assert maj_at_k([samples], [_ex(gt)], env, k=3) == 1.0


# --- GSM8K: an answer written as a sentence -----------------------------------
# A base model, and a MATH-trained one on some checkpoints, answers a word problem with a sentence in the
# answer block ("Sally spends a total of $32."). With no \boxed{} in the block the last number is the answer.

def test_gsm8k_sentence_answer_is_read_by_its_last_number():
    env = GSM8KEnv()
    assert env.is_correct(_resp("Sally spends a total of $32."), _ex("32"))
    assert env.is_correct(_resp("It took Anna 7 hours to finish the puzzle."), _ex("7"))
    assert env.is_correct(_resp("The total is 1,200 dollars."), _ex("1200"))
    assert env.is_correct(_resp("She pays $12.50 in all"), _ex("12.5"))
    assert env.is_correct(_resp("The temperature is -5 degrees."), _ex("-5"))


def test_gsm8k_sentence_answer_with_another_last_number_stays_wrong():
    env = GSM8KEnv()
    assert not env.is_correct(_resp("Pat will spend 168 dollars."), _ex("342"))
    assert not env.is_correct(_resp("Davos paid $36 for the 2 shirts."), _ex("36"))   # the reference is there, but not last
    assert not env.is_correct(_resp("Violetta will not get any change."), _ex("10"))


def test_gsm8k_boxed_answer_is_not_replaced_by_a_later_number():
    env = GSM8KEnv()
    assert not env.is_correct(_resp("Pat spends \\boxed{168} dollars, not 342."), _ex("342"))
    assert env.is_correct(_resp("Joey is now winning by \\boxed{5} points after 2 rounds."), _ex("5"))


def test_gsm8k_last_number_is_read_inside_the_answer_block_only():
    env = GSM8KEnv()
    assert not env.is_correct("<think>\n8 + 24 = 32\n</think>\nSally spends 32.", _ex("32"))           # no answer block
    assert not env.is_correct("<think>\n8 + 24 = 32\n</think>\n<answer>\nShe spends a lot.\n</answer>", _ex("32"))


def test_gsm8k_hyphen_between_two_numbers_is_not_a_minus_sign():
    env = GSM8KEnv()
    assert env.is_correct(_resp("Somewhere in the range 5-7, so 7"), _ex("7"))
    assert not env.is_correct(_resp("The range is 5-7"), _ex("-7"))
