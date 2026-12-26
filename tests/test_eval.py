"""Eval-harness correctness: env-owned verification + canonical maj@k voting.

These pin the P0 fix from the 2026-06-09 review: eval accuracy / pass@k /
maj@k previously used float-only matching, scoring every non-numeric (LaTeX)
ground truth as wrong regardless of the response.
"""

from vivace.envs import Example, make_env
from vivace.eval.runner import EvalSet, answer_in_one_call, evaluate_model, maj_at_k


def _resp(answer: str) -> str:
    return f"<think>\nreasoning\n</think>\n<answer>\n{answer}\n</answer>"


def _ex(answer: str) -> Example:
    return Example(problem="p", answer=answer)


# --- env.is_correct -----------------------------------------------------------

def test_math_is_correct_exact_latex():
    env = make_env("math500")
    assert env.is_correct(_resp("\\frac{14}{3}"), _ex("\\frac{14}{3}"))
    assert not env.is_correct(_resp("\\frac{14}{5}"), _ex("\\frac{14}{3}"))


def test_math_is_correct_latex_equivalence():
    env = make_env("math500")
    # The exact failure mode of the float-only matcher: equivalent but
    # non-identical forms of a non-float ground truth.
    assert env.is_correct(_resp("0.5"), _ex("\\frac{1}{2}"))
    assert env.is_correct(_resp("14/3"), _ex("\\frac{14}{3}"))
    assert env.is_correct(_resp("2\\sqrt{3}"), _ex("\\sqrt{12}"))


def test_math_is_correct_no_answer_tag():
    env = make_env("math500")
    assert not env.is_correct("free-form text, no tags", _ex("\\frac{1}{2}"))


def test_gsm8k_is_correct_numeric_tolerance():
    env = make_env("gsm8k")
    assert env.is_correct(_resp("72"), _ex("72"))
    assert env.is_correct(_resp("72.0"), _ex("72"))
    assert not env.is_correct(_resp("71"), _ex("72"))
    assert not env.is_correct("no tags", _ex("72"))


# --- maj@k --------------------------------------------------------------------

def test_maj_at_k_merges_numeric_formatting_variants():
    env = make_env("gsm8k")
    # Three formatting variants of the correct answer vs two identical wrong
    # votes. Raw-string voting elects '13' (2 > 1+1+1); canonical voting pools
    # the correct variants (3 > 2).
    samples = [_resp("72.0"), _resp("72"), _resp("72.00"), _resp("13"), _resp("13")]
    assert maj_at_k([samples], [_ex("72")], env, k=5) == 1.0


def test_maj_at_k_winner_verified_with_env_verifier():
    env = make_env("math500")
    # Majority answer is LaTeX-equivalent to the ground truth — the winning
    # bucket must be scored by math_verify, not float comparison.
    samples = [_resp("\\frac{1}{2}"), _resp("\\frac{1}{2}"), _resp("3")]
    assert maj_at_k([samples], [_ex("0.5")], env, k=3) == 1.0


def test_maj_at_k_no_parseable_answers_scores_zero():
    env = make_env("gsm8k")
    assert maj_at_k([["junk", "junk"]], [_ex("72")], env, k=2) == 0.0


def test_gsm8k_is_correct_comma_formatted():
    env = make_env("gsm8k")
    assert env.is_correct(_resp("18,000"), _ex("18000"))
    assert not env.is_correct(_resp("1,2"), _ex("12"))   # invalid grouping stays wrong


def test_maj_at_k_pools_comma_variant_votes():
    env = make_env("gsm8k")
    # '1,200' and '1200' must share a vote bucket and outvote the wrong '13's.
    samples = [_resp("1,200"), _resp("1200"), _resp("13"), _resp("13")]
    # tie 2-2 broken first-seen -> correct bucket; make it strict with a 3rd variant
    samples.append(_resp("1200.0"))
    assert maj_at_k([samples], [_ex("1200")], env, k=5) == 1.0


def test_maj_at_k_does_not_pool_distinct_large_integers():
    env = make_env("math500")
    # Neighbouring 19-digit integers are the same float. A float vote key pools
    # all three, and the wrong first sample then stands for the bucket.
    gt = "3458764513820540927"
    samples = [_resp("3458764513820540928"), _resp(gt), _resp(gt)]
    assert maj_at_k([samples], [_ex(gt)], env, k=3) == 1.0


# --- maj@k: one answer written several ways ----------------------------------

def test_maj_at_k_pools_boxed_and_bare_forms_of_one_answer():
    env = make_env("math500")
    # The right answer bare, boxed, and boxed between math delimiters, against two
    # identical wrong votes. Keyed on the raw block each form has one vote and
    # '7' wins with two.
    samples = [_resp("5"), _resp("\\boxed{5}"), _resp("$\\boxed{5}$"), _resp("7"), _resp("7")]
    assert maj_at_k([samples], [_ex("5")], env, k=5) == 1.0


def test_maj_at_k_votes_on_the_box_when_prose_surrounds_it():
    env = make_env("math500")
    samples = [_resp("\\boxed{\\frac{1}{2}}"), _resp("So the value is \\boxed{\\frac{1}{2}}."),
               _resp("Hence $\\boxed{\\frac{1}{2}}$"), _resp("3"), _resp("3")]
    assert maj_at_k([samples], [_ex("\\frac{1}{2}")], env, k=5) == 1.0


def test_maj_at_k_ignores_math_delimiters_around_the_answer():
    env = make_env("math500")
    samples = [_resp("\\frac{7}{3}"), _resp("$\\frac{7}{3}$"), _resp("\\(\\frac{7}{3}\\)"),
               _resp("2"), _resp("2")]
    assert maj_at_k([samples], [_ex("\\frac{7}{3}")], env, k=5) == 1.0


def test_maj_at_k_keeps_different_boxed_answers_apart():
    env = make_env("math500")
    # Pooling notations must not pool answers: two votes for 6 beat one for 5.
    samples = [_resp("\\boxed{6}"), _resp("$\\boxed{6}$"), _resp("5")]
    assert maj_at_k([samples], [_ex("5")], env, k=3) == 0.0


# --- one call for all sets ----------------------------------------------------

def test_every_set_gets_its_own_answers_in_the_order_of_its_problems():
    """An answer that lands at another problem is graded as wrong.

    Here one set comes twice, with two budgets. So its name does not tell the answers apart.
    """
    problems = [Example(problem=f"m{i}", answer="1") for i in range(3)]
    short, long = (EvalSet("math500", make_env("math500"), problems, budget) for budget in (10, 99))
    calls = []

    def generate(prompts, budgets):
        calls.append(budgets)
        names = [prompt.split("Problem: ")[1].strip() for prompt in prompts]
        return list(zip(names, budgets))

    assert answer_in_one_call([short, long], generate) == [
        [("m0", 10), ("m1", 10), ("m2", 10)],
        [("m0", 99), ("m1", 99), ("m2", 99)],
    ]
    assert calls == [[99, 99, 99, 10, 10, 10]], "one call, the long answers first"


# --- evaluate_model: empty shard ---------------------------------------------

def test_evaluate_model_empty_shard_reports_zero_counts():
    # With eval_n < world_size a rank's shard is empty. It must report zero
    # counts (the trainer sums counts across ranks), not divide by zero.
    class _Model:
        training = False
        def eval(self): pass
        def train(self): pass

    metrics, correct, incorrect = evaluate_model(
        _Model(), None, [], make_env("gsm8k"), n=-1, device="cpu")
    assert (metrics["n"], metrics["n_correct"], metrics["n_format_ok"], metrics["n_capped"]) == (0, 0, 0, 0)
    assert metrics["accuracy_pct"] == 0.0 and metrics["format_rate_pct"] == 0.0 and metrics["avg_reward"] == 0.0
    assert metrics["reward_sum"] == 0.0 and metrics["token_sum"] == 0.0 and metrics["char_sum"] == 0.0
    assert correct == [] and incorrect == []


# --- GSM8K: an answer written as a sentence -----------------------------------
# A base model, and a MATH-trained one on some checkpoints, answers a word problem with a sentence in the
# answer block ("Sally spends a total of $32."). With no \boxed{} in the block the last number is the answer.

def test_gsm8k_sentence_answer_is_read_by_its_last_number():
    env = make_env("gsm8k")
    assert env.is_correct(_resp("Sally spends a total of $32."), _ex("32"))
    assert env.is_correct(_resp("It took Anna 7 hours to finish the puzzle."), _ex("7"))
    assert env.is_correct(_resp("The total is 1,200 dollars."), _ex("1200"))
    assert env.is_correct(_resp("She pays $12.50 in all"), _ex("12.5"))
    assert env.is_correct(_resp("The temperature is -5 degrees."), _ex("-5"))


def test_gsm8k_sentence_answer_with_another_last_number_stays_wrong():
    env = make_env("gsm8k")
    assert not env.is_correct(_resp("Pat will spend 168 dollars."), _ex("342"))
    assert not env.is_correct(_resp("Davos paid $36 for the 2 shirts."), _ex("36"))   # the reference is there, but not last
    assert not env.is_correct(_resp("Violetta will not get any change."), _ex("10"))


def test_gsm8k_boxed_answer_is_not_replaced_by_a_later_number():
    env = make_env("gsm8k")
    assert not env.is_correct(_resp("Pat spends \\boxed{168} dollars, not 342."), _ex("342"))
    assert env.is_correct(_resp("Joey is now winning by \\boxed{5} points after 2 rounds."), _ex("5"))


def test_gsm8k_last_number_is_read_inside_the_answer_block_only():
    env = make_env("gsm8k")
    assert not env.is_correct("<think>\n8 + 24 = 32\n</think>\nSally spends 32.", _ex("32"))           # no answer block
    assert not env.is_correct("<think>\n8 + 24 = 32\n</think>\n<answer>\nShe spends a lot.\n</answer>", _ex("32"))


def test_gsm8k_hyphen_between_two_numbers_is_not_a_minus_sign():
    env = make_env("gsm8k")
    assert env.is_correct(_resp("Somewhere in the range 5-7, so 7"), _ex("7"))
    assert not env.is_correct(_resp("The range is 5-7"), _ex("-7"))


def test_gsm8k_answers_of_a_list_keep_their_places():
    """The answers with a box go to other processes, and their verdicts come back later."""
    table = [
        ("\\boxed{32}", "32", True),
        ("She pays $32.", "32", True),
        ("\\boxed{31}", "32", False),
        ("31", "32", False),
        ("\\boxed{\\frac{62}{2}}", "31", True),
        ("31", "31", True),
    ]
    answers, references, verdicts = zip(*table)
    env = make_env("gsm8k")
    responses, examples = [_resp(a) for a in answers], [_ex(r) for r in references]
    assert env.is_correct_batch(responses, examples) == list(verdicts)
