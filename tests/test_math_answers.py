r"""Which answers count as right on MATH. Every line is a pair: the reference, the <answer> block.

The tables pin what `_math_correct` and math_verify do together, so an upgrade of math_verify that
moves the scores shows up here. Add the exact strings of any wrong verdict you find.
"""

import pytest

from vivace.rewards import math_correct_batch

RIGHT = [
    # a sentence with formulas: the last one counts, and a box counts before any other formula
    ("4", r"The value of \(x\) is \(4\)."),
    (r"\sqrt{5}", r"The radius of the tank is $\sqrt{5}$ meters."),
    (r"\frac{3}{4}", r"The probability is \( \frac{3}{4} \)."),
    ("(2,3)", r"The point is \( (2, 3) \)."),
    ("6", r"The sum of all values is $6$."),
    ("600", r"When $y = 3$, $x = 600$."),
    ("42", r"Thus \boxed{\$42} dollars."),
    ("5", r"Joey is now winning by \boxed{5} points after 2 rounds."),
    ("9:24", r"They will meet again at \boxed{9:24}."),
    # one formula in its own delimiters
    (r"\frac{11+9a}{20}", r"\[\frac{11+9a}{20}\]"),
    ("x^3+3x-6", r"\[ x^3 + 3x - 6 \]"),
    (r"(0,9) \cup (9,36)", r"\((0, 9) \cup (9, 36)\)"),
    (r"2\sqrt{3}", r"\[ 2\sqrt{3} \]"),
    ("5", r"\boxed{5}"),
    ("5", "$5$"),
    ("70", r"$70\%$"),
    # punctuation before or after the closing delimiter; LaTeX's blank "\," is no punctuation
    (r"2\sqrt{3}", r"$2\sqrt{3}\,$"),
    (r"\frac{1}{2}", r"$\frac{1}{2}.$"),
    ("x^2+1", r"The polynomial is \[ x^2 + 1. \]"),
    ("5", r"\(5\)."),
    # the reference ends with a full stop
    (r"-\frac{5}{3}.", r"$-\frac{5}{3}$"),
    # no delimiters
    (r"\frac{14}{3}", r"\frac{14}{3}"),
    (r"2\sqrt{3}", r"2\sqrt{3}"),
    (r"\sqrt{2}", r"\sqrt{2}"),
    ("7", "x = 7"),
    ("1200", "The total is 1,200 dollars."),
    ("32", "Sally spends a total of $32."),
    (r"\$3.54", "3.54"),
    # the same value written in another way
    ("18000", "18,000.00"),
    ("0.05", r"5\%"),
    (r"\frac{1}{2}", "0.5"),
    (r"\sqrt{12}", r"2\sqrt{3}"),
    ("13,14,18", "18, 14, 13"),
]

WRONG = [
    ("72", "71"),
    ("12", "1,2"),
    (r"\frac{14}{3}", r"\frac{14}{5}"),
    ("2", "sqrt(2)"),
    ("13,14,18", "13, 14"),
    ("4", r"The value of \(x\) is \(5\)."),
    ("5", ""),
    # an earlier number does not count, so that an answer cannot hold two guesses
    ("5", r"5 \[4\]"),
    ("42", r"First \boxed{42}, finally \boxed{41}."),
    ("342", r"Pat spends \boxed{168} dollars, not 342."),
    # the \\[2pt] between two rows of a matrix does not begin a formula
    ("2", r"\begin{pmatrix} 1 \\[2pt] 2 \end{pmatrix}"),
]

# Wrong verdicts that are known and left alone, with what the check says today. If a new version of
# math_verify or a change of ours repairs one, move it to the table where it belongs.
KNOWN = [
    # what an answer holds before it gets to the result: the question, or a calculation
    ("9901", "Compute $99^2+99+1$ in your head.", True),
    ("5", "2+3", True),
    # a number in the words after the formula, or a formula after the number that is meant
    ("36", "Davos paid $36 for the 2 shirts.", False),
    ("11", r"There are 11 integer values of \( x \)", False),
    # one list in two formulas; a comma before a dollar sign; a formula over several lines
    ("4,5", "$4$, $5$", False),
    ("25", "After 3 hours, $25 is left.", False),
    (r"2\sqrt{3}", "$\n2\\sqrt{3}\n$", False),
    # no delimiters
    ("100000", "10^5 = 100,000", False),
    (r"\frac{3}{2}", "1 1/2", False),
    ("4", "4 inches per second", False),
    # letters after a number are read as units, and the base of a number is dropped
    ("3", "3c", True),
    ("101_2", "101_3", True),
    # numbers are compared to the sixth decimal
    ("0.0000672", "0.0000676", True),
]


def judged(rows):
    """The rows with the verdict of the check as their last entry."""
    references, answers = [row[0] for row in rows], [row[1] for row in rows]
    return list(zip(references, answers, math_correct_batch(references, answers)))


@pytest.mark.parametrize("pairs, right", [(RIGHT, True), (WRONG, False)], ids=["right", "wrong"])
def test_verdicts(pairs, right):
    assert [row for row in judged(pairs) if row[2] != right] == []


def test_known_wrong_verdicts_have_not_changed():
    assert judged(KNOWN) == KNOWN
