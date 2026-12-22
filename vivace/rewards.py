"""Rule-based reward functions: GSM8K (numeric) and math (LaTeX-aware) families.

Flat file until 3+ envs need their own families; then `vivace/rewards/`, one
file per family.

Format rewards (`strict_format`, `soft_format`, `xmlcount`) are dataset-agnostic
across envs on the `<think>...</think><answer>...</answer>` convention.
`correctness` + `int_format` are GSM8K numeric checks; `math_correctness_reward`
is the math_verify equivalent for Hendrycks MATH / MATH-500 / AIME.

Entry points: `gsm8k_reward_batch` (five components) and `math_reward_batch`
(four, no `int`); both append `overlong` when the DAPO penalty is enabled.
"""

from __future__ import annotations

import atexit
import math
import os
import re
import signal
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from vivace.utils.processes import end_with_the_run


@dataclass
class RewardConfig:
    """Per-component reward weights."""

    correct_bonus: float = 2.0
    wrong_penalty: float = 0.0
    int_bonus: float = 0.25
    strict_format_bonus: float = 0.5
    soft_format_bonus: float = 0.25
    xmlcount_max: float = 0.25
    # DAPO §3.4 overlong soft penalty; opt-in per recipe (0.0 = off).
    # buffer = linear ramp zone before max_new_tokens.
    overlong_penalty: float = 0.0
    overlong_buffer_tokens: int = 256


DEFAULT_REWARD_CONFIG = RewardConfig()


_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
# Validly-grouped thousands numeral: 1,200 / +12,345.67 — NOT 1,2 or 12,34.
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def extract_answer(text: str) -> str:
    """Pull the contents of the last <answer>...</answer> block."""
    if "<answer>" not in text:
        return ""
    return text.split("<answer>")[-1].split("</answer>")[0].strip()


def extract_boxed(text: str) -> str | None:
    """Pull the contents of the last \\boxed{...} in `text`.

    Brace-balanced — naive regex misses nested braces (\\boxed{\\frac{1}{2}}).
    Returns None if no \\boxed{ token is present.
    """
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:i]
            depth -= 1
    return None


def to_float(x) -> Optional[float]:
    """Best-effort float coercion. Returns None on NaN/inf/garbage.

    Strips commas from validly-grouped thousands numerals ("1,200" → 1200.0):
    models write large GSM8K answers that way (int_format_reward even rewards
    the format). Invalid groupings ("1,2") stay unparseable rather than
    silently collapsing to 12.
    """
    try:
        if isinstance(x, str):
            x = x.strip()
            if _THOUSANDS_RE.match(x):
                x = x.replace(",", "")
        val = float(x)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def answer_match(gt, pred, tol: float = 1e-3) -> bool:
    """Numeric equality with tolerance. False on either-side parse failure.

    Coerces through `to_float` so comma-grouped numerals compare equal —
    keeps the reward path, Env.is_correct, and maj@k voting consistent.
    """
    gt_f, pred_f = to_float(gt), to_float(pred)
    if gt_f is None or pred_f is None:
        return False
    return abs(gt_f - pred_f) < tol


def correctness_reward(
    responses: list[str], answers: list[str], cfg: RewardConfig = DEFAULT_REWARD_CONFIG
) -> list[float]:
    """correct_bonus if extracted answer numerically matches GT, else wrong_penalty."""
    extracted = [extract_answer(r) for r in responses]
    return [
        cfg.correct_bonus if answer_match(a, e) else cfg.wrong_penalty
        for e, a in zip(extracted, answers)
    ]


_BLOCK_RE = re.compile(r"<(think|answer)>(.*?)</\1>", re.DOTALL)
_PLACEHOLDERS = ("...", "\u2026")


def copies_placeholder(text: str) -> bool:
    """True when a think or answer block holds nothing but the prompt's own placeholder.

    The system prompt shows the format as `<think>\n...\n</think>\n<answer>\n...\n</answer>`.
    Copying that back is not following the format: a 15-token response would earn every
    format component, and a weak model settles there (Qwen2.5-0.5B and Qwen3-0.6B on GSM8K,
    13 Dec 2026: reward 1.0 on all 64 responses of a step, so no gradient). Dots inside
    real text ("1 + 2 + ... + 10") are not the placeholder.
    """
    return any(m.group(2).strip() in _PLACEHOLDERS for m in _BLOCK_RE.finditer(text))


def int_format_reward(
    responses: list[str], cfg: RewardConfig = DEFAULT_REWARD_CONFIG
) -> list[float]:
    """Bonus for answers that are pure integers (signed, comma-separator allowed)."""
    return [
        cfg.int_bonus
        if extract_answer(r).lstrip("-").replace(",", "").isdigit()
        else 0.0
        for r in responses
    ]


def strict_format_reward(
    responses: list[str], cfg: RewardConfig = DEFAULT_REWARD_CONFIG
) -> list[float]:
    """Bonus for the exact <think>\\n...\\n</think>\\n<answer>\\n...\\n</answer> shape.
    The trailing newline is optional: generation ends at EOS, so it is usually absent."""
    pat = r"^<think>\n.*?\n</think>\n<answer>\n.*?\n</answer>\n?$"
    return [
        cfg.strict_format_bonus if re.match(pat, r, re.DOTALL) and not copies_placeholder(r) else 0.0
        for r in responses
    ]


def soft_format_reward(
    responses: list[str], cfg: RewardConfig = DEFAULT_REWARD_CONFIG
) -> list[float]:
    """Bonus for any well-formed think+answer pair (whitespace tolerant)."""
    pat = r"<think>.*?</think>\s*<answer>.*?</answer>"
    return [
        cfg.soft_format_bonus if re.search(pat, r, re.DOTALL) and not copies_placeholder(r) else 0.0
        for r in responses
    ]


def xmlcount_reward(
    responses: list[str], cfg: RewardConfig = DEFAULT_REWARD_CONFIG
) -> list[float]:
    """Per-tag partial credit for well-placed open/close tags. Penalises trailing junk."""
    if cfg.xmlcount_max <= 0.0:   # component switched off: no credit and no junk penalty
        return [0.0] * len(responses)
    per_tag = cfg.xmlcount_max / 4.0

    def _score(t: str) -> float:
        if copies_placeholder(t):
            return 0.0
        s = 0.0
        if t.count("<think>\n") == 1:
            s += per_tag
        if t.count("\n</think>\n") == 1:
            s += per_tag
        if t.count("\n<answer>\n") == 1:
            s += per_tag
        if t.count("\n</answer>") == 1:
            s += per_tag
            # Trailing junk after the closing tag: 0.001/char, capped at one tag's credit.
            # No closing tag (capped response) charges nothing beyond the missing credit.
            junk = len(t.split("\n</answer>", 1)[1].strip())
            s -= min(junk * 0.001, per_tag)
        return s

    return [_score(r) for r in responses]


def overlong_penalty_reward(
    response_token_counts: list[int],
    max_new_tokens: int,
    cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
) -> list[float]:
    """DAPO §3.4 soft length penalty. Linear ramp from 0 in the safe zone to
    -cfg.overlong_penalty at max_new_tokens. Returns one penalty per response."""
    if cfg.overlong_penalty <= 0.0:
        return [0.0] * len(response_token_counts)
    if cfg.overlong_buffer_tokens >= max_new_tokens:
        raise ValueError(
            f"overlong_buffer_tokens={cfg.overlong_buffer_tokens} >= max_new_tokens={max_new_tokens}: "
            "safe zone is empty, every response would be penalized")
    safe_zone = max_new_tokens - cfg.overlong_buffer_tokens
    out = []
    for n in response_token_counts:
        if n <= safe_zone:
            r = 0.0
        elif n >= max_new_tokens:
            r = -1.0
        else:
            r = -(n - safe_zone) / cfg.overlong_buffer_tokens
        out.append(cfg.overlong_penalty * r)
    return out


def gsm8k_reward_batch(
    responses: list[str],
    answers: list[str],
    cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
    response_token_counts: list[int] | None = None,
    max_new_tokens: int | None = None,
    return_components: bool = False,
) -> list[float] | tuple[list[float], dict[str, list[float]]]:
    """Sum of all reward components. Top-level GSM8K reward.

    If `cfg.overlong_penalty > 0` AND token counts + max_new_tokens are provided,
    the DAPO §3.4 soft length penalty is added as an extra component.

    With `return_components=True`, also returns a {name: per_response_list} dict
    for wandb logging.
    """
    components: dict[str, list[float]] = {
        "correct":       correctness_reward(responses, answers, cfg),
        "int":           int_format_reward(responses, cfg),
        "format_strict": strict_format_reward(responses, cfg),
        "format_soft":   soft_format_reward(responses, cfg),
        "xmlcount":      xmlcount_reward(responses, cfg),
    }
    if cfg.overlong_penalty > 0.0 and response_token_counts is not None and max_new_tokens is not None:
        components["overlong"] = overlong_penalty_reward(response_token_counts, max_new_tokens, cfg)
    totals = [sum(c[i] for c in components.values()) for i in range(len(responses))]
    return (totals, components) if return_components else totals


def gsm8k_reward_single(
    response: str,
    example,
    response_token_count: int | None = None,
    max_new_tokens: int | None = None,
) -> float:
    """Single-example variant for `Env.reward_fn`. Takes the full Example (only
    `.answer` is used today); rationale in `Env.reward_fn`."""
    tokens = [response_token_count] if response_token_count is not None else None
    return gsm8k_reward_batch(
        [response], [example.answer], DEFAULT_REWARD_CONFIG,
        response_token_counts=tokens, max_new_tokens=max_new_tokens,
    )[0]


# =============================================================================
# Math (Hendrycks MATH / MATH-500 / AIME) — LaTeX-aware verifier
# =============================================================================
# `math_verify` (HF) is sympy-backed: ~50–500 ms per LaTeX comparison. A pure
# numeric fast-path keeps AIME-style integer answers sub-millisecond and saves
# real wall-clock at eval time over 30–500 problems.

_PURE_NUM_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")
# $, \( or \[ or \boxed. The \\[2pt] between two rows of a matrix is no delimiter.
_OWN_DELIMITERS = re.compile(r"\$|(?<!\\)\\[(\[]|\\boxed")
# Punctuation before a delimiter: "$\frac{1}{2}.$" would be read as text. LaTeX's blank "\," stays.
_STOP_BEFORE_DELIMITER = re.compile(r"(?<!\\)[.,;]\s*(?=\$|\\\)|\\\])")


def _math_correct(gt: str, pred: str, tol: float = 1e-6) -> bool:
    """LaTeX-aware equivalence with a numeric short-circuit.

    Numeric short-circuit: when both sides parse cleanly as decimals, compare
    with tolerance — covers AIME's integer answers and any GSM8K-style numeric
    response without paying for sympy. Falls through to math_verify for LaTeX
    expressions (fractions, radicals, intervals, etc.) where symbolic
    equivalence is the only honest check.
    """
    if not gt or not pred:
        return False
    # A few MATH references end with a full stop or a comma: "-\frac{5}{3}."
    gt_s, pred_s = gt.strip().rstrip(".,;"), pred.strip()
    if _PURE_NUM_RE.match(gt_s) and _PURE_NUM_RE.match(pred_s):
        # Decimal, not float: integers past 2**53 must not round onto each other.
        return abs(Decimal(gt_s) - Decimal(pred_s)) < Decimal(str(tol))
    try:
        from math_verify import parse, verify

        def _parse(s: str):
            # math_verify's extraction expects delimited math ($...$, \boxed{}).
            # Dataset ground truths and most <answer> contents are BARE LaTeX,
            # where extraction misfires: \sqrt{2} -> [] and 2\sqrt{3} -> [2]
            # (leading-number grab). So they are wrapped in $...$.
            # Input with its own delimiters is read as it is: a box first, else
            # the last formula or number. Wrapped once more, all of
            # "\(x\) is \(4\)" would be read as one formula, which equals nothing.
            # It is wrapped only if that finds nothing ("\$3.54").
            own = parse(_STOP_BEFORE_DELIMITER.sub("", s)) if _OWN_DELIMITERS.search(s) else []
            return own or parse(f"${s}$")

        return bool(verify(_parse(gt_s), _parse(pred_s)))
    except Exception:
        # math_verify throws on adversarial LaTeX or hangs sympy on rare
        # inputs; treat any exception as "not equivalent" rather than
        # poisoning the reward signal.
        return False


# --- Parallel LaTeX verification ---------------------------------------------
# math_verify's parse/verify carry built-in 5 s signal timeouts, so one pair needs
# at most about 25 s. Batch paths fan LaTeX pairs out to a small persistent fork
# pool (<=8 workers); numeric pairs never leave the calling process. A signal
# cannot always stop a worker, so the pool has a limit of its own.

VERIFY_LIMIT_S = 30.0  # a pair without a verdict for this long is in a worker that hangs
_VERIFY_POOL = None


def _warm_worker():
    # Pre-import the sympy stack so a worker's first task doesn't pay for it.
    import math_verify  # noqa: F401


def _start_worker():
    """What each worker does first."""
    end_with_the_run()
    # Ctrl-C reaches every process in the terminal. The run answers it and ends its workers, so
    # their error messages do not hide its own.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _warm_worker()


def _make_pool():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    # fork: cheap workers that inherit the loaded modules. They run pure
    # sympy and never touch CUDA, so forking a CUDA-initialized parent is
    # fine (DataLoader-worker contract) — but fork from a process with many
    # live threads risks child deadlocks, hence warm_verify_pool() below.
    return ProcessPoolExecutor(
        max_workers=min(8, os.cpu_count() or 1),
        mp_context=mp.get_context("fork"),
        initializer=_start_worker,
    )


def warm_verify_pool() -> None:
    """Create the verify pool eagerly. The trainer calls this at init, BEFORE
    vLLM / NCCL / wandb spawn their threads — forking from a (nearly)
    single-threaded process is the safe window."""
    global _VERIFY_POOL
    if _VERIFY_POOL is None:
        _VERIFY_POOL = _make_pool()
        # ProcessPoolExecutor starts no process until the first submit (with the fork
        # context it then launches all of them). Without this the fork happened at the
        # first LaTeX pair, i.e. after CUDA init and the vLLM / NCCL / wandb threads.
        _VERIFY_POOL.submit(_warm_worker).result()


@atexit.register  # after a Ctrl-C while they start, Python would wait for them
def _kill_workers() -> None:
    """Also one that hangs."""
    if _VERIFY_POOL is not None:
        for worker in list(_VERIFY_POOL._processes.values()):
            worker.kill()


def _restart_verify_pool() -> None:
    """Kill the workers and take new ones."""
    global _VERIFY_POOL
    _kill_workers()
    _VERIFY_POOL = _make_pool()


def _verify_in_pool(pairs: list[tuple[str, str]]) -> list[bool]:
    """Check LaTeX pairs in the workers. A pair that hangs or kills its worker counts as wrong.

    Such a pair must not stop the training step, and it is never checked in this process. When a
    worker dies, every pair in the pool loses its verdict and nothing says which one it was, so
    the rest is checked one at a time.
    """
    from concurrent.futures.process import BrokenProcessPool

    out, left, one_at_a_time = [False] * len(pairs), list(range(len(pairs))), False
    while left:
        batch = left[:1] if one_at_a_time else list(left)
        try:
            jobs = [_VERIFY_POOL.submit(_math_correct, *pairs[i]) for i in batch]
            for i, job in zip(batch, jobs):
                out[i] = bool(job.result(timeout=VERIFY_LIMIT_S))
                left.pop(0)
        except (TimeoutError, BrokenProcessPool) as error:
            _restart_verify_pool()
            if isinstance(error, BrokenProcessPool) and not one_at_a_time:
                one_at_a_time = True  # the first one left may be innocent: ask again
            else:
                bad = pairs[left.pop(0)]
                print(f"[reward] no verdict, so it counts as wrong: {bad!r:.300}", flush=True)
        except BaseException:  # Ctrl-C: the run does not wait for the pairs that are left
            _restart_verify_pool()
            raise
    return out


def math_correct_batch(gts: list[str], preds: list[str]) -> list[bool]:
    """Vectorized `_math_correct`: numeric pairs short-circuit inline, LaTeX
    pairs verify in parallel on the process pool."""
    out: list[bool] = [False] * len(gts)
    pool_idx: list[int] = []
    pool_pairs: list[tuple[str, str]] = []
    for i, (gt, pred) in enumerate(zip(gts, preds)):
        g, p = (gt or "").strip(), (pred or "").strip()
        if not g or not p:
            continue
        if _PURE_NUM_RE.match(g) and _PURE_NUM_RE.match(p):
            out[i] = _math_correct(g, p)
        else:
            pool_idx.append(i)
            pool_pairs.append((g, p))
    if pool_pairs:
        warm_verify_pool()
        for i, ok in zip(pool_idx, _verify_in_pool(pool_pairs)):
            out[i] = ok
    return out


# In "5-7" the minus sign follows a digit. So the last number there is 7 and not -7.
_NUMBER_IN_TEXT = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?")


def check_numbers(gts: list[str], preds: list[str]) -> list[bool]:
    """Which answers are right in the test of GSM8K.

    The answer is what stands in the <answer> block. If it has a \\boxed{}, only the last box
    counts. Else it is right when all of it is the number, or when its last number is: "Sally spends
    a total of $32." A model that learned on MATH writes such boxes and sentences.
    """
    boxes = [extract_boxed(pred) for pred in preds]
    # str, because old files of saved answers hold the reference as a float.
    boxes_right = math_correct_batch([str(gt) for gt in gts], [box or "" for box in boxes])
    right = []
    for gt, pred, box, box_right in zip(gts, preds, boxes, boxes_right):
        numbers = _NUMBER_IN_TEXT.findall(pred)
        last = numbers[-1].rstrip(",") if numbers else ""
        text_right = answer_match(gt, pred) or answer_match(gt, last)
        right.append(text_right if box is None else box_right)
    return right


def math_correctness_reward(
    responses: list[str], answers: list[str], cfg: RewardConfig = DEFAULT_REWARD_CONFIG
) -> list[float]:
    """correct_bonus on math_verify equivalence; wrong_penalty otherwise.
    Batched through the verify pool — LaTeX comparisons run in parallel."""
    extracted = [extract_answer(r) for r in responses]
    flags = math_correct_batch(answers, extracted)
    return [cfg.correct_bonus if ok else cfg.wrong_penalty for ok in flags]


def math_reward_batch(
    responses: list[str],
    answers: list[str],
    cfg: RewardConfig = DEFAULT_REWARD_CONFIG,
    response_token_counts: list[int] | None = None,
    max_new_tokens: int | None = None,
    return_components: bool = False,
) -> list[float] | tuple[list[float], dict[str, list[float]]]:
    """Sum of correctness + format components. Skips int_format (GSM8K-specific).

    If `cfg.overlong_penalty > 0` AND token counts + max_new_tokens are provided,
    the DAPO §3.4 soft length penalty is added as an extra component.

    With `return_components=True`, also returns a {name: per_response_list} dict
    for wandb logging.
    """
    components: dict[str, list[float]] = {
        "correct":       math_correctness_reward(responses, answers, cfg),
        "format_strict": strict_format_reward(responses, cfg),
        "format_soft":   soft_format_reward(responses, cfg),
        "xmlcount":      xmlcount_reward(responses, cfg),
    }
    if cfg.overlong_penalty > 0.0 and response_token_counts is not None and max_new_tokens is not None:
        components["overlong"] = overlong_penalty_reward(response_token_counts, max_new_tokens, cfg)
    totals = [sum(c[i] for c in components.values()) for i in range(len(responses))]
    return (totals, components) if return_components else totals


def math_reward_single(
    response: str,
    example,
    response_token_count: int | None = None,
    max_new_tokens: int | None = None,
) -> float:
    """Single-example variant for `Env.reward_fn`. Hendrycks MATH / MATH-500 / AIME."""
    tokens = [response_token_count] if response_token_count is not None else None
    return math_reward_batch(
        [response], [example.answer], DEFAULT_REWARD_CONFIG,
        response_token_counts=tokens, max_new_tokens=max_new_tokens,
    )[0]
