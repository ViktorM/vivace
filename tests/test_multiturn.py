"""Tests for the rollout with several turns, in which the model calls a tool. Written before the code.

What a rollout with several turns is
------------------------------------
The model writes until it asks for the tool. The result of the tool is put into the
text, and the model writes on from there. One such stretch of writing is a turn.

Who writes what
---------------
The functions under test are stubs in `vivace/rollout/multiturn.py`. Viktor writes them.

How the tests report
--------------------
- Until a function is written, its tests report as "xfailed", and the suite stays green.
- A wrong implementation fails in the normal way. Only two errors are excused:
  NotImplementedError and a missing function.
- To see what is left, with tracebacks:

      pytest tests/test_multiturn.py --runxfail

What stands in for the model
----------------------------
The tests need no model and no GPU.

- `ScriptedWorker` stands in for `VLLMRolloutWorker`. It ends a turn the way vLLM 0.32
  does (v1/engine/detokenizer.py):
    - The returned token ids run through the token that completes the stop string.
    - The returned text is cut before the stop string, or just after it when
      include_stop_str_in_output is set.
  So the text of a turn is not what decoding its token ids gives. This was confirmed on
  Qwen2.5-0.5B on 30 Nov 2026.
- `ToyTokenizer` merges characters across the boundary between two turns, as BPE
  vocabularies do.
"""

import re
from types import SimpleNamespace

import pytest
import torch

from vivace.algos.policy_gradient import build_response_mask
from vivace.envs.base import Example
from vivace.envs.multiturn_base import MultiTurnEnv, ToolCall, Trajectory, Turn
from vivace.rollout import multiturn as mt

pytestmark = pytest.mark.xfail(
    raises=(NotImplementedError, ImportError), strict=False,
    reason="yours to write: vivace/rollout/multiturn.py and the trainer-side mask",
)

EXAMPLE = Example(problem="What is 2+3?", answer="5")


# --- stand-ins ----------------------------------------------------------------

class ToyTokenizer:
    """Greedy longest match: one id per character, plus two merged tokens.

    The merged tokens make joined text tokenize differently from the same pieces
    tokenized one by one, and let a token overshoot a closing tag.
    """

    BOS, EOS = 0, 1
    MERGED = {"><": 2, ">\n": 3}
    bos_token_id, eos_token_id, pad_token_id = BOS, EOS, EOS

    def __init__(self, bos: bool = False):
        self.bos = bos   # True: prepends BOS unless add_special_tokens=False (Qwen has no BOS)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            pair = text[i:i + 2]
            ids.append(self.MERGED[pair] if pair in self.MERGED else ord(text[i]) + 10)
            i += 2 if pair in self.MERGED else 1
        return ([self.BOS] if self.bos and add_special_tokens else []) + ids

    def __call__(self, text: str, add_special_tokens: bool = True, **_):
        ids = self.encode(text, add_special_tokens)
        return SimpleNamespace(input_ids=ids, attention_mask=[1] * len(ids))

    def decode(self, ids, **_) -> str:
        merged = {i: s for s, i in self.MERGED.items()}
        return "".join("" if t in (self.BOS, self.EOS) else merged.get(t) or chr(t - 10)
                       for t in ids)


class ScriptedWorker:
    """Stands in for VLLMRolloutWorker; same `generate` arguments and return shape.

    `policy(context_text, variant) -> str` is everything the model would write
    next; `variant` is seed + index within `n`, so one seed and n=1 always gives
    the same text, as in vLLM.
    """

    def __init__(self, tok: ToyTokenizer, policy):
        self.tok, self.policy = tok, policy
        self.calls: list[dict] = []     # the keyword arguments of each generate() call
        self.samples: list[tuple] = []  # (context ids, completion ids), one per completion
        self.texts: list[str] = []      # the text returned with each completion

    def generate(self, prompts=None, prompt_token_ids=None, temperature=0.7, top_p=0.95,
                 top_k=-1, max_tokens=1024, n=8, logprobs=None, seed=None,
                 stop=None, include_stop_str_in_output=False, **extra):
        self.calls.append({"max_tokens": max_tokens, "n": n, "seed": seed, "stop": stop, **extra})
        if prompt_token_ids is None:   # vLLM tokenizes a text prompt itself
            prompt_token_ids = [self.tok.encode(p) for p in prompts]
        stop = [stop] if isinstance(stop, str) else list(stop or ())
        requests = []
        for ctx in prompt_token_ids:
            outs = [self._complete(list(ctx), (seed or 0) + j, max_tokens, stop,
                                   include_stop_str_in_output) for j in range(n)]
            requests.append(SimpleNamespace(prompt_token_ids=list(ctx), outputs=outs))
        return requests, [[o.text for o in r.outputs] for r in requests]

    def _complete(self, ctx, variant, max_tokens, stop, include_stop):
        tok = self.tok
        planned = tok.encode(self.policy(tok.decode(ctx), variant), add_special_tokens=False)
        text, kept, stop_reason = "", [], None
        for t in (planned + [tok.EOS])[:max_tokens]:
            kept.append(t)
            text += tok.decode([t])
            hit = next((s for s in stop if s in text), None)
            if hit is not None:   # ids keep the whole token; only the text is cut
                text = text[:text.index(hit) + (len(hit) if include_stop else 0)]
                stop_reason = hit
                break
        self.samples.append((ctx, kept))
        self.texts.append(text)
        finished = stop_reason is not None or kept[-1] == tok.EOS
        return SimpleNamespace(text=text, token_ids=kept, stop_reason=stop_reason,
                               finish_reason="stop" if finished else "length")


class CalcEnv(MultiTurnEnv):
    """Smallest tool env: one `<calc>` tool, exact-match reward on `<answer>`."""

    name = "calc-test"
    tool_stop_strings = ("</calc>",)
    max_new_tokens_per_turn = 64
    max_total_tokens = 256
    max_turns = 4

    def load_split(self, split):
        return [EXAMPLE]

    def format_prompt(self, example):
        return f"Q: {example.problem}\nA: "

    @property
    def reward_fn(self):
        return lambda response, example, *a, **k: float(
            f"<answer>{example.answer}</answer>" in response)

    @property
    def tool_registry(self):
        return {"calc": lambda args: {"2+3": "5"}.get(args.strip(), "Error: unknown")}

    def parse_tool_call(self, partial_response):
        # Accepts the text with or without the closing tag (include_stop_str_in_output).
        m = re.search(r"<calc>([^<]*)(?:</calc>)?$", partial_response)
        return ToolCall("calc", m.group(1), m.start(), m.end()) if m else None

    def is_done(self, traj):
        said = [t.text for t in traj.turns if t.role == "assistant"]
        return bool(said) and "<answer>" in said[-1]


def one_call_then_answer(context: str, variant: int) -> str:
    if "<result>" not in context:
        # The token that completes "</calc>" is ">\n": the ids overshoot the tag.
        return "2+3 is <calc>2+3</calc>\nnever sampled"
    return f" so <answer>{5 + variant}</answer>"


def call_then_open_the_result_tag(context: str, variant: int) -> str:
    # Seen on Qwen2.5-0.5B with vLLM 0.32 (30 Nov 2026): after examples that read
    # "</calc><result>", the token completing the stop string was "><" in 247 of 248
    # samples, so the returned ids already hold the "<" of the next tag.
    if "<result>" not in context:
        return "2+3 is <calc>2+3</calc><result>9</result> never sampled"
    return f" so <answer>{5 + variant}</answer>"


def answer_at_once(context: str, variant: int) -> str:
    return f"it is <answer>{5 + variant}</answer>"


def call_forever(context: str, variant: int) -> str:
    return "again <calc>2+3</calc>"


def run(policy, n=1, seed=0, env=None):
    tok = ToyTokenizer()
    worker = ScriptedWorker(tok, policy)
    outs = mt.rollout_multiturn(env or CalcEnv(), EXAMPLE, vllm_worker=worker,
                                tokenizer=tok, n=n, seed=seed)
    return outs, worker, tok


# --- helpers (pure) -----------------------------------------------------------

def test_tool_output_is_wrapped_and_carries_no_special_tokens():
    tok = ToyTokenizer(bos=True)
    ids = mt.tokenize_tool_output("5", tok)
    assert "<result>5</result>" in tok.decode(ids)
    assert tok.BOS not in ids and tok.EOS not in ids   # mid-trajectory tokens


def test_response_arrays_mask_generated_tokens_only():
    traj = Trajectory(example=EXAMPLE, prompt="p", prompt_token_ids=[50, 51], turns=[
        Turn("assistant", "a <calc>2+3", [11, 12, 13]),
        Turn("tool", "5", [21, 22]),
        Turn("assistant", "<answer>5</answer>", [14]),
    ])
    ids, mask, text = mt.build_response_arrays(traj)
    assert ids == [11, 12, 13, 21, 22, 14]   # trajectory order, no prompt
    assert mask == [1, 1, 1, 0, 0, 1]
    assert text == "a <calc>2+3<answer>5</answer>"   # the model's words; not the tool's


# --- the rollout loop ---------------------------------------------------------

def test_each_turn_is_sampled_from_the_ids_the_trainer_scores():
    # The trainer's forward runs on prompt ids + response ids. Every turn must
    # have been sampled from exactly that prefix, and its tokens must follow it.
    (out,), worker, tok = run(one_call_then_answer)
    stored = out.prompt_token_ids + out.response_token_ids
    assert len(worker.samples) == 2
    for context, completion in worker.samples:
        seen = context + completion
        assert tok.decode(seen) == tok.decode(stored[:len(seen)])   # readable when it fails
        assert seen == stored[:len(seen)]
    assert len(stored) == len(seen)   # nothing after the last sampled token


def test_mask_is_zero_exactly_on_the_tool_output():
    (out,), worker, tok = run(one_call_then_answer)
    assert len(out.response_mask) == len(out.response_token_ids)
    sampled = [t for t, m in zip(out.response_token_ids, out.response_mask) if m == 1]
    inserted = [t for t, m in zip(out.response_token_ids, out.response_mask) if m == 0]
    assert sampled == [t for _, completion in worker.samples for t in completion]
    assert "<result>5</result>" in tok.decode(inserted)


def test_tool_result_continues_from_what_the_stop_token_already_wrote():
    # Appending "<result>..." after ids that end in "><" gives "</calc><<result>".
    (out,), _, tok = run(call_then_open_the_result_tag)
    trajectory = tok.decode(out.response_token_ids)
    assert re.search(r"</calc>\s*<result>5</result>", trajectory), trajectory
    assert out.terminal_reward == 1.0


def test_reward_reads_what_the_model_wrote_and_nothing_else():
    (out,), worker, _ = run(one_call_then_answer)
    assert out.response_text == "".join(worker.texts)   # the tool's output is not in it
    assert out.terminal_reward == 1.0
    assert out.n_turns == 2
    assert out.truncated_by_budget is False


def test_every_turn_stops_at_the_tool_tag_within_the_turn_budget():
    env = CalcEnv()
    _, worker, _ = run(one_call_then_answer, env=env)
    for call in worker.calls:
        assert "</calc>" in (call["stop"] or ())
        assert call["max_tokens"] <= env.max_new_tokens_per_turn


def test_without_a_tool_call_the_output_is_the_single_turn_completion():
    (out,), worker, tok = run(answer_at_once)
    (context, completion), = worker.samples   # one call to the engine
    assert out.prompt_token_ids == context == tok.encode(CalcEnv().format_prompt(EXAMPLE))
    assert out.response_token_ids == completion
    assert out.response_mask == [1] * len(completion)
    assert out.response_text == "it is <answer>5</answer>"
    assert (out.n_turns, out.terminal_reward) == (1, 1.0)


def test_group_members_are_sampled_independently():
    # One seed reused for every member gives n identical trajectories and a zero advantage.
    outs, _, _ = run(one_call_then_answer, n=2, seed=7)
    assert len(outs) == 2
    assert outs[0].response_text != outs[1].response_text


def test_rollout_ends_at_max_turns_and_says_it_was_truncated():
    env = CalcEnv()
    env.max_turns = 3
    (out,), worker, _ = run(call_forever, env=env)
    assert out.n_turns == 3
    assert len(worker.samples) == 3
    assert out.truncated_by_budget is True


# --- trainer side: the mask at target positions -------------------------------
# The trainer builds mb["mask"] with build_response_mask(plen, seq_len, lengths):
# fp32 [B, seq_len - 1], target index t scoring full_ids[t + 1]. A tool rollout
# needs the same tensor from per-token masks. The name, place and signature
# below are a proposal (mirroring build_response_mask); change the import and
# the calls to whatever you write. The two expected tensors are the contract.

def test_token_mask_sits_on_the_targets_of_generated_tokens():
    from vivace.algos.policy_gradient import build_token_mask
    # full_ids = [p p p | a a t t a | pad pad]: three prompt ids, then the response
    mask = build_token_mask(3, 10, [[1, 1, 0, 0, 1]])
    assert mask.tolist() == [[0, 0, 1, 1, 0, 0, 1, 0, 0]]


def test_token_mask_without_tool_tokens_is_the_single_turn_mask():
    from vivace.algos.policy_gradient import build_token_mask
    lengths = [5, 2, 7]
    got = build_token_mask(4, 12, [[1] * n for n in lengths])
    want = build_response_mask(4, 12, torch.tensor(lengths))
    assert got.dtype == want.dtype
    assert torch.equal(got, want)
