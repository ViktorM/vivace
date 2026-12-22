"""Micro-batches should carry no column that is padding in every row.

A rollout pads every prompt to the longest prompt of the whole step and every
response to the longest response sampled for that micro-batch, including the
prompts the top-B filter then drops. The rows that are kept are narrower. The
forward and backward passes run over every column, so each such column costs
time and changes nothing in the loss.
"""
import types

import numpy as np
import torch

from vivace.algos.policy_gradient import build_response_mask, compute_token_logprobs
from vivace.algos.types import RLConfig

PAD = 0


def _wide_batch():
    """3 rows, prompts left-padded to 5, responses right-padded to 7.

    Leading pads are 3, 2, 4, so 2 columns are padding in every row on the left.
    Response lengths are 4, 1, 2, so 3 columns are padding in every row on the right.
    """
    plen, resp_w = 5, 7
    prompt_real = [[11, 12], [13, 14, 15], [16]]
    resp_real = [[21, 22, 23, 24], [25], [26, 27]]
    rows = [[PAD] * (plen - len(p)) + p + r + [PAD] * (resp_w - len(r))
            for p, r in zip(prompt_real, resp_real)]
    return torch.tensor(rows), plen, torch.tensor([len(r) for r in resp_real])


def test_trim_cuts_exactly_the_columns_that_are_padding_in_every_row():
    from vivace.algos.policy_gradient import trim_shared_padding

    full_ids, plen, resp_lens = _wide_batch()
    trimmed, new_plen = trim_shared_padding(full_ids, plen, resp_lens, PAD)

    assert new_plen == 3                        # 5 minus the 2 shared leading pads
    assert trimmed.shape == (3, 3 + 4)          # longest prompt + longest response
    assert torch.equal(trimmed, full_ids[:, 2:9])
    assert (full_ids[:, :2] == PAD).all() and (full_ids[:, 9:] == PAD).all()
    assert not (trimmed == PAD).all(dim=0).any()


def test_trim_leaves_a_batch_with_nothing_to_cut_unchanged():
    from vivace.algos.policy_gradient import trim_shared_padding

    full_ids = torch.tensor([[11, 12, 21, 22], [PAD, 13, 23, PAD]])
    trimmed, new_plen = trim_shared_padding(full_ids, 2, torch.tensor([2, 1]), PAD)

    assert new_plen == 2
    assert torch.equal(trimmed, full_ids)


def test_trim_keeps_one_prompt_column_when_every_prompt_token_equals_the_pad_id():
    """build_response_mask starts the response at target index plen - 1, so plen must stay >= 1."""
    from vivace.algos.policy_gradient import trim_shared_padding

    full_ids = torch.tensor([[PAD, PAD, 21, 22], [PAD, PAD, 23, PAD]])
    trimmed, new_plen = trim_shared_padding(full_ids, 2, torch.tensor([2, 1]), PAD)

    assert new_plen == 1
    assert torch.equal(trimmed, full_ids[:, 1:])


def test_trimmed_batch_gives_the_same_log_probs_on_the_response_tokens():
    """The loss reads log-probs only where the response mask is 1. Those must not move."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from vivace.algos.policy_gradient import trim_shared_padding

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )).eval()
    full_ids, plen, resp_lens = _wide_batch()
    trimmed, new_plen = trim_shared_padding(full_ids, plen, resp_lens, PAD)
    lead = plen - new_plen

    with torch.no_grad():
        logp_wide, mask_wide, _ = compute_token_logprobs(
            model, full_ids, plen, pad_token_id=PAD, response_lengths=resp_lens)
        logp_trim, mask_trim, _ = compute_token_logprobs(
            model, trimmed, new_plen, pad_token_id=PAD, response_lengths=resp_lens)

    cols = slice(lead, lead + trimmed.shape[1] - 1)     # the target columns that survive the trim
    assert torch.equal(mask_trim, mask_wide[:, cols])
    assert mask_wide.sum() == mask_trim.sum() == resp_lens.sum()    # no response token was cut
    on = mask_trim.bool()
    assert torch.allclose(logp_trim[on], logp_wide[:, cols][on], atol=1e-5)


# --- the trainer's rollout ---------------------------------------------------
SHORT, LONG = 5, 6      # first prompt token; it decides how long the sampled responses are


class _Tokenizer:
    """A prompt is a string of integers. Batches are left-padded, as the HF tokenizer is set up to do."""
    pad_token_id = PAD

    def __call__(self, prompts, return_tensors="pt", padding=True):
        ids = [[int(t) for t in p.split()] for p in prompts]
        width = max(len(i) for i in ids)
        return types.SimpleNamespace(input_ids=torch.tensor([[PAD] * (width - len(i)) + i for i in ids]))


class _Env:
    def format_prompt(self, ex):
        return " ".join([str(ex["kind"])] * ex["prompt_tokens"])

    def reward_breakdown(self, responses, examples, response_token_counts=None, max_new_tokens=None):
        return [1.0 if r == "hit" else 0.0 for r in responses], {}


class _Worker:
    """Stands in for vLLM. SHORT prompts get responses of 3 and 2 tokens, one of them right
    (reward spread 1, so the top-B filter keeps them). LONG prompts get two wrong 9-token responses."""
    colocated = False

    def generate(self, prompt_token_ids, n, **sampling):
        outs = []
        for ids in prompt_token_ids:
            if ids[0] == SHORT:
                comps = [([31, 32, 33], "hit"), ([34, 35], "miss")]
            else:
                comps = [([36] * 9, "miss"), ([37] * 9, "miss")]
            assert len(comps) == n
            outs.append(types.SimpleNamespace(
                outputs=[types.SimpleNamespace(token_ids=t, text=s) for t, s in comps]))
        return outs, None


def _rollout_microbatches(seed):
    from tests.test_updates_per_call import plain_values_of_the_real_init
    from vivace.train.trainer import Trainer, TrainerConfig

    rl = RLConfig(loss_type="grpo", adv_type="grpo", batch_size=1, group_size=2,
                  grad_accum_steps=2, adaptive_sampling=True, oversample_factor=2.0,
                  kl_coef=0.0, max_new_tokens=16)
    t = object.__new__(Trainer)                 # rollout_phase only; no model, no GPU, no vLLM
    t.cfg, t.step = TrainerConfig(rl=rl, num_steps=1), 0
    t.__dict__.update(plain_values_of_the_real_init(t.cfg))
    t.rl_cfg = rl
    t.device = torch.device("cpu")
    t.tokenizer, t.env, t.rollout_worker = _Tokenizer(), _Env(), _Worker()
    # Four prompts, every one drawn each step: two per micro-batch, one of the two kept.
    t.train_data = [{"kind": SHORT, "prompt_tokens": 2}, {"kind": SHORT, "prompt_tokens": 3},
                    {"kind": LONG, "prompt_tokens": 4}, {"kind": LONG, "prompt_tokens": 9}]
    np.random.seed(seed)
    return t.rollout_phase()


def test_rollout_microbatches_carry_no_column_that_is_padding_in_every_row():
    for seed in range(6):       # different pairings of the four prompts into the two micro-batches
        for mb in _rollout_microbatches(seed):
            ids, plen, resp_lens = mb["full_ids"], mb["plen"], mb["response_lengths"]
            assert not (ids == PAD).all(dim=0).any(), f"seed {seed}: all-pad column in\n{ids}"
            assert ids.shape[1] == plen + int(resp_lens.max())
            assert mb["mask"].shape == (ids.shape[0], ids.shape[1] - 1)
            for row, n in zip(ids, resp_lens.tolist()):      # the response still starts at plen
                assert (row[plen:plen + n] > 30).all() and (row[:plen] < 30).all()
            assert mb["token_count"].tolist() == resp_lens.tolist()
