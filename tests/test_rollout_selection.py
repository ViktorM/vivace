"""Trainer.rollout_phase keeps the prompt groups that rl.selection_scope asks for.

Runs the real rollout_phase on CPU against a scripted rollout worker, tokenizer and
env, so it checks the trainer's wiring: which prompts are kept, and that every kept
row still carries its own prompt, response, reward and length.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vivace.algos.types import RLConfig
from vivace.train.trainer import Trainer

N_PROMPTS, G, ACCUM = 16, 4, 8          # 16 sampled, 8 trained on, one prompt a micro-batch
PROMPT_TOK, RESP_TOK, IDX_TOK, FILL_TOK = 10, 1000, 2000, 5


def spread_of(pid: int) -> float:
    return 0.2 * pid                     # all different: 0.0, 0.2, ..., 3.0


def reward_of(pid: int, j: int) -> float:
    return [0.0, spread_of(pid), spread_of(pid) / 2, 0.0][j]


class ScriptedTokenizer:
    pad_token_id = 0

    def __call__(self, prompts, return_tensors="pt", padding=True):
        rows = [[PROMPT_TOK + int(p.split("#")[1])] * (1 + int(p.split("#")[1]) % 3) for p in prompts]
        plen = max(map(len, rows))
        return SimpleNamespace(input_ids=torch.tensor([[0] * (plen - len(r)) + r for r in rows]))


class ScriptedWorker:
    colocated = False

    def __init__(self):
        self.sampled = []                # prompt ids in the order the trainer sampled them

    def generate(self, prompt_token_ids, n, **sampling):
        outs = []
        for ids in prompt_token_ids:
            pid = ids[0] - PROMPT_TOK
            self.sampled.append(pid)
            outs.append(SimpleNamespace(outputs=[
                SimpleNamespace(token_ids=[RESP_TOK + pid, IDX_TOK + j] + [FILL_TOK] * (j % 3), text=f"p{pid}r{j}")
                for j in range(n)]))
        return outs, None


class ScriptedEnv:
    def format_prompt(self, pid):
        return f"prompt#{pid}"

    def reward_breakdown(self, responses, examples, **_):
        rewards = [reward_of(*map(int, r[1:].split("r"))) for r in responses]
        return rewards, {"correct": list(rewards)}


def rollout(scope: str):
    np.random.seed(0)
    rl = RLConfig(batch_size=1, group_size=G, grad_accum_steps=ACCUM, adv_type="rloo", kl_coef=0.0,
                  adaptive_sampling=True, oversample_factor=2.0, min_reward_spread=0.5,
                  max_new_tokens=8, selection_scope=scope)
    worker = ScriptedWorker()
    trainer = SimpleNamespace(cfg=SimpleNamespace(rl=rl), rl_cfg=rl, train_data=list(range(N_PROMPTS)),
                              tokenizer=ScriptedTokenizer(), rollout_worker=worker, env=ScriptedEnv(),
                              device=torch.device("cpu"), compiled_ref=None)
    return Trainer.rollout_phase(trainer), worker.sampled, trainer


def kept_prompts(micro_batches):
    return [int(mb["responses"][0][1:].split("r")[0]) for mb in micro_batches]


def better_of_each_pair(sampled):
    return [max(pair, key=spread_of) for pair in zip(sampled[0::2], sampled[1::2])]


def test_the_two_scopes_differ_for_this_seed():
    _, sampled, _ = rollout("micro_batch")
    assert sorted(sampled) == list(range(N_PROMPTS))
    assert sorted(better_of_each_pair(sampled)) != list(range(8, 16))


def test_micro_batch_scope_trains_on_the_better_prompt_of_each_pair():
    micro_batches, sampled, _ = rollout("micro_batch")
    assert kept_prompts(micro_batches) == better_of_each_pair(sampled)


def test_step_scope_trains_on_the_eight_widest_spreads_of_the_sixteen_sampled():
    micro_batches, sampled, _ = rollout("step")
    assert sorted(kept_prompts(micro_batches)) == list(range(8, 16))
    assert kept_prompts(micro_batches) == [p for p in sampled if p >= 8]      # in sampling order


@pytest.mark.parametrize("scope", ["micro_batch", "step"])
def test_every_kept_row_carries_its_own_prompt_response_reward_and_length(scope):
    micro_batches, _, _ = rollout(scope)
    assert len(micro_batches) == ACCUM
    for mb in micro_batches:
        plen = mb["plen"]
        assert mb["full_ids"].shape[0] == G and len(mb["responses"]) == G
        for row in range(G):
            pid, j = map(int, mb["responses"][row][1:].split("r"))
            ids = mb["full_ids"][row].tolist()
            assert ids[plen - 1] == PROMPT_TOK + pid                 # the prompt this response answers
            assert ids[plen:plen + 2] == [RESP_TOK + pid, IDX_TOK + j]
            assert mb["rewards"][row].item() == pytest.approx(reward_of(pid, j))
            assert mb["response_lengths"][row].item() == 2 + j % 3
            assert mb["mask"][row].sum().item() == 2 + j % 3


@pytest.mark.parametrize("scope", ["micro_batch", "step"])
def test_alive_rate_and_spread_cover_everything_sampled(scope):
    _, _, trainer = rollout(scope)
    assert trainer._last_alive_rate == pytest.approx(13 / 16)        # spreads 0.6 ... 3.0 are above 0.5
    assert trainer._last_spread_max == pytest.approx(3.0)
    assert trainer._last_spread_mean == pytest.approx(1.5)
