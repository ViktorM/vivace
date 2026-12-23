"""The whole update against a reference written response by response from the formulas.

`rl_step` runs on a tiny random model (CPU, double precision) and has to move the weights as the
reference does, to a millionth of the way. The reference takes one response at a time, so it needs
no padding and no mask, and it writes one objective for the whole step. Covered: every loss with its
usual advantage, one and two epochs, with and without the KL term, a step cut into passes, and two
processes.
"""

import copy
import math
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from vivace.algos.policy_gradient import (
    build_response_mask,
    compute_advantages,
    compute_loss,
    compute_token_logprobs,
    rl_step,
)
from vivace.algos.types import RLConfig

PAD, VOCABULARY, TEMPERATURE, BUDGET, GROUP = 0, 37, 0.7, 20, 4
CASES = [  # loss, advantage, normalization of CISPO, epochs
    ("rloo", "rloo", "hybrid", 1),
    ("gspo", "rloo", "hybrid", 2),
    ("grpo", "grpo", "hybrid", 2),
    ("dapo", "rloo", "hybrid", 2),
    ("dr_grpo", "dr_grpo", "hybrid", 2),
    ("cispo", "rloo", "token", 2),
    ("cispo", "rloo", "sequence", 2),
    ("cispo", "rloo", "hybrid", 2),
]


def case_name(case):
    return "-".join(map(str, case))


# ---------------------------------------------------------- the data of one step


def tiny_model(seed):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=VOCABULARY,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        attn_implementation="sdpa",
    )
    return Qwen2ForCausalLM(config).double()


def policy_and_reference_model():
    policy = tiny_model(0)
    reference_model = copy.deepcopy(policy)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in reference_model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return policy, reference_model


def step_data(n_rows=16):
    """Prompts and responses of different lengths, and a reward for each response."""
    g = torch.Generator().manual_seed(3)

    def draw(low, high, n=1):
        return torch.randint(low, high, (n,), generator=g).tolist()

    rows = []
    for i in range(n_rows):
        prompt = draw(1, VOCABULARY, draw(1, 7)[0])
        response = draw(1, VOCABULARY, draw(1, 12)[0])
        if i % 2:  # every second response ends with EOS, which is also the pad token
            response[-1] = PAD
        rows.append((prompt, response))
    order = torch.randperm(n_rows, generator=g)
    rewards = torch.tensor([0.0, 3.0, 1.0, 0.5] * (n_rows // 4))[order]
    rewards[-GROUP:] = 1.0  # one group without any difference: it still counts in every mean
    return rows, rewards


# ---------------------------------------------------------- the reference


def response_logps(model, prompt, response):
    """Log-probability of every token of one response. The pair runs through the model alone."""
    logits = model(torch.tensor([prompt + response])).logits[0] / TEMPERATURE
    first = len(prompt) - 1  # the last token of the prompt predicts the first of the response
    return torch.stack([logits[first + t].log_softmax(0)[tok] for t, tok in enumerate(response)])


def reference_step(cfg, start, reference_model, rows, rewards, lr):
    """The model after one step: SGD on the objective of all responses, once for every epoch."""
    advantages = []
    for group in rewards.view(-1, GROUP).double().tolist():
        mean = sum(group) / GROUP
        std = math.sqrt(sum((x - mean) ** 2 for x in group) / GROUP)
        for x in group:
            mean_of_the_others = (sum(group) - x) / (GROUP - 1)
            advantage = {
                "dr_grpo": x - mean,
                "grpo": (x - mean) / (std + cfg.adv_eps),
                "rloo": x - mean_of_the_others,
            }
            advantages.append(advantage[cfg.adv_type])

    model = copy.deepcopy(start)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    n_rows, n_tokens = len(rows), sum(len(response) for _, response in rows)
    low, high = 1 - cfg.clip_low, 1 + cfg.clip_high
    with torch.no_grad():
        base_logps = [response_logps(reference_model, *row) for row in rows]
        old_logps = [response_logps(model, *row) for row in rows]

    for _ in range(cfg.optim_epochs):
        loss = 0.0
        for row, adv, old, base in zip(rows, advantages, old_logps, base_logps):
            new = response_logps(model, *row)
            length = len(new)
            ratio = (new - old).exp()
            seq_ratio = (new.mean() - old.mean()).exp()
            ppo = torch.minimum(ratio * adv, ratio.clamp(low, high) * adv).sum()
            gspo = torch.minimum(seq_ratio * adv, seq_ratio.clamp(low, high) * adv)
            capped = ratio.detach().clamp(cfg.clip_cispo_low, cfg.clip_cispo_high)
            cispo = (capped * adv * new).sum()
            per_token, per_sequence = 1 / n_tokens, 1 / (n_rows * length)
            cispo_share = {
                "token": per_token,
                "sequence": per_sequence,
                "hybrid": (per_token + per_sequence) / 2,
            }
            objective = {
                "rloo": adv * new.mean() / n_rows,
                "gspo": gspo / n_rows,
                "grpo": ppo / (n_rows * length),
                "dapo": ppo / n_tokens,
                "dr_grpo": ppo / (n_rows * BUDGET),
                "cispo": cispo * cispo_share[cfg.cispo_normalization],
            }
            kl = ((base - new).exp() - (base - new) - 1).mean() / n_rows
            loss = loss - objective[cfg.loss_type] + cfg.kl_coef * kl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


# ---------------------------------------------------------- the same step by rl_step


def as_pass(rows, rewards, cfg, reference_model):
    """Some of the rows as the padded tensors that rl_step takes."""
    plen = max(len(prompt) for prompt, _ in rows)
    width = max(len(response) for _, response in rows)
    full_ids = torch.tensor(
        [[PAD] * (plen - len(p)) + p + r + [PAD] * (width - len(r)) for p, r in rows]
    )
    lengths = torch.tensor([len(response) for _, response in rows])
    mask = build_response_mask(plen, full_ids.shape[1], lengths)
    ref_logp = None
    if cfg.kl_coef:
        with torch.no_grad():
            ref_logp, _, _ = compute_token_logprobs(
                reference_model,
                full_ids,
                plen,
                temperature=TEMPERATURE,
                pad_token_id=PAD,
                response_lengths=lengths,
            )
    return dict(
        full_ids=full_ids,
        plen=plen,
        adv=compute_advantages(rewards, cfg),
        old_logp=None,
        ref_logp=ref_logp,
        mask=mask,
        token_count=mask.sum(1).clamp(min=1),
        responses=["x"] * len(rows),
        rewards=rewards,
        pad_token_id=PAD,
        response_lengths=lengths,
    )


def relative_error(case, kl_coef, passes, wrap=lambda model: model, mine=slice(None), lr=0.05):
    """How far rl_step's change of the weights is from the reference's, as a share of its size.

    `passes` are the numbers of rows in each pass, `mine` the rows of this process.
    """
    loss_type, adv_type, normalization, epochs = case
    cfg = RLConfig(
        loss_type=loss_type,
        adv_type=adv_type,
        cispo_normalization=normalization,
        optim_epochs=epochs,
        kl_coef=kl_coef,
        group_size=GROUP,
        temperature=TEMPERATURE,
        max_new_tokens=BUDGET,
        grad_clip=0.0,
        clip_low=0.02,
        clip_high=0.05,
        clip_cispo_low=0.98,
        clip_cispo_high=1.03,
    )
    start, reference_model = policy_and_reference_model()
    rows, rewards = step_data()

    model = copy.deepcopy(start)
    micro_batches, first = [], 0
    for n in passes:
        part = slice(first, first + n)
        micro_batches.append(as_pass(rows[mine][part], rewards[mine][part], cfg, reference_model))
        first += n
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    rl_step(cfg, micro_batches, wrap(model), None, optimizer, None, 0, 0.0)

    def change(after):
        pairs = zip(after.parameters(), start.parameters())
        return torch.cat([(p - q).detach().flatten() for p, q in pairs])

    got = change(model)
    want = change(reference_step(cfg, start, reference_model, rows, rewards, lr))
    return ((got - want).norm() / want.norm()).item()


# ---------------------------------------------------------- the tests


@pytest.mark.parametrize("kl_coef", [0.0, 0.04])
@pytest.mark.parametrize("case", CASES, ids=case_name)
def test_update_equals_the_reference(case, kl_coef):
    assert relative_error(case, kl_coef, passes=[4, 4, 4, 4]) < 1e-6


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo", "gspo", "cispo"])
def test_a_huge_ratio_gives_a_finite_loss(loss_type):
    cfg = RLConfig(loss_type=loss_type, group_size=2, max_new_tokens=3)
    new = torch.zeros(2, 3)
    old = new - 100  # the ratio exp(100) does not fit into 32 bits
    ones, lengths = torch.ones(2, 3), torch.tensor([3.0, 3.0])
    loss = compute_loss(cfg, new, old, torch.tensor([-1.0, 1.0]), ones, lengths)
    assert loss.isfinite()


def one_of_two_processes(rank, store, errors):
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
    mine = slice(8 * rank, 8 * rank + 8)
    result = {
        case_name(case): relative_error(case, 0.04, [4, 4], wrap=DistributedDataParallel, mine=mine)
        for case in CASES
    }
    if rank == 0:
        errors.put(result)
    dist.destroy_process_group()


def test_two_processes_equal_the_reference_on_all_rows(tmp_path):
    # They meet in a file. A free port could be taken by another program before they use it.
    store = tmp_path / "store"
    context = mp.get_context("spawn")
    errors = context.Queue()
    processes = [
        context.Process(target=one_of_two_processes, args=(rank, store, errors), daemon=True)
        for rank in range(2)
    ]
    for p in processes:
        p.start()
    result = errors.get(timeout=60)  # about 4 s; if the two wait for each other, it fails here
    for p in processes:
        p.join()
    assert max(result.values()) < 1e-6, result
