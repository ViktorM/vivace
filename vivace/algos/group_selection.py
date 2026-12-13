"""Which sampled prompt groups a step trains on (adaptive sampling).

A step samples more prompts than it trains on and keeps those whose G responses
differ most in reward: a group where every response got the same reward gives a
zero advantage for every response, so it costs a training pass and teaches nothing.

Viktor writes `select_groups`; tests/test_group_selection.py is its specification.
"""
from __future__ import annotations

import torch


def select_groups(spread: torch.Tensor, keep_per_scope: int, scope_size: int) -> list[int]:
    """Indices of the prompts to train on.

    spread:         [n_prompts] max minus min reward of each prompt's G responses,
                    in the order the prompts were sampled.
    scope_size:     the prompts are cut into consecutive scopes of this many;
                    prompts compete only inside their scope.
    keep_per_scope: how many prompts each scope keeps, widest spread first.

    rl.selection_scope = "micro_batch": scope_size = prompts sampled per micro-batch,
        keep_per_scope = batch_size. At batch_size 1 and oversample 2.0 this is the
        better prompt of each pair, and a pair of two dead prompts still fills a slot.
    rl.selection_scope = "step": scope_size = len(spread),
        keep_per_scope = batch_size * grad_accum_steps: the best of everything sampled.

    Equal spreads: the prompt sampled first wins. Returns plain ints in sampling
    order, so kept prompt k goes to micro-batch k // batch_size.
    Raises ValueError if len(spread) is not a multiple of scope_size or
    keep_per_scope is not in 1..scope_size.
    """
    raise NotImplementedError("select_groups is Viktor's to write; see tests/test_group_selection.py")
