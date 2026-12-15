"""Choosing which problems a training step trains on (adaptive sampling).

Background
----------
In one step the model answers more problems than it trains on. With the standard
settings it answers 16 problems, 8 answers each, and trains on 8 of the 16.

A problem is worth training on only when its answers got different rewards. When
every answer to a problem got the same reward, every advantage is zero: the problem
costs a training pass and teaches nothing. So a step keeps the problems with the
largest spread, where

    spread = highest reward among the answers to a problem - lowest reward among them

In the code a problem is a "prompt" and its answers are a "group" of G responses.

Viktor writes `select_groups`. tests/test_group_selection.py says exactly what it
must return.
"""
from __future__ import annotations

import torch


def select_groups(spread: torch.Tensor, keep_per_scope: int, scope_size: int) -> list[int]:
    """Return the positions of the problems to train on.

    Arguments
    ---------
    spread:
        One number for each sampled problem, shape [n_prompts]: the highest minus the
        lowest reward among its G answers. The order is the order in which the
        problems were sampled.
    scope_size:
        How many problems compete with each other. The problems are cut into
        consecutive blocks of this size: problems 0 .. scope_size - 1 are the first
        block, and so on. A problem competes only with the others in its block.
    keep_per_scope:
        How many problems of each block are kept: those with the largest spread.

    The two ways it is called
    -------------------------
    rl.selection_scope = "micro_batch" (the rule until now, and the default):
        scope_size is the number of problems sampled for one micro-batch, and
        keep_per_scope is batch_size. With batch_size 1 and oversample_factor 2.0 a
        block is a pair of problems, and the better one of each pair is kept. When
        both problems of a pair have spread 0, one of them is still kept and trained on.
    rl.selection_scope = "step" (the new rule):
        scope_size is len(spread), so all problems of the step compete, and
        keep_per_scope is batch_size * grad_accum_steps. The best of everything
        sampled is kept.

    Details the tests fix
    ---------------------
    - Ties: when two problems have the same spread, the one sampled first wins.
    - The result is a list of plain ints in sampling order. The caller puts kept
      problem number k into micro-batch k // batch_size.
    - ValueError when len(spread) is not a multiple of scope_size, or when
      keep_per_scope is not between 1 and scope_size.
    """
    raise NotImplementedError("select_groups is Viktor's to write; see tests/test_group_selection.py")
