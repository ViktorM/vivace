"""MathArena final-answer competition sets — eval-only.

Every competition here was held after Qwen2.5's release (2024-09-19), so the
sets are held out by date for that family; check the date for any other base.

  hmmt_feb25  → MathArena/hmmt_feb_2025   (30 problems)
  hmmt_nov25  → MathArena/hmmt_nov_2025   (30)
  hmmt_feb26  → MathArena/hmmt_feb_2026   (33)
  brumo25     → MathArena/brumo_2025      (30)
  smt25       → MathArena/smt_2025        (53)
  cmimc25     → MathArena/cmimc_2025      (40)
  smallmath   → MathArena/smallmath       (600; integer answers, levels 1-6, 2026 competitions)

SmallMath adapts problems from AIME 2026 and HMMT 2026 among others, so it is
not independent of aime26 / hmmt_feb26: don't pool it with them.

Licence is CC BY-NC-SA 4.0: the sets load from the Hub at pinned revisions and
are not copied into the repo. Answers are LaTeX strings (fractions, radicals,
value lists), verified by math_verify like MATH-500.
"""

from __future__ import annotations

from vivace.envs.aime import _AIMEBase
from vivace.envs.base import Example
from vivace.envs.revisions import DATASET_REVISIONS

_ID_FIELDS = ("problem_idx", "stable_id", "source_competition")


def parse_matharena_row(row: dict) -> Example:
    """One MathArena row → Example. `level` and the id fields exist only in smallmath."""
    level = row.get("level")
    return Example(
        problem=row["problem"],
        answer=row["answer"].strip(),
        difficulty=float(level) if level is not None else None,
        topic=", ".join(t.strip() for t in row.get("problem_type") or []) or None,
        metadata={k: row[k] for k in _ID_FIELDS if k in row},
    )


class _MathArenaBase(_AIMEBase):
    """Subclasses set `name` and `repo`."""

    repo: str

    def _load_rows(self) -> list[Example]:
        from datasets import load_dataset
        ds = load_dataset(self.repo, split="train", revision=DATASET_REVISIONS[self.repo])
        return [parse_matharena_row(r) for r in ds]


class HMMTFeb2025Env(_MathArenaBase):
    name = "hmmt_feb25"
    repo = "MathArena/hmmt_feb_2025"


class HMMTNov2025Env(_MathArenaBase):
    name = "hmmt_nov25"
    repo = "MathArena/hmmt_nov_2025"


class HMMTFeb2026Env(_MathArenaBase):
    name = "hmmt_feb26"
    repo = "MathArena/hmmt_feb_2026"


class BRUMO2025Env(_MathArenaBase):
    name = "brumo25"
    repo = "MathArena/brumo_2025"


class SMT2025Env(_MathArenaBase):
    name = "smt25"
    repo = "MathArena/smt_2025"


class CMIMC2025Env(_MathArenaBase):
    name = "cmimc25"
    repo = "MathArena/cmimc_2025"


class SmallMathEnv(_MathArenaBase):
    name = "smallmath"
    repo = "MathArena/smallmath"
