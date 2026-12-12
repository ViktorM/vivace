"""Pinned Hugging Face dataset revisions (commit SHAs).

Every `load_dataset` call in vivace passes `revision=DATASET_REVISIONS[repo]`, so
a benchmark number refers to fixed data even when a dataset repo is re-uploaded.
To move a pin: copy the new `sha` from `https://huggingface.co/api/datasets/<repo>`
and re-run the affected baselines. `run_manifest.json` records this table per run.
"""

from __future__ import annotations

DATASET_REVISIONS: dict[str, str] = {
    "openai/gsm8k":              "740312add88f781978c0658806c59bc2815b9866",
    "EleutherAI/hendrycks_math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "HuggingFaceH4/MATH-500":    "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "Maxwell-Jia/AIME_2024":     "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
    "opencompass/AIME2025":      "a6ad95f611d72cf628a80b58bd0432ef6638f958",
    "MathArena/aime_2026":       "d61f486805306e6e6b5913504c07763a99e1b112",
    "zwhe99/DeepMath-103K":      "5cf055d1fe3d7a2eb19719ac020211469736ae44",
}
