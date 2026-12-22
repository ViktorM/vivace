"""run_manifest.json — what a result was produced from.

Written once per run by rank 0, before the model loads, so a crashed run still
leaves a record. Holds the resolved config, the git commit (and whether the tree
was dirty), package / CUDA versions, pinned dataset revisions, the per-rank seed
rule and the launch command.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, is_dataclass
from importlib import metadata

from vivace.envs.math import SETS

_PACKAGES = ("vivace", "torch", "vllm", "transformers", "peft", "accelerate", "datasets",
             "tokenizers", "flash-attn", "math-verify", "fastokens", "numpy", "wandb")
_ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "WORLD_SIZE",
             "VLLM_USE_FASTOKENS", "VLLM_ALLOW_INSECURE_SERIALIZATION", "VLLM_LOGGING_LEVEL")


def _git(*args: str) -> str | None:
    """Output of `git <args>` run in the vivace checkout; None if this is not a git checkout."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def build_manifest(cfg, argv: list[str] | None = None) -> dict:
    """Collect the manifest as a plain dict. `cfg` is a TrainerConfig (or any dataclass / dict)."""
    import torch

    status = _git("status", "--porcelain")
    gpus = ([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else [])
    cfg_dict = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
    return {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": list(sys.argv if argv is None else argv),
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "dirty": None if status is None else bool(status),
        },
        "config": cfg_dict,
        "seed": {"base": cfg_dict.get("seed"), "per_rank": "seed + 1000 * rank"},
        "packages": {p: _version(p) for p in _PACKAGES},
        "python": platform.python_version(),
        "cuda": {"torch_cuda": torch.version.cuda,
                 "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
                 "gpus": gpus},
        "dataset_revisions": {s.repo: s.revision for s in SETS.values()},
        "env": {k: os.environ[k] for k in _ENV_KEYS if k in os.environ},
    }


def write_run_manifest(cfg, run_dir: str, argv: list[str] | None = None) -> str:
    """Write `<run_dir>/run_manifest.json` and return its path."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "run_manifest.json")
    with open(path, "w") as f:
        json.dump(build_manifest(cfg, argv), f, indent=2, default=str)
    return path
