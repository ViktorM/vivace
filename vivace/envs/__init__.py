"""The names that a recipe may use in `env_name` and `eval_envs`."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from vivace.envs.base import Env, Example
from vivace.envs.math import SETS, MathSetEnv

ENV_REGISTRY: dict[str, Callable[..., Env]] = {name: partial(MathSetEnv, name) for name in SETS}


def make_env(name: str, **kwargs) -> Env:
    """Instantiate an env by registry name.

    Per-env kwargs (corpus, reward_overrides, n_eval, ...) come from the yaml
    config via `env_kwargs` / `eval_env_kwargs`. See `TrainerConfig`.
    """
    if name not in ENV_REGISTRY:
        raise ValueError(f"unknown env {name!r}; known: {sorted(ENV_REGISTRY)}")
    return ENV_REGISTRY[name](**kwargs)


def register_env(name: str, cls: Callable[..., Env], *, overwrite: bool = False) -> None:
    """Register a custom env class so it's reachable by `cfg.env_name=<name>`.

    Call this once at import time from your own package before launching
    a training run. The trainer's name → class lookup will find it.

    >>> from vivace.envs import register_env
    >>> from my_lib import MyEnv
    >>> register_env("my_env", MyEnv)
    """
    if not overwrite and name in ENV_REGISTRY:
        raise ValueError(f"env {name!r} is already registered; pass overwrite=True to replace it")
    ENV_REGISTRY[name] = cls


__all__ = ["Env", "Example", "ENV_REGISTRY", "make_env", "register_env"]
