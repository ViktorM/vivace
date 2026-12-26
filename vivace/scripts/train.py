"""Command line of a training run.

    vivace-train --config experiments/gsm8k_0.5b.yaml --lr 3e-5 --set rl.top_p=1

Every setting can be changed with `--set field=value`. The most used ones also have a flag of their
own. The command line beats the recipe, and `--set` beats a flag.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict

import yaml

from vivace.config import TrainerConfig, load_config, refuse_used_folder
from vivace.utils.processes import end_vllm_with_the_run

end_vllm_with_the_run()  # Python reads this file in vLLM's processes too, before vLLM loads

# Flag -> the setting that it changes.
FLAGS = {
    "num-steps": "num_steps",
    "run-dir": "run_dir",
    "seed": "seed",
    "algo": "algo_name",
    "loss": "rl.loss_type",
    "adv": "rl.adv_type",
    "lr": "rl.lr",
    "batch-size": "rl.batch_size",
    "group-size": "rl.group_size",
    "grad-accum-steps": "rl.grad_accum_steps",
    "optim-epochs": "rl.optim_epochs",
    "kl-coef": "rl.kl_coef",
    "grad-clip": "rl.grad_clip",
    "max-new-tokens": "rl.max_new_tokens",
    "max-prompt-tokens": "max_prompt_tokens",
    "model": "model_name",
    "env": "env_name",
    "mode": "mode",
    "lora-rank": "lora_rank",
    "gpu-mem-util": "gpu_memory_utilization",
    "vllm-max-num-seqs": "vllm_max_num_seqs",
    "weight-sync-method": "weight_sync_method",
    "weight-sync-disk-path": "weight_sync_disk_path",
    "wandb-project": "wandb_project",
    "wandb-run-name": "wandb_run_name",
    "wandb-group": "wandb_group",
}
# What --help shows behind a flag that takes one of a few words.
WORDS = {
    "loss": "grpo|dr_grpo|dapo|gspo|cispo|rloo",
    "adv": "grpo|dr_grpo|rloo",
    "mode": "colocated|disaggregated",
    "weight-sync-method": "ipc|nccl|disk",
}


def parse_args(argv: list[str]) -> tuple[str, list[str], bool]:
    """The recipe, the changes to it, and whether only to print the settings.

    The changes are a list of `field=value`.
    """
    p = argparse.ArgumentParser(
        prog="vivace-train",
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", required=True, help="path to a recipe (YAML)")
    p.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                   help="any setting; repeatable")
    p.add_argument("--print-config", action="store_true",
                   help="print the settings of the run and stop")
    for flag, name in FLAGS.items():
        text = f"short for --set {name}=VALUE"
        if flag == "algo":
            text = "a row of the recipe's table `algos`"
        p.add_argument(f"--{flag}", metavar=WORDS.get(flag, "VALUE"), dest=name, help=text)
    args = vars(p.parse_args(argv))
    changes = [f"{name}={args[name]}" for name in FLAGS.values() if args[name] is not None]
    return args["config"], changes + args["set"], args["print_config"]


def set_environment(cfg: TrainerConfig) -> None:
    """What torch and vLLM read from the environment when they start.

    It is set before they are imported.
    """
    if cfg.mode == "disaggregated":
        # Fewer out-of-memory stops from fragmentation. Not when colocated: vLLM's sleep needs the
        # default allocator (PyTorch issue 147851). There, max_split_size_mb:512 is worth a try.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if cfg.weight_sync_method in ("nccl", "ipc"):
        # These two send Python functions to vLLM's process, and vLLM refuses them otherwise.
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def main(argv: list[str] | None = None) -> None:
    path, changes, only_print = parse_args(sys.argv[1:] if argv is None else argv)
    rank_0 = os.environ.get("RANK", "0") == "0"         # torchrun sets RANK for every process
    try:
        cfg = load_config(path, changes)
        if rank_0 and not only_print:
            refuse_used_folder(cfg.run_dir)
    except (OSError, ValueError, yaml.YAMLError) as mistake:    # its message is enough
        sys.exit(f"vivace-train: {mistake}")
    if only_print:
        settings = asdict(cfg) | {"lora_target_modules": list(cfg.lora_target_modules)}
        if rank_0:
            print(yaml.safe_dump(settings, sort_keys=False), end="")
        return
    set_environment(cfg)
    from vivace.train.trainer import Trainer
    if rank_0:
        # Before the model loads, so a run that dies while starting still says what it was.
        from vivace.utils.manifest import write_run_manifest
        write_run_manifest(cfg, cfg.run_dir)
    Trainer(cfg).train()


if __name__ == "__main__":
    main()
