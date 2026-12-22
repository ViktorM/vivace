# Running experiments

This doc shows how to launch a training run, log it to wandb (Weights & Biases), choose the weight sync method
on the command line, and compare finished runs.

Contents:

- [Launch a run](#launch-a-run)
- [Log to wandb](#log-to-wandb)
- [Choose the weight sync method](#choose-the-weight-sync-method)
- [Compare runs](#compare-runs)

## Launch a run

Start a run from a shipped config, with a timestamp in the name of its run folder:

```bash
python -m vivace.scripts.train \
    --config vivace/configs/gsm8k/dapo_0.5b_colo.yaml \
    --num-steps 200 \
    --run-dir "runs/qw25_0.5b_ipc_$(date +%Y%m%d_%H%M%S)"
```

To save the trainer log:

```bash
RUN_DIR="runs/qw25_0.5b_ipc_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
python -m vivace.scripts.train \
    --config vivace/configs/gsm8k/dapo_0.5b_colo.yaml \
    --num-steps 200 \
    --run-dir "$RUN_DIR" > "$RUN_DIR/train.log" 2>&1
```

Do not assign a shell variable and use it on the same command line
(`RUN_DIR=... python ... --run-dir "$RUN_DIR"`). bash expands `$RUN_DIR` before the assignment, so the output
lands in a stale folder. Assign the variable on its own line, as above, or pass a literal path.

Set `WANDB_MODE=disabled` if you do not want metrics pushed to wandb.

## Log to wandb

Set wandb up once per machine:

```bash
wandb login                    # paste API key, stored in ~/.netrc
export WANDB_ENTITY=<your-entity>   # add to ~/.bashrc to make permanent
```

`wandb_project` defaults to `vivace` (TrainerConfig in [trainer.py](../vivace/train/trainer.py)). The trainer
reads three settings from TrainerConfig or the YAML, and each also has a CLI flag. The table gives each
setting with its YAML key, CLI flag and default.

| field | YAML key | CLI flag | default |
|---|---|---|---|
| project | `wandb_project` | `--wandb-project` | `"vivace"` |
| per-run name | `wandb_run_name` | `--wandb-run-name` | `basename(run_dir)` |
| group (clusters runs in UI) | `wandb_group` | `--wandb-group` | `None` (no group) |

The CLI flag wins over the YAML key. With neither set, the name is derived from the `run_dir` basename, and
wandb's auto-slug comes last. Setting `wandb_run_name` or `--wandb-run-name` is rarely needed, because the
`run_dir` basename is usually meaningful enough, for example `ddp_500_20260503_120000`.

### Seed sweeps and grouped reporting

`wandb_group` is the aggregation bucket. In the wandb UI, choose Group-by and then `Group`: wandb reduces the
runs of a group to mean ± stddev. Use one group per variant, with the seeds inside it. Two algorithms in one
group get averaged together. The `tools/` sweep scripts use `<prefix>-<timestamp>_<algo>`.

For an experiment family, pin the group in the YAML. Otherwise pass it per launch and vary `--seed` and
`--run-dir`:

```bash
TS=$(date +%Y%m%d_%H%M%S)
for ALGO in cispo gspo; do            # 2-GPU DDP-colo configs ([0,1] GPU lists)
  for SEED in 42 43 44; do
    torchrun --nproc_per_node=2 -m vivace.scripts.train \
        --config "vivace/configs/gsm8k/${ALGO}_0.5b_colo.yaml" \
        --num-steps 200 --seed $SEED \
        --run-dir "runs/${ALGO}_seed${SEED}_${TS}" \
        --wandb-group "gsm8k-${TS}_${ALGO}"
  done
done
```

This gives two groups of 3 runs. Each group shows as one mean line with a variance band.
`tests/wandb_regroup.py` regroups runs that were launched without a group.

`gsm8k/dapo_0.5b_colo.yaml` is not in this loop: it is shaped for a single GPU, for the README quickstart.
Launch it with plain `python`, or set its GPU lists to `[0, 1]` for torchrun.

For one-off overrides without editing the YAML, two environment variables also work: `WANDB_TAGS=tag1,tag2` and
`WANDB_NOTES="..."`. `WANDB_NAME` does not, because vivace always gives the run a name: use `--wandb-run-name`.
CLI flags are easier when you want them in your shell history.

## Choose the weight sync method

Weight sync copies the trainer's new weights into vLLM after each step. These flags override the method set in
the config. Colocated means the trainer and vLLM share a GPU. Disaggregated means they have separate GPUs.

```bash
--weight-sync-method ipc                          # same-GPU CUDA-IPC aliasing; colocated only (all colo yamls)
--weight-sync-method nccl                         # disaggregated only (TrainerConfig default)
--weight-sync-method disk                         # LoRA only, either mode; /dev/shm by default
--weight-sync-method disk --weight-sync-disk-path "$RUN_DIR/adapter"   # disk on NVMe
```

At startup the trainer prints which path actually ran:

- `[trainer init] IPC weight sync ready: N params`
- `[trainer init] NCCL weight sync ready: N params`
- `[disk-sync] adapter path: /dev/shm/...` or `<run_dir>/adapter`

## Compare runs

This command compares finished runs and writes a plot:

```bash
python -m tests.compare_sync_perf \
    --runs   runs/<a> runs/<b> runs/<c> \
    --labels "A"      "B"      "C"      \
    --out    runs/compare.png
```

It accepts N ≥ 2 runs. The first is the baseline for the wall-clock deltas. Give each run as a run folder (the
newest `stats_*.pt` is used) or as an explicit `stats_*.pt` path.
