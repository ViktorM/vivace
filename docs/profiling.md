# Profiling

vivace has built-in support for the PyTorch Profiler. This doc is for anyone who wants to see where the time
and the GPU memory of a training step go. It shows how to turn the profiler on, how to read its two output
files, and which options it has.

Contents:

- [Profile a run](#profile-a-run)
- [How to view the trace](#how-to-view-the-trace)
- [The config options](#the-config-options)
- [How to read the summary file](#how-to-read-the-summary-file)
- [Example: compare disk and NCCL weight sync](#example-compare-disk-and-nccl-weight-sync)

## Profile a run

Add a `profiling:` block to any existing YAML config. The profiler then captures GPU kernel timelines, memory
allocations and operator breakdowns.

```yaml
profiling:
  enabled: true
  start_step: 5
  end_step: 8
```

Run training as usual:

```bash
vivace-train --config vivace/configs/your_config.yaml --num-steps 10
```

Step 5 is the profiler's warmup. Steps 6-7 are recorded. After step 8 the profiler writes two files to
`{run_dir}/profiling/`:

1. `trace_step5-8_<timestamp>.json` is a trace for Chrome or Perfetto.
2. `summary_step5-8_<timestamp>.txt` lists the top CUDA kernels, CPU operators and memory allocators.

## How to view the trace

Open the trace in one of two viewers:

- **Chrome**: navigate to `chrome://tracing`, click "Load" and select the `.json` file.
- **Perfetto**: go to https://ui.perfetto.dev and drag and drop the file.

The trace shows CUDA kernels, CPU operators and memory events across the profiled steps. The phases of a step
appear as named `record_function` ranges. Each `step_N` range contains the ranges `rollout`, `train_phase`,
`vllm_wake_up` and `weight_sync`.

## The config options

The block below lists every option with its default. A wrong name or value stops the run at once.

```yaml
profiling:
  enabled: false          # master switch (default: false)
  start_step: 5           # the profiler's warmup step; the steps after it are recorded
  end_step: 8             # the trace is written here; the last recorded step is the one before
  record_shapes: true     # log tensor shapes per operator
  profile_memory: true    # track CUDA memory allocations
  with_stack: false       # capture Python call stacks (expensive, ~2x slower)
  with_flops: true        # estimate FLOPs per operator
  output_dir: null        # defaults to {run_dir}/profiling/
```

### Which steps to profile

- **Skip the warmup.** Early steps carry the warmup of the CUDA allocator and the first-call selection of
  kernels. vLLM is built before step 0. Start at step 5 or later for representative numbers.
- **Keep the window short.** 3-5 steps is enough. Profiling adds overhead (about 10-20%), and traces grow
  large.
- **Use the same window in both runs of a before/after comparison**, for example steps 5-8.

### When to turn on with_stack

With `with_stack: true`, the trace includes the Python call stack of each operator. You can then see which
line of code launched each kernel. This is very useful for understanding unfamiliar code paths, but it roughly
doubles the profiling overhead. Use it for targeted debugging, not for routine profiling.

## How to read the summary file

`summary_step*_<timestamp>.txt` holds three tables:

1. **Top CUDA kernels by GPU time.** This table shows which GPU operations dominate. Look for these names:
   - `aten::mm` and `aten::bmm` are matrix multiplications (forward and backward).
   - `flash_*` and `mem_efficient_*` are attention kernels.
   - `nccl*` is collective communication (weight sync, DDP).
   - `aten::copy_` is a transfer between CPU and GPU. Its share should be small.

2. **Top CPU operators.** This table shows the overhead on the CPU side. Large values here suggest CPU
   bottlenecks.

3. **Top memory allocators.** This table shows which operators allocate the most GPU memory.

## Example: compare disk and NCCL weight sync

Weight sync is the step that copies the trainer's new weights into vLLM. This example profiles it with two
methods. Launch the same disaggregated config (trainer and vLLM on separate GPUs) twice, with the same
window. Pass `--weight-sync-method disk` in one launch and `nccl` in the other. Give each launch its own
`output_dir`:

```yaml
profiling:
  enabled: true
  start_step: 5
  end_step: 8
  output_dir: runs/profile_disk_sync   # runs/profile_nccl_sync for the nccl launch
```

Then compare the `weight_sync` range in the two traces, and the `nccl*` kernels in the summary tables.
