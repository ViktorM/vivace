# Runpod quickstart: the first vivace run on a rented pod

This guide takes you from nothing to a Runpod pod that trains the canonical
CISPO math recipe. A pod is a rented container with GPUs. The guide is for
whoever makes the first cluster run, which is the Phase 1 milestone of
[`cluster_support.md`](cluster_support.md). Work through the sections in this
order:

- [Prerequisites (one-time)](#prerequisites-one-time): accounts, keys and tools
- [Build and push the image](#build-and-push-the-image)
- [Create a Network Volume (one-time)](#create-a-network-volume-one-time)
- [Launch a pod](#launch-a-pod)
- [Connect and run](#connect-and-run)
- [Verify GPU memory utilization](#verify-gpu-memory-utilization)
- [Monitor the run and shut the pod down](#monitor-the-run-and-shut-the-pod-down)
- [Rough cost budget](#rough-cost-budget)
- [Troubleshooting](#troubleshooting)

**The recommended first pod is 2× A100 80GB SXM** ($1.49/hr × 2 = **$2.98/hr**),
because it is the cheapest end-to-end validation. After the recipe reproduces
there, scale to 2× H100, H200 or B200 for real experiments.

## Prerequisites (one-time)

You need four things before the first run: a Runpod account, an SSH key, a
registry for the Docker image, and optionally Runpod's command-line tool.

### 1. Runpod account

Sign up at [runpod.io](https://www.runpod.io/), confirm your email and add a
payment method. Load $20–50 in credits to start. That covers the Phase 1 smoke
test and the first 200-step run with margin. A smoke test is a run of a few
steps that shows that everything starts. Runpod bills by the second, so unused
credits stay on the account.

Once you are signed in, the **Settings** page holds the three things that you
will need below: SSH public keys, API keys (for `runpodctl`), and
container-registry auth (only if you keep your image private).

### 2. SSH key for Runpod

The SSH key only lets *you* log in to the pod. It does not give access to any
GitHub repo. You can reuse an existing key or generate a new one. **SSH keys
themselves are not read-only or read-write.** That distinction belongs to
GitHub *deploy keys*. We do not use deploy keys here, because the working tree
is copied (`COPY`) into the image at build time.

If you do not already have an `id_ed25519` pair, generate a key:

```bash
# The -C string is just a comment embedded in the key for your own bookkeeping
# (e.g. "viktor@desktop-3090", "research-machine-A") — not used for auth.
ssh-keygen -t ed25519 -C "$(whoami)@runpod" -f ~/.ssh/runpod_ed25519
# (press Enter twice for no passphrase, or set one — Runpod's SSH client
#  supports both)
```

Your **public key** is in `~/.ssh/runpod_ed25519.pub`. It is the `.pub` file,
not the private one. Print it:

```bash
cat ~/.ssh/runpod_ed25519.pub
# ssh-ed25519 AAAA... <your-comment>
```

In Runpod, open **Settings**, then **SSH Public Keys**, and click **Add Public
Key**. Paste the entire `ssh-ed25519 AAAA... <your-comment>` string. Give it a
name that you will recognize, for example `runpod-desktop`, so that you can
revoke it later if needed. The **API Keys** section is next to it on the same
Settings page. The `runpodctl` token comes from there, and it is different from
the SSH key.

To reuse an existing key instead, print `~/.ssh/id_ed25519.pub` (or
`id_rsa.pub`) and paste that. Any one key works. A separate key per service is
the textbook security recommendation, but it is not required.

### 3. GHCR (GitHub Container Registry) setup

GHCR stores the Docker image that the pod will pull. It is free, it is tied to
your existing GitHub account, and it works well with the way Runpod starts a
container from an image URL.

**Create a Personal Access Token (PAT) with `write:packages` scope:**

1. Open https://github.com/settings/tokens. In the GitHub menus this is
   **Settings**, **Developer settings**, **Personal access tokens**,
   **Tokens (classic)**.
2. Click **Generate new token (classic)**. Name it `ghcr-vivace`. Set the
   expiration to 90 days, or however long you want.
3. Check these scopes:
   - `write:packages`, to push images.
   - `read:packages`, to pull images. Runpod needs this scope if the image is
     private.
   - `delete:packages`, which is optional. It lets you `docker rmi` from the
     registry.
4. Click **Generate token** and copy the `ghp_...` string immediately, because
   GitHub shows it only once.

**Log Docker in to GHCR on your own machine:**

```bash
# Read the PAT into a variable, so it's not in command history. Run this line
# alone, paste the ghp_... string (nothing is shown) and press Enter.
read -rs GITHUB_PAT

# Log Docker in. The username for `docker login` is case-sensitive
# (matches your GitHub handle); the image-path uses lowercase only — keep
# both as one lowercase string and you'll never trip over it.
export GH_USER=<your-github-username-lowercase>
echo "$GITHUB_PAT" | docker login ghcr.io -u "$GH_USER" --password-stdin
# Login Succeeded
```

The last line of the block is the output that you should see. Docker saves the
credentials to `~/.docker/config.json`, so later pushes do not need this step
again.

**Make the image public**, so that Runpod needs no credentials to pull it.
After the first push, visit
`https://github.com/<your-github-username>?tab=packages`, click the `vivace`
package, and choose **Package settings**, **Change visibility**, **Public**.
A private image also works if you give Runpod the PAT (see
[Pulling private images on Runpod](#pulling-private-images-on-runpod)).

### 4. (Optional) `runpodctl` CLI

`runpodctl` is Runpod's command-line tool. It is an alternative to the web UI
for creating pods. Install it and give it an API key:

```bash
# macOS
brew install runpod/runpodctl/runpodctl

# Linux
wget -q -O - https://api.github.com/repos/runpod/runpodctl/releases/latest \
    | grep "browser_download_url.*linux.*amd64" | cut -d '"' -f 4 \
    | xargs wget -O runpodctl && chmod +x runpodctl && sudo mv runpodctl /usr/local/bin/

# Authenticate (get API key from Runpod → Settings → API Keys)
runpodctl config --apiKey <key>
```

## Build and push the image

The pod runs a Docker image that holds vivace and its dependencies. You build
the image on your own machine and push it to GHCR.

### How to tag the image

Do not use `:latest` for everything. Tag the image so that each push can be
identified and rolled back. The table lists the tags and what each is for.

| Tag | Purpose |
|---|---|
| `vivace:test` | The first push, to check the build itself before any cloud machine is started. Iterate locally with this tag. |
| `vivace:v0.1.0` | A tagged release. Bump it for each meaningful change to the dependencies, the Dockerfile or the stack. |
| `vivace:<git-sha>` | One per commit, for full reproducibility: the pod that ran experiment X used image `vivace:abc1234`. |
| `vivace:latest` | An alias for the most recent stable tag. Update it only after a `vivace:v0.x.y` has proved itself. |

In practice, when you work alone, tag every push with both `:vX.Y.Z` and
`:<git-sha>`. Keep `:latest` for the version that you would let someone else
use.

### Build the image locally

Build with the `:test` tag first. This only confirms that the Dockerfile is
valid. The comments in the block say how long the build takes.

```bash
# From the repo root (wherever you cloned vivace)
cd /path/to/vivace

# Build with the `:test` tag first — just confirms the Dockerfile is valid
docker build -f docker/Dockerfile -t vivace:test .
# ~15 min first time (CUDA base download + uv sync of vLLM/torch).
# Subsequent rebuilds with cached layers are ~2 min if only source changed.
```

If the build fails, the most likely cause is `uv sync` on some dependency. Fix
the Dockerfile and retry. The `:test` tag is meant for this kind of iteration.

### Tag and push to GHCR

Use `docker/push.sh` to tag and push. The script derives `<git-sha>` from
`HEAD` and lowercases the image path. It warns if your working tree has
uncommitted changes, because those would make the `<git-sha>` tag misleading.

The default `GH_USER` is hard-coded in the script. Before the first push, edit
`docker/push.sh` once and set it to your own GitHub handle, in lowercase.

```bash
docker/push.sh v0.1.0              # push :v0.1.0 and :<git-sha>
docker/push.sh v0.1.0 --latest     # also push :latest if this is stable
docker/push.sh v0.1.0 --yes        # no dirty-tree prompt
GH_USER=foo docker/push.sh v0.1.0  # override the default username
```

The first push is the slow one: about 10-20 min for about 10 GB on a home
upload line. Later pushes send only the layers that changed, which typically
takes seconds to minutes.

### Check the image on GHCR

Visit `https://github.com/<your-github-username>?tab=packages`. You should see
`vivace` listed with the tags that you pushed. Click it to confirm the tag
list and the visibility.

## Create a Network Volume (one-time)

A Network Volume is storage that persists when a pod restarts. Use one for the
checkpoints and the HF cache, so that a new pod does not download the 3GB of
Qwen weights again.

In the web UI, open **Network Volumes** and click **Create**, with these
settings:

- **Size:** 500 GB
- **Datacenter:** the one in which you will launch pods, for example CA-OR-1.
  Pick one that has H100 SXM Secure stock. The pod creation page shows the
  current availability.
- **Name:** `vivace-shared`

The volume costs 500 GB × $0.07/mo = $35/mo. It is billed monthly even when no
pods are running, so delete and recreate it if you will not use it for more
than 2 weeks.

## Launch a pod

There are two pods: a cheap one that validates the image and the config, and
a faster one for the experiments.

### First pod: 2× A100 80GB SXM (cheapest validation, ~$2.98/hr)

Use this pod for the first end-to-end test. It has the same 80 GB of memory as
an H100, so the existing 2× 80GB config runs unchanged, at about half the
compute. It costs ~$3/hr against ~$6/hr, at half the speed, so a full run costs
about the same. The saving is on smoke tests, debugging and idle time.

**In the web UI:**

1. Click **Deploy**, then **GPU Pod**. Filter by `A100 SXM` and **Secure
   Cloud**.
2. Select **2× A100 80GB SXM** ($1.49/hr each).
3. Under **Pod Template**, click **Edit Template** and set these fields:
   - **Container Image:** `ghcr.io/<your-github-username>/vivace:v0.1.0`. Use
     the exact tag that you pushed. Avoid `:latest` unless you have promoted
     that tag.
   - **Container Registry Credentials:** only needed if the GHCR package is
     private (see
     [Pulling private images on Runpod](#pulling-private-images-on-runpod)).
   - **Container Disk:** 50 GB. The image is unpacked here, and the ~15 GB
     image needs ~30 GB unpacked.
   - **Volume:** attach the `vivace-shared` Network Volume, with the mount
     path `/workspace`.
   - **Expose:** TCP 22 (SSH). Some templates also expose 8888 for Jupyter,
     which is not needed here.
   - **Environment Variables:** add them in the UI, or with `--env` if you use
     the CLI:
     - `WANDB_API_KEY=<your wandb key>`, so that runs sync to wandb.
     - `HF_TOKEN=<your hf token>`, which is only needed for gated models.
4. Click **Deploy On-Demand**. A Secure pod boots in ~60–90 sec.

**From the CLI** (after `runpodctl config`):

```bash
runpodctl pod create \
    --name vivace-2xa100 \
    --image ghcr.io/<your-github-username>/vivace:v0.1.0 \
    --gpu-id "NVIDIA A100-SXM4-80GB" --gpu-count 2 \
    --container-disk-in-gb 50 \
    --network-volume-id <volume-id-from-web> \
    --ports "22/tcp" \
    --env "{\"WANDB_API_KEY\": \"$WANDB_API_KEY\"}"
```

`runpodctl gpu list` prints the ids of all GPU types. These are the flags of
December 2026. An older `runpodctl` has the command `create pod` with other
flags, so update it first.

### Pod for real experiments: 2× H100 80GB SXM (~$5.98/hr)

Once the A100 validation passes, switch to H100 SXM for the actual research
runs. Use the same template and change only the GPU type:

- Web UI: filter by `H100 SXM` and `Secure Cloud`, and select 2× H100 80GB SXM.
- CLI: `--gpu-id "NVIDIA H100 80GB HBM3" --gpu-count 2`.

### Pulling private images on Runpod

If you kept the GHCR package private, Runpod needs your PAT to pull the image:

1. In Runpod, open **Settings**, then **Container Registry Auth**, and click
   **Add Registry**.
2. Enter the registry URL `ghcr.io` and the username
   `<your-github-username>`, and paste your PAT as the password.
3. In the pod template, select this credential under "Container Registry
   Credentials".

It is easier to make the package public. That is a one-time setting on the
GHCR side, and there are no credentials to manage afterwards.

## Connect and run

Once the pod shows "Running", copy its SSH command from the web UI
(**Connect**, then "SSH over exposed port"). After `-i`, name the key that you
registered in [step 2](#2-ssh-key-for-runpod). With the new key of that step,
it looks like this:

```bash
ssh root@<pod-ip> -p <port> -i ~/.ssh/runpod_ed25519
```

The venv is active after the login. The code is in `/opt/vivace`. Bring it up
to date and run a short smoke test:

```bash
# Pull the latest code (image was built at push time; the running repo
# inside the container may be behind by a few commits)
cd /opt/vivace
git pull
uv sync --no-dev --frozen  # only re-runs if uv.lock changed

# Sanity smoke — 5-step run to confirm everything wires up
torchrun --nproc_per_node=1 -m vivace.scripts.train \
    --config vivace/configs/math/cispo_2x80GB.yaml \
    --num-steps 5 \
    --run-dir /workspace/checkpoints/smoke_$(date +%Y%m%d_%H%M%S)

```

A healthy run prints a log line for every step, like the one shown under
[Check the trainer's memory peak per step](#check-the-trainers-memory-peak-per-step-in-the-training-log).
If the run fails, see [Troubleshooting](#troubleshooting).

### Colocated or disaggregated on the same 2 GPUs

vivace has two modes. Both use the same hardware, 2 GPUs of equal class, but
they lay the work out differently:

- **Disaggregated** pins the trainer to GPU 0 and the vLLM rollout engine to
  GPU 1. Rollout is the phase in which the model samples answers. The two
  communicate through a push of weight tensors from the trainer to vLLM every
  step.
- **Colocated** runs the trainer and vLLM together on every rank, that is on
  every GPU. vLLM sleeps during the backward pass and wakes for the next
  rollout. The ranks combine their gradients with a DDP all-reduce.

The table compares the two modes row by row. In it, bs is the batch size
(problems per micro-batch), gs is the group size (answers sampled per problem)
and accum is the number of gradient-accumulation steps. A trajectory is one
sampled answer.

| Aspect                | Disaggregated                       | Colocated                                |
|---|---|---|
| Config                | `math/cispo_2x80GB.yaml`            | `math/cispo_2x80GB_colo.yaml`            |
| `--nproc_per_node`    | `1`                                 | `2`                                      |
| GPU 0                 | trainer                             | trainer + vLLM (sleep/wake)              |
| GPU 1                 | vLLM rollout                        | trainer + vLLM (sleep/wake)              |
| Trajectories / step   | `bs × gs × accum = 8×8×1 = 64`      | `bs × gs × accum × ranks = 4×8×2×2 = 128`|
| Cross-device comms    | weight push from trainer to vLLM per step | DDP gradient all-reduce per step   |

Launch the mode that you want with one of the two commands below. Replace
`<hw>` with a tag for your hardware, for example `2xa100`, `2xh100` or
`2xrtx6000pro`.

```bash
# Disaggregated — 1 trainer + 1 vLLM, --nproc_per_node=1
torchrun --nproc_per_node=1 -m vivace.scripts.train \
    --config vivace/configs/math/cispo_2x80GB.yaml \
    --wandb-group cispo_math_qw25_1.5b_ep2_lr2e5_disagg_<hw> \
    --run-dir /workspace/checkpoints/cispo_math_disagg_<hw>_$(date +%Y%m%d_%H%M%S)

# Colocated — DDP across ranks, trainer + vLLM on every rank, --nproc_per_node=2
torchrun --nproc_per_node=2 -m vivace.scripts.train \
    --config vivace/configs/math/cispo_2x80GB_colo.yaml \
    --wandb-group cispo_math_qw25_1.5b_ep2_lr2e5_colo_<hw> \
    --run-dir /workspace/checkpoints/cispo_math_colo_<hw>_$(date +%Y%m%d_%H%M%S)
```

The two configs have **different global batches by default**: 64 and 128
trajectories per step. That is intentional. Each layout has its own best
point of memory and throughput. The goal of the comparison is to find the best
operating point of each mode, not to force an ablation at matched batch.

The same logic applies as we scale up. On 8-GPU runs the split of the GPUs
itself becomes a tuning knob, for example 2 rollout GPUs and 6 trainer GPUs,
with different batch sizes on each side. Such a split needs a change in the
trainer, because disaggregated mode pairs every trainer GPU with one rollout
GPU today. Compare the best of one mode with the best of the other, not curves
at matched batch.

## Verify GPU memory utilization

After you launch a training run, check that both GPUs are well used. Free
memory means that you can raise the batch size for faster training. Memory at
the limit means that the config is at its limit. Do not push it further, or
the run will go out of memory (OOM).

### Watch `nvidia-smi` live

Open a second SSH session into the pod and run:

```bash
nvidia-smi -l 2  # refreshes every 2 sec
```

Look at the **Memory-Usage** column of both GPUs during a step. The table says
what is healthy and what is not.

| GPU | What you want to see | What is bad |
|---|---|---|
| **GPU 0 (trainer)** | 50–70 GB used (out of 80) at the peak of the train phase, and a drop to ~30 GB between steps. | Stuck at 78–80 GB: there is a risk of OOM, so reduce the batch. Under 30 GB: the GPU is under-used, so raise `batch_size`. |
| **GPU 1 (vLLM rollout)** | 64 GB used all the time. This is 0.8 × 80 GB, which vLLM reserves in advance. The **actual KV usage** is not visible here. | Nothing can be read here, because the 64 GB reservation is always shown. See below for the real KV utilization. |

The trainer's GPU is the one to watch in nvidia-smi. vLLM allocates its whole
budget once at startup, so its nvidia-smi number is misleading.

### Check the trainer's memory peak per step (in the training log)

vivace prints the state of the trainer's memory allocator on every log line:

```
[cispo/rloo LoRA r=16 ...] Step 0050 | ... | 1525 tok/s 19s/step | 1395s
    alive=100.0% spread_mean=2.475 ... mem_alloc=4.89G mem_res=4.95G mem_peak=12.50G
```

- `mem_alloc` is the memory of the PyTorch tensors in use now (~5 GB at idle
  for 1.5B).
- `mem_res` is the pool that PyTorch's allocator has reserved.
- `mem_peak` is the peak since the last reset, that is between the previous
  step and this one. This is the number to watch.

**`mem_peak` should land in the 50–70 GB range during the forward and backward
pass** on an 80 GB card. `cispo_2x80GB.yaml` (batch size 8, group size 8, at
most 1024 new tokens) peaks at ~52 GB with gradient checkpointing (GC) on and
at ~78 GB without it. What to do with the number:

- If you see 25–35 GB consistently, the trainer is under-used. Raise
  `batch_size` or `group_size`.
- If you see 75+ GB or hit OOM, reduce `batch_size`. GC is already on in the
  disaggregated config. The colocated configs run with GC off, so switch it on
  there first.

### Check how much of its KV cache vLLM really uses

The KV cache is the memory in which vLLM keeps the attention keys and values
of the sequences that it is generating. With `VLLM_LOGGING_LEVEL=INFO` set
(vivace sets `WARNING` by default), vLLM prints a line at engine start with the
KV cache budget that it computed:

```
INFO ... [kv_cache_utils.py] GPU KV cache size: <N> tokens, Maximum concurrency for 1,536 tokens per request: <X>x
```

`Maximum concurrency for 1,536 tokens` means that vLLM can hold `<X>` concurrent
sequences of that context length in the pre-allocated budget. If that number
is much higher than `vllm_max_num_seqs` (256), the KV cache is larger than what
we ask for. That is fine as headroom, but we will not use it unless we raise
the concurrency.

To see the real KV usage during a run, let vLLM print its statistics. vivace
switches them off. Set `disable_log_stats=False` in
`vivace/rollout/vllm_worker.py`, and start the run with
`VLLM_LOGGING_LEVEL=INFO`. While it generates, vLLM then prints such a line
about every 10 seconds:

```
INFO ... [loggers.py] Engine 000: Avg prompt throughput: <N> tokens/s, Avg generation throughput: <N> tokens/s, Running: 64 reqs, Waiting: 0 reqs, GPU KV cache usage: 18.2%, ...
```

**`GPU KV cache usage:` is the number to watch.** If it stays below ~50%
during the rollout phase, vLLM has plenty of room, and we can do one of three
things:

- Raise `vllm_max_num_seqs`, for more concurrency at the same context length.
- Raise `vllm_max_model_len`, for longer sequences (math, AIME).
- Raise `group_size` or `batch_size` on the trainer's side, for more rollout
  demand.

If it stays at 95% or more, vLLM is the bottleneck. The easiest fix is a
bigger `gpu_memory_utilization`. It is 0.8 now and can go to 0.9 on a
dedicated rollout GPU, because nothing else uses that card.

### Rule of thumb for the first run

Run a 10-step smoke test. Watch `mem_peak` (trainer) and the KV cache usage of
vLLM (see above). Decide from those numbers whether the next run should
raise the batch size further. The current configs (64 trajectories per step
disaggregated, 128 colocated) are conservative starting points that assume
~50% utilization. You will likely have room on both sides to go to 192 or 256.

## Monitor the run and shut the pod down

These are the ways to follow a run, and the two steps that stop the billing:

- **wandb.** Runs sync automatically if `WANDB_API_KEY` is set. The group is
  the `--wandb-group` from above:
  `cispo_math_qw25_1.5b_ep2_lr2e5_{disagg,colo}_<hw>`.
- **Live metrics in the pod.** The trainer logs to stdout only. Launch it
  inside tmux and reattach to read the log, or watch `nvidia-smi -l 2`.
- **Stop the pod** when training finishes (web UI, **Stop**). A stopped pod
  costs $0 for compute. The network volume keeps billing at ~$1.20/day.
- **Delete the pod** if you will not use it for more than 24h. The container
  disk ($0.10/GB/mo) keeps billing until the pod is deleted.

## Rough cost budget

The table estimates what Phase 1 costs on each of the two pods. Each row is
one activity.

| Activity | 2× A100 SXM (~$3/hr) | 2× H100 SXM (~$6/hr) |
|---|---|---|
| First image push (one-time) | $0 (your bandwidth) | $0 |
| Smoke test (~5 min) | <$0.30 | <$0.50 |
| CISPO 200-step run (27 s/step measured on 2× A100, so ~90 min, and about half on H100) | ~$4.50 | ~$4.50 |
| Network volume per month (idle) | $35 | $35 |
| 3-seed sweep × full run | ~$13.50 | ~$13.50 |

Suggested order: do the smoke test and the first 200-step run on 2× A100 (~$5
in total) to validate the image and the config. Then switch to 2× H100 for the
actual research runs and the seed sweeps.

For Phase 2 (4× and 8×), raise `--gpu-count` and use
`math/cispo_{4x,8x}80GB_colo.yaml` (`--nproc_per_node=4`/`8`, 256/512
trajectories per step). Run all scaling points on one 8-GPU node, on subsets
of its GPUs (`cluster_support.md`).

## Troubleshooting

Each entry names a failure and says what to do.

- **`ImportError: libcuda.so.1`.** The pod has no GPUs attached. Check that
  the template requests GPUs.
- **Slow first download of the Qwen weights.** Keep
  `HF_HOME=/workspace/hf_cache`, which the Dockerfile already sets. The cache
  is then on the volume, and later pods reuse it.
- **vLLM sleep/wake assertion (`freed_bytes >= 0`).** This happens in
  colocated mode only. The trainer's allocator pool grows over the steps and
  squeezes vLLM's pool. The trainer calls `empty_cache()` around sleep and
  wake to hold this off. Never set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` in colocated mode, because it
  breaks vLLM sleep.
- **NCCL timeout on weight sync.** Weight sync is the copy of the trained
  weights from the trainer to vLLM. Check that both `trainer_gpus` and
  `rollout_gpus` are on the same node. Multi-node NCCL needs additional set-up
  (Phase 4).
