"""Copy the trained weights into vLLM.

vLLM runs in a process of its own and has its own copy of the model. For every weight that training
changes there is one buffer on vLLM's GPU. vLLM's process opens the buffers once (CUDA IPC: two
processes see the same GPU memory). After every training step the trainer fills them, and vLLM's own
loader copies them into its parameters, in place.

vLLM keeps q_proj, k_proj and v_proj in one tensor and gate_proj and up_proj in another. Its loader
knows that, so nothing here has to. docs/weight_sync_approaches.md compares other ways to do it.

The trainer does not use this yet. Its two ways are nccl (further down in this file) and ipc
(ipc_sync.py).
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler

import torch
import torch.nn as nn
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor
from torch.profiler import record_function

from vivace.utils.processes import end_with_the_run


def unwrap_model(model: nn.Module) -> nn.Module:
    """Strip DDP / torch.compile / peft wrappers. vLLM's model has none of these,
    so trainer-side names must match after stripping.
    """
    base = model
    for _ in range(4):  # safety: max 4 layers of wrapping
        if hasattr(base, "_orig_mod"):            # torch.compile
            base = base._orig_mod
        elif hasattr(base, "module") and not isinstance(base, nn.ModuleList):
            base = base.module                    # DDP / FSDP
        elif hasattr(base, "base_model") and hasattr(base.base_model, "model"):
            base = base.base_model.model          # peft
        else:
            break
    return base


def strip_wrapper_prefixes(name: str) -> str:
    """Remove DDP / torch.compile / peft prefixes from a parameter name."""
    prefixes = ("_orig_mod.", "module.", "base_model.model.")
    changed = True
    while changed:
        changed = False
        for p in prefixes:
            if name.startswith(p):
                name = name[len(p):]
                changed = True
    return name


# peft LoRA adapter names (A/B for linear, A/B for embedding, DoRA magnitude).
# When merge_adapter() has folded these into base_layer.weight, we don't broadcast
# them — they'd have no matching tensor on vLLM's enable_lora=False side.
_LORA_ADAPTER_TAGS = (
    ".lora_A.",
    ".lora_B.",
    ".lora_embedding_A.",
    ".lora_embedding_B.",
    ".lora_magnitude_vector.",
)


def _is_lora_adapter_param(name: str) -> bool:
    return any(tag in name for tag in _LORA_ADAPTER_TAGS)


def canonical_named_parameters(model: nn.Module):
    """Yield (canonical_name, parameter) from a possibly-peft-wrapped model.

    peft applies LoRA by replacing target modules with LoraLinear wrappers, so
    `q_proj` becomes a wrapper holding `base_layer` (the original Linear) plus
    `lora_A`/`lora_B`. `named_parameters()` then yields names like
    `...q_proj.base_layer.weight` for the base, plus the adapter params.

    For sync:
      - Strip `.base_layer.` so the name matches vLLM's plain HF naming.
      - Drop adapter params — the merged buffers (`fill_merged_buffers`) carry
        their effect under the base weight's canonical name.
    """
    base = unwrap_model(model)
    for name, p in base.named_parameters():
        if _is_lora_adapter_param(name):
            continue
        yield name.replace(".base_layer.", "."), p


def lora_layers(model: nn.Module):
    """Yield (canonical weight name, peft LoraLayer) for every LoRA-wrapped Linear."""
    base = unwrap_model(model)
    for name, mod in base.named_modules():
        if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            yield f"{name}.weight", mod


def allocate_merged_buffers(
    model: nn.Module, device: torch.device | str | None = None
) -> dict[str, torch.Tensor]:
    """One buffer for each weight that training changes.

    These are the LoRA targets, or every parameter without LoRA. The buffers are allocated once,
    because vLLM keeps reading these addresses. `device` None: next to the weights.
    """
    trained = {name: layer.base_layer.weight for name, layer in lora_layers(model)}
    trained = trained or dict(model.named_parameters())
    with memory_that_can_be_shared():
        return {
            name: torch.empty_like(weight, device=device, requires_grad=False)
            for name, weight in trained.items()
        }


@contextmanager
def memory_that_can_be_shared() -> Iterator[None]:
    """No expandable segments inside this block: another process cannot open such memory.

    The launcher switches them on when vLLM has a GPU of its own. torch 2.13 has no public function
    to switch them off for a moment. vLLM uses the same two private ones.
    """
    before = torch._C._accelerator_getAllocatorSettings()
    torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
    try:
        yield
    finally:
        torch._C._accelerator_setAllocatorSettings(before)


@torch.no_grad()
def fill_merged_buffers(model: nn.Module, buffers: dict[str, torch.Tensor]) -> None:
    """buffers[name] = base + scale * B @ A, computed in float32 and rounded once.

    Without LoRA a buffer gets the weight itself.

    The base weights are only read. peft can merge an adapter into them and take it out again, but
    in bfloat16 the two roundings do not cancel. After every step a few more of the "frozen" weights
    would be off by one unit in the last place. The reference of the KL term would drift, and the
    saved adapter would no longer give the trained policy.
    """
    layers = dict(lora_layers(model))
    if not layers:
        for name, weight in model.named_parameters():
            buffers[name].copy_(weight)
    for name, layer in layers.items():
        weight = layer.base_layer.weight
        # copy=True: otherwise float32 weights would come back themselves and be changed.
        merged = weight.to(torch.float32, copy=True)
        for adapter in layer.active_adapters:
            special = layer.use_dora.get(adapter) or layer.lora_bias.get(adapter)
            if special or not isinstance(layer.base_layer, nn.Linear):
                raise NotImplementedError(f"{name}: only plain LoRA on a Linear layer is merged")
            delta = layer.lora_B[adapter].weight.float() @ layer.lora_A[adapter].weight.float()
            merged.add_(delta, alpha=layer.scaling[adapter])
        buffers[name].copy_(merged.to(weight.dtype))
    # vLLM's process reads the buffers as soon as this returns, so the copies on both GPUs must be
    # finished.
    for device in {t.device for t in (*buffers.values(), *model.parameters())}:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def handles(buffers: dict[str, torch.Tensor]) -> bytes:
    """What another process needs to open the buffers.

    As plain bytes they pass through vLLM's message coder. It refuses Python functions unless
    VLLM_ALLOW_INSECURE_SERIALIZATION is set.
    """
    return bytes(ForkingPickler.dumps({name: reduce_tensor(t) for name, t in buffers.items()}))


class WeightReceiver:
    """What vLLM's process gains through LLM(worker_extension_cls=...).

    `collective_rpc` calls these methods by name. An error in vLLM's process is raised in the
    trainer, so a copy that fails stops the run.
    """

    def end_with_the_run(self) -> None:
        end_with_the_run()

    def open_trainer_buffers(self, payload: bytes) -> None:
        self.trainer_buffers = {}
        for name, (rebuild, args) in pickle.loads(payload).items():
            if rebuild is rebuild_cuda_tensor:
                # Argument 6 is the number of the GPU as the trainer counts. In vLLM's process this
                # GPU has number 0.
                args = (*args[:6], torch.cuda.current_device(), *args[7:])
            self.trainer_buffers[name] = rebuild(*args)

    def load_trainer_buffers(self) -> None:
        self.model_runner.get_model().load_weights(self.trainer_buffers.items())
        if torch.cuda.is_available():
            # The trainer may refill the buffers as soon as this returns.
            torch.cuda.synchronize()


def sync_named_tensors(model: nn.Module, merged: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Canonical name -> tensor to ship: the merged buffer for a LoRA target when
    `merged` is given, the live parameter's `.data` otherwise."""
    named = {n: p.data for n, p in canonical_named_parameters(model)}
    if merged:
        named.update(merged)
    return named


class BufferPool:
    """Reusable CUDA buffers keyed by (shape, dtype). Reuse across broadcasts —
    allocating per-param per-step would be slower than the disk-sync baseline.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self._pool: dict[tuple, torch.Tensor] = {}

    def get(self, shape: torch.Size | tuple, dtype: torch.dtype) -> torch.Tensor:
        key = (tuple(shape), dtype)
        buf = self._pool.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=dtype, device=self.device)
            self._pool[key] = buf
        return buf

    def clear(self) -> None:
        self._pool.clear()


@dataclass
class ParamSpec:
    """One parameter in the broadcast schedule. Sender + receiver iterate the same list."""
    name: str          # canonical (post-unwrap) name
    shape: tuple[int, ...]
    dtype: torch.dtype

# Fusion rules for trainer→vLLM name mapping. Suffix-based so they match
# any layer prefix (model.layers.{i}.self_attn.q_proj, etc.).
FUSION_GROUPS = [
    # (component_suffixes, fused_suffix)
    (("q_proj", "k_proj", "v_proj"), "qkv_proj"),
    (("gate_proj", "up_proj"),       "gate_up_proj"),
]


def build_param_specs(model: nn.Module, filter_fn=None, fuse=True) -> list[ParamSpec]:
    """Returns (specs sorted by name, fusion_map). `filter_fn(name, p) -> bool` keeps
    a subset (e.g. LoRA targets). Both sides iterate this same list, so the sort only
    makes the order deterministic.

    Names are canonical HF names (peft `.base_layer.` segments stripped, LoRA
    adapter params skipped). For LoRA models the sender resolves those names to
    the merged buffers (`sync_named_tensors`), never to the base weights.
    """
    named = dict(canonical_named_parameters(model))

    specs = []
    fusion_map = {}
    if fuse:
        # Fused groups are all-or-nothing: a group is kept iff ANY member
        # passes filter_fn (a fused tensor must ship whole if any slice
        # changed). Members of dropped groups also fail filter_fn
        # individually, so they can't leak through the leftover loop below.
        consumed = set()
        for comps, fused in FUSION_GROUPS:
            # Iterate both suffixes so qkv_proj.bias gets fused when present
            # (Qwen2.5 has bias on q/k/v). gate/up have bias=False in the same
            # family, so the `all-members-present` check below skips them.
            for suffix in ("weight", "bias"):
                for name in named:
                    if not name.endswith(f".{comps[0]}.{suffix}"):
                        continue

                    prefix = name[: -len(f".{comps[0]}.{suffix}")]
                    member_names = [f"{prefix}.{c}.{suffix}" for c in comps]

                    if not all(n in named for n in member_names):
                        continue  # partial group (e.g. no bias) — skip cleanly

                    if filter_fn is not None and not any(
                        filter_fn(n, named[n]) for n in member_names
                    ):
                        consumed.update(member_names)  # dropped, not leftovers
                        continue

                    fused_name = f"{prefix}.{fused}.{suffix}"
                    shapes = [named[n].shape for n in member_names]
                    # dim 0 is out-features for .weight ([h_out, h_in]) and the
                    # only dim for .bias ([h_out]); concat along dim 0 in both cases.
                    fused_shape = (sum(s[0] for s in shapes), *shapes[0][1:])
                    specs.append(ParamSpec(name=fused_name, shape=fused_shape,
                                            dtype=named[member_names[0]].dtype))
                    fusion_map[fused_name] = member_names
                    consumed.update(member_names)

        # Everything that wasn't consumed goes through as-is.
        for name, p in named.items():
            if filter_fn is not None and not filter_fn(name, p):
                continue

            if name not in consumed:
                specs.append(ParamSpec(name=name, shape=tuple(p.shape), dtype=p.dtype))
    else:
        for name, p in named.items():
            if filter_fn is not None and not filter_fn(name, p):
                continue
            specs.append(ParamSpec(name=name, shape=tuple(p.shape), dtype=p.dtype))
    specs.sort(key=lambda s: s.name)

    return specs, fusion_map


def allocate_fused_buffers(model, specs, device):
    """Pre-allocate persistent buffers for QKV/gate_up fusion. Call once at startup.
    """
    fused = {}
    for spec in specs:
        if "qkv_proj" in spec.name or "gate_up_proj" in spec.name:
            fused[spec.name] = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    return fused


def is_lora_param(name: str, _p: nn.Parameter) -> bool:
    """Unused, and inert as a build_param_specs filter: canonical names drop `lora_*`."""
    return "lora_" in name


def validate_filter_coverage(specs, fusion_map, target_modules) -> None:
    """Raise if any LoRA target produced no sync spec (directly or as a fused
    member). A silently-missed target would leave that module's weights frozen
    at vLLM's disk values forever while the trainer keeps updating them."""
    def _covered(target: str) -> bool:
        suffix = f".{target}.weight"
        for spec in specs:
            if spec.name.endswith(suffix):
                return True
            if any(m.endswith(suffix) for m in fusion_map.get(spec.name, ())):
                return True
        return False

    missing = [t for t in target_modules if not _covered(t)]
    if missing:
        raise ValueError(
            f"weight-sync filter produced no spec for LoRA target(s) {missing}; "
            f"their merged weights would never reach vLLM. Spec names: "
            f"{sorted(s.name for s in specs)[:8]}..."
        )


def sender_broadcast_loop(
    model: nn.Module,
    specs: list[ParamSpec],
    comm,
    src_rank: int = 0,
    fusion_map=None,
    fused_buffers=None,
    merged=None,
) -> None:
    """Trainer-side NCCL broadcast over `comm` (PyNcclCommunicator).

    Must run concurrently with the receiver's matching loop — `comm.broadcast`
    is a rendezvous. `specs` is the contract: sender + receiver iterate in the
    same order, or they deadlock / misroute tensors. `merged` (LoRA) maps target
    names to buffers filled by `fill_merged_buffers` before the call.
    """
    named = sync_named_tensors(model, merged)   # .data views: torch.cat(out=) refuses autograd-tracked inputs

    for spec in specs:
        if fusion_map and spec.name in fusion_map:
            components = [named[n] for n in fusion_map[spec.name]]
            torch.cat(components, dim=0, out=fused_buffers[spec.name])
            comm.broadcast(fused_buffers[spec.name], src=src_rank)
        else:
            comm.broadcast(named[spec.name], src=src_rank)

    with record_function("nccl_sender_sync"):
        torch.cuda.synchronize()


def receiver_broadcast_loop(
    vllm_named_params: dict[str, torch.Tensor],
    specs: list[ParamSpec],
    comm,
    src_rank: int,
    buffer_pool: BufferPool,
) -> None:
    """vLLM worker side: receive over NCCL, copy into vLLM's model tensors.

    Runs inside the worker subprocess via `collective_rpc`. Buffers come from
    a pre-allocated pool — per-step allocation would regress below disk-sync.
    """
    for spec in specs:
        buf = buffer_pool.get(spec.shape, spec.dtype)
        comm.broadcast(buf, src=src_rank)
        canonical_name = strip_wrapper_prefixes(spec.name)
        target = vllm_named_params[canonical_name]
        assert target.shape == buf.shape, f"{canonical_name}: vllm={tuple(target.shape)} sender={tuple(buf.shape)}"
        assert target.dtype == buf.dtype, f"{canonical_name}: dtype mismatch vllm={target.dtype} sender={buf.dtype}"
        target.data.copy_(buf)


def verify_weights_match(
    trainer_model: nn.Module,
    vllm_worker,
    tokenizer,
    test_prompt: str = "The capital of France is",
    atol: float = 5e-2,
    topk: int = 10,
) -> dict:
    """Check that trainer and vLLM produce matching next-token distributions.

    Tokenizes on the trainer side and passes `prompt_token_ids` to vLLM to
    rule out tokenization differences — any remaining disagreement is about
    weights, not BOS/EOS handling.

    `ok` gates only on top-1 match + top-5 overlap ≥ 0.6 (rank-based signals,
    scale-invariant). `max_logprob_diff` is kept as a diagnostic — it's noisy
    (0.1-0.5 even with identical weights) because bf16 forward noise grows
    with distribution peakedness.

    Interpretation:
      top_1_match=False     → real sync bug (argmax shifted)
      top_5_agreement < 0.6 → partial sync or extreme numerical drift
    """
    device = next(trainer_model.parameters()).device

    input_ids = tokenizer(test_prompt, return_tensors="pt").input_ids.to(device)
    prompt_token_ids = input_ids[0].tolist()

    trainer_model.eval()
    logits = trainer_model(input_ids).logits.float()   # (B, T, V)
    trainer_logits = logits[0, -1]                      # (V,)
    trainer_topk = torch.topk(trainer_logits, topk).indices.tolist()
    trainer_logp = torch.log_softmax(trainer_logits, dim=-1)
    trainer_model.train()

    # Pass prompt_token_ids so vLLM uses the same tokens as the trainer's forward pass.
    outputs, _ = vllm_worker.generate(
        prompt_token_ids=[prompt_token_ids],
        temperature=0.0, top_k=1, max_tokens=1, n=1,
        logprobs=topk,
    )
    vllm_logp_dict = outputs[0].outputs[0].logprobs[0]   # dict[int, Logprob]
    vllm_topk = sorted(vllm_logp_dict.keys(),
                       key=lambda t: vllm_logp_dict[t].logprob, reverse=True)[:topk]

    common = set(trainer_topk) & set(vllm_topk)
    top_k_agreement = len(common) / topk
    top_5_agreement = len(set(trainer_topk[:5]) & set(vllm_topk[:5])) / 5
    top_1_match = trainer_topk[0] == vllm_topk[0]

    diffs = [abs(trainer_logp[t].item() - vllm_logp_dict[t].logprob) for t in common]
    max_diff = max(diffs) if diffs else float("inf")

    ok = top_1_match and top_5_agreement >= 0.6

    return {
        "ok": ok,
        "top_1_match": top_1_match,
        "top_5_agreement": top_5_agreement,
        "top_k_agreement": top_k_agreement,     # diagnostic
        "max_logprob_diff": max_diff,
        "trainer_topk": trainer_topk,
        "vllm_topk": vllm_topk,
    }
