"""Copy the trained weights into vLLM.

This is `weight_sync_method: shared`. It works with trainer and vLLM on one GPU, and on two GPUs of
one machine. The other way, `disk`, is short: Trainer._sync_weights_disk.

vLLM runs in a process of its own and has its own copy of the model. For every weight that training
changes there is one buffer on vLLM's GPU. vLLM's process opens the buffers once (CUDA IPC: two
processes see the same GPU memory). After every training step the trainer fills them, and vLLM's own
loader copies them into its parameters, in place.

vLLM keeps q_proj, k_proj and v_proj in one tensor and gate_proj and up_proj in another. Its loader
knows that, so nothing here has to. docs/weight_sync_approaches.md compares other ways to do it.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.reduction import ForkingPickler

import torch
import torch.nn as nn
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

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


def lora_layers(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """(name of the weight in the checkpoint, peft's layer) for every layer that has an adapter."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for name, layer in base.named_modules():
        if hasattr(layer, "base_layer") and hasattr(layer, "lora_A"):
            yield f"{name}.weight", layer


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
