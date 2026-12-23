"""The weight copy on real GPUs: vLLM must hold exactly the trainer's weights.

A script, not collected by pytest. The trainer and vLLM on one GPU, then on two:

    CUDA_VISIBLE_DEVICES=0   python -m tests.test_weight_sync --model <model>
    CUDA_VISIBLE_DEVICES=0,1 python -m tests.test_weight_sync --model <model> --sampler 1

<model> is a name on the Hub or a folder. Start the script in the folder of the code that it should
test. It prints which package it has found there.

vLLM can compute SHA-256 checksums of its parameters. They are compared with those of the weights
that the trainer merged. No run is needed: the adapter is random. With two GPUs the allocator is set
as the launcher sets it for `mode: disaggregated`.
"""

import argparse
import hashlib
import os
import sys
import time

# vLLM keeps these weights as one, under a name of its own.
FUSED = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--trainer", type=int, default=0)
    p.add_argument("--sampler", type=int, default=0)
    p.add_argument("--all-weights", action="store_true", help="as in a run without LoRA")
    a = p.parse_args()
    colocated = a.trainer == a.sampler
    if not colocated:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.cuda.init()  # before vLLM's start, which hides the other GPUs for a moment
    import vivace
    from vivace.rollout.vllm_worker import VLLMRolloutWorker
    from vivace.utils.weight_sync import allocate_merged_buffers, fill_merged_buffers

    print(f"testing {os.path.dirname(vivace.__file__)}")
    worker = VLLMRolloutWorker(
        a.model,
        gpu_ids=[a.sampler],
        colocated=colocated,
        gpu_memory_utilization=0.35,
        max_model_len=2048,
    )
    torch.cuda.set_device(a.trainer)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    model = model.to(f"cuda:{a.trainer}")
    if not a.all_weights:
        targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets))
    moving = [p for n, p in model.named_parameters() if ".lora_B." in n] or list(model.parameters())
    before = [p.detach().clone() for p in moving]
    buffers = allocate_merged_buffers(model, f"cuda:{a.sampler}")
    worker.connect_trainer(buffers)

    def in_vllm() -> dict[str, str]:
        """The checksum of every weight of vLLM. It puts "dp0:pp0:...:" before every name."""
        sums = worker.llm.collective_rpc("compute_weight_checksums")[0]
        return {name.split(":")[-1]: digest for name, digest in sums.items()}

    def parts(name: str) -> list[str]:
        """The names that this weight of vLLM has in the checkpoint."""
        fused = next((f for f in FUSED if f in name), None)
        return [name.replace(fused, part) for part in FUSED[fused]] if fused else [name]

    def wanted(name: str) -> torch.Tensor | None:
        """What the trainer sent for this weight of vLLM. None: it is not trained."""
        names = parts(name)
        return torch.cat([buffers[n] for n in names]) if all(n in buffers for n in names) else None

    def digest(t: torch.Tensor) -> str:
        return hashlib.sha256(t.cpu().contiguous().view(-1).view(torch.uint8).numpy()).hexdigest()

    def copy() -> float:
        """One weight copy. Returns its seconds."""
        start = time.perf_counter()
        fill_merged_buffers(model, buffers)
        worker.load_trainer_weights()
        return time.perf_counter() - start

    @torch.no_grad()
    def move(noise: float) -> None:
        """Another policy: the untrained one plus noise."""
        for weight, old in zip(moving, before):
            weight.copy_(old + noise * torch.randn_like(old))

    def cached_tokens() -> int:
        """How many tokens of the same prompt vLLM finds in its prefix cache."""
        outputs, _ = worker.generate(
            prompt_token_ids=[list(range(100, 200))], n=1, temperature=0.0, top_p=1.0, max_tokens=1
        )
        return outputs[0].num_cached_tokens

    def error_of_a_failing_copy() -> str:
        """The error that arrives here when vLLM gets a weight that its model does not have.

        vLLM's process prints it as well, with a traceback.
        """
        worker.connect_trainer({"no_such_weight": next(iter(buffers.values()))})
        try:
            worker.load_trainer_weights()
        except Exception as e:
            return str(e)
        return ""

    checks = {}
    checkpoint = in_vllm()
    copy()
    checks["an untrained policy leaves the checkpoint as it is"] = in_vllm() == checkpoint
    cached_tokens()
    checks["the same prompt again is read from the cache"] = cached_tokens() > 0
    move(0.02)
    copy()
    checks["after a copy nothing cached is left"] = cached_tokens() == 0
    now = in_vllm()
    expected = {name: wanted(name) for name in checkpoint}
    changed = [n for n in now if now[n] != checkpoint[n]]
    trained = {n for n, t in expected.items() if t is not None}
    checks[f"exactly the trained weights changed ({len(changed)} of {len(now)})"] = (
        set(changed) == trained
    )
    lost = set(buffers) - {part for name in trained for part in parts(name)}
    checks[f"vLLM has a place for every trained weight {sorted(lost)[:3]}"] = not lost
    checks["and they are the trainer's, bit by bit"] = all(
        now[n] == digest(expected[n]) for n in trained
    )
    if colocated:
        worker.sleep()
        torch.cuda.empty_cache()
        worker.wake_up()
        move(0.02)
        copy()
        now = in_vllm()
        checks["the same after vLLM has slept"] = all(now[n] == digest(wanted(n)) for n in trained)
    seconds = sorted(copy() for _ in range(20))[10]
    move(0.0)
    copy()
    checks["back to the untrained policy: the checkpoint again"] = in_vllm() == checkpoint
    checks["a copy that fails in vLLM's process raises its error here"] = (
        "no_such_weight" in error_of_a_failing_copy()
    )
    for name, ok in checks.items():
        print(f"{'ok    ' if ok else 'FAILED'}  {name}")
    print(f"one copy of {len(buffers)} weights takes {seconds:.4f} s")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
