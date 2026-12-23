"""Merged-buffer weight sync keeps the frozen base bit-identical (CPU).

peft's merge_adapter()/unmerge_adapter() do `w += delta; w -= delta` in bf16; the
two roundings leave a growing subset of base weights one ULP off. The sync path
now fills separate buffers from an untouched base instead.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from vivace.utils.weight_sync import (
    WeightReceiver,
    allocate_merged_buffers,
    build_param_specs,
    fill_merged_buffers,
    handles,
    lora_layers,
    sync_named_tensors,
)


class _Block(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=True)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.up_proj = nn.Linear(d, d, bias=False)   # not a LoRA target

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x)) + self.up_proj(x)


class _Model(nn.Module):           # a parent so names carry a dotted prefix, as in HF models
    def __init__(self):
        super().__init__()
        self.attn = _Block()

    def forward(self, x):
        return self.attn(x)


def _lora_model(seed=0, dtype=torch.bfloat16):
    torch.manual_seed(seed)
    base = _Model().to(dtype)
    pm = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.0))
    return pm


def _randomize_adapter(pm, scale=0.02):
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.normal_(0, scale)


def test_base_is_bit_identical_after_many_syncs():
    pm = _lora_model()
    base_before = {n: p.detach().clone() for n, p in pm.named_parameters() if n.endswith("base_layer.weight")}
    merged = allocate_merged_buffers(pm)
    assert set(merged) == {n for n, _ in lora_layers(pm)} == {f"attn.{t}.weight" for t in ("q_proj", "k_proj", "v_proj", "o_proj")}
    for _ in range(200):
        _randomize_adapter(pm)                     # a new adapter state every step, like training
        fill_merged_buffers(pm, merged)
    for n, p in pm.named_parameters():
        if n.endswith("base_layer.weight"):
            assert torch.equal(p, base_before[n]), n


def test_merged_buffer_matches_fp32_reference_and_peft_merge_within_one_ulp():
    pm = _lora_model(); _randomize_adapter(pm)
    merged = allocate_merged_buffers(pm)
    fill_merged_buffers(pm, merged)
    for name, mod in lora_layers(pm):
        w = mod.base_layer.weight.float()
        a, b = mod.lora_A["default"].weight.float(), mod.lora_B["default"].weight.float()
        ref = (w + mod.scaling["default"] * (b @ a)).to(torch.bfloat16)
        assert torch.equal(merged[name], ref), name                       # exactly the fp32-then-round value
    # peft's in-place merge rounds twice; it must agree to within one bf16 ULP
    snapshot = {n: p.detach().clone() for n, p in pm.named_parameters() if n.endswith("base_layer.weight")}
    pm.merge_adapter()
    for name, mod in lora_layers(pm):
        diff = (mod.base_layer.weight.float() - merged[name].float()).abs()
        ulp = torch.finfo(torch.bfloat16).eps * merged[name].float().abs().clamp_min(1e-8)
        assert (diff <= ulp + 1e-9).all(), name
    pm.unmerge_adapter()
    # ... and the in-place round trip is exactly the drift the buffers avoid
    assert any(not torch.equal(p, snapshot[n]) for n, p in pm.named_parameters() if n.endswith("base_layer.weight"))


def test_sync_names_resolve_targets_to_buffers_and_the_rest_to_params():
    pm = _lora_model(); _randomize_adapter(pm)
    merged = allocate_merged_buffers(pm); fill_merged_buffers(pm, merged)
    targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    specs, fusion_map = build_param_specs(pm, filter_fn=lambda n, _p: any(n.endswith(f".{t}.weight") for t in targets), fuse=True)
    named = sync_named_tensors(pm, merged)
    assert fusion_map == {"attn.qkv_proj.weight": ["attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight"]}
    assert {s.name for s in specs} == {"attn.qkv_proj.weight", "attn.o_proj.weight"}
    for comp in fusion_map["attn.qkv_proj.weight"] + ["attn.o_proj.weight"]:
        assert named[comp].data_ptr() == merged[comp].data_ptr(), comp     # targets ship from the buffers ...
    assert named["attn.up_proj.weight"].data_ptr() == pm.base_model.model.attn.up_proj.weight.data_ptr()  # ... the rest from the live param


def test_base_is_untouched_for_every_float_dtype():
    # For an fp32 base, `w.float()` is `w`: an in-place add on it would write the LoRA
    # delta into the frozen weights on every sync (the KL reference drifts, the delta
    # is applied twice). The buffers must be filled from a copy whatever the dtype.
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        pm = _lora_model(dtype=dtype)
        before = {n: p.detach().clone() for n, p in pm.named_parameters() if n.endswith("base_layer.weight")}
        merged = allocate_merged_buffers(pm)
        for _ in range(3):
            _randomize_adapter(pm)
            fill_merged_buffers(pm, merged)
        for n, p in pm.named_parameters():
            if n.endswith("base_layer.weight"):
                assert torch.equal(p, before[n]), (dtype, n)
        for name, mod in lora_layers(pm):                      # and the buffer really holds base + delta
            assert not torch.equal(merged[name], mod.base_layer.weight), (dtype, name)


def test_without_lora_every_parameter_has_a_buffer():
    """All weights are trained then, so all have to go to vLLM."""
    model = _Model()
    buffers = allocate_merged_buffers(model)
    fill_merged_buffers(model, buffers)
    weights = dict(model.named_parameters())
    assert set(buffers) == set(weights)
    for name, weight in weights.items():
        assert torch.equal(buffers[name], weight), f"{name} has another value"
        assert buffers[name].data_ptr() != weight.data_ptr(), f"{name}: no copy, the weight itself"


def test_other_kinds_of_adapters_are_refused():
    """DoRA also rescales the merged weight. The plain formula would send vLLM a wrong one."""
    model = get_peft_model(_Model(), LoraConfig(r=4, target_modules=["q_proj"], use_dora=True))
    with pytest.raises(NotImplementedError, match="only plain LoRA"):
        fill_merged_buffers(model, allocate_merged_buffers(model))


# ---------------------------------------------------------- the way into vLLM's process


def _sums(weights):
    return {name: float(tensor.double().sum()) for name, tensor in weights}


def _process_of_vllm(payload, pipe):
    """Opens the buffers as vLLM's process does. Sends back what vLLM's loader would get."""
    model = SimpleNamespace(load_weights=lambda weights: pipe.send(_sums(weights)))
    receiver = WeightReceiver()
    receiver.model_runner = SimpleNamespace(get_model=lambda: model)
    receiver.open_trainer_buffers(payload)
    while pipe.recv() == "load":
        receiver.load_trainer_buffers()


def test_another_process_opens_the_buffers_once_and_sees_every_new_filling():
    """The two processes share the memory. So nothing has to be sent again after a step."""
    model = _lora_model()
    buffers = allocate_merged_buffers(model)
    context = torch.multiprocessing.get_context("spawn")
    ours, theirs = context.Pipe()
    # daemon: it ends with this process, also when the test fails.
    process = context.Process(target=_process_of_vllm, args=(handles(buffers), theirs), daemon=True)
    process.start()
    seen = []
    for step in range(3):
        _randomize_adapter(model)
        fill_merged_buffers(model, buffers)
        ours.send("load")
        assert ours.poll(60), "no answer from the other process"
        seen.append(ours.recv())
        assert seen[-1] == _sums(buffers.items()), f"step {step}: the other process sees old values"
    ours.send("stop")
    process.join(30)
    assert process.exitcode == 0, "the other process has failed"
    assert seen[0] != seen[1] != seen[2], "the adapter did not change, so this test proves nothing"


class _Engine:
    """Takes the place of vllm.LLM. What vivace adds to vLLM's process is the real code."""

    def __init__(self):
        self.weights = {}                          # what vLLM's loader was given last
        self.receiver = WeightReceiver()
        model = SimpleNamespace(load_weights=self.weights.update)
        self.receiver.model_runner = SimpleNamespace(get_model=lambda: model)

    def collective_rpc(self, method, args=()):
        getattr(self.receiver, method)(*args)

    def reset_prefix_cache(self):
        return True


@pytest.fixture
def worker():
    pytest.importorskip("vllm")
    from vivace.rollout.vllm_worker import VLLMRolloutWorker

    worker = object.__new__(VLLMRolloutWorker)     # not __init__: that would start vLLM
    worker.llm = _Engine()
    return worker


def test_vllm_loads_what_the_trainer_has_put_into_the_buffers(worker):
    """The buffers are opened once. After that vLLM gets whatever they hold at that moment."""
    buffers = {"layer.weight": torch.zeros(3)}
    worker.connect_trainer(buffers)
    for value in (1.0, 2.0):
        buffers["layer.weight"].fill_(value)
        worker.load_trainer_weights()
        assert worker.llm.weights["layer.weight"].tolist() == [value] * 3


def test_a_copy_that_fails_and_a_cache_that_stays_stop_the_run(worker):
    """Otherwise vLLM would go on sampling from old weights, and nobody would hear of it."""

    def fails(method, args=()):
        raise RuntimeError(f"{method} failed in vLLM's process")

    worker.llm = SimpleNamespace(collective_rpc=fails, reset_prefix_cache=lambda: True)
    with pytest.raises(RuntimeError, match="load_trainer_buffers failed"):
        worker.load_trainer_weights()

    worker.llm = SimpleNamespace(
        collective_rpc=lambda method, args=(): [None], reset_prefix_cache=lambda: False
    )
    with pytest.raises(RuntimeError, match="prefix cache"):
        worker.load_trainer_weights()
