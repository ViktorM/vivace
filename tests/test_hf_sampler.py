"""HF sampler samples from softmax(logits / T), whatever the checkpoint's
generation_config.json says, and honours top_k (CPU, tiny random model)."""

from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, BatchEncoding, Qwen2Config

from vivace.eval.runner import _eval_generate_hf, _sample_generate_hf
from vivace.rollout.hf_sampler import sample_responses
from vivace.train.trainer import compile_layers

V, PAD = 200, 0


class _Tok:
    """Minimal left-padding tokenizer: a prompt is a string of space-separated ids."""
    eos_token_id = PAD
    pad_token_id = PAD

    def __call__(self, prompts, return_tensors="pt", padding=True):
        ids = [[int(t) for t in p.split()] for p in prompts]
        n = max(map(len, ids))
        return BatchEncoding({
            "input_ids": torch.tensor([[PAD] * (n - len(x)) + x for x in ids]),
            "attention_mask": torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids]),
        })

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in row) for row in ids]


def _model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                      pad_token_id=PAD, eos_token_id=PAD, attn_implementation="eager")
    return AutoModelForCausalLM.from_config(cfg)


PROMPTS = ["5 6 7", "8 9", "10 11 12 13"]


def _sample(model, seed, **kw):
    torch.manual_seed(seed)
    gen, *_ = sample_responses(model, _Tok(), PROMPTS, max_new_tokens=12,
                               temperature=1.0, top_p=1.0, device="cpu", **kw)
    return gen


def test_generation_config_sampling_defaults_do_not_leak():
    model = _model()
    # What Qwen2.5-*-Instruct ships in generation_config.json, made extreme: with
    # top_k=1 inherited, sampling would be deterministic regardless of the seed.
    model.generation_config.top_k = 1
    model.generation_config.repetition_penalty = 1.1
    assert not torch.equal(_sample(model, 1), _sample(model, 2))


def test_top_k_argument_is_applied():
    model = _model()
    enc = _Tok()(PROMPTS)
    greedy = model.generate(**enc, do_sample=False, max_new_tokens=12,
                            repetition_penalty=1.0, pad_token_id=PAD)
    # top_k=1 leaves one candidate per step, so sampling must reproduce greedy for any seed.
    assert torch.equal(_sample(model, 1, top_k=1), greedy)
    assert torch.equal(_sample(model, 2, top_k=1), greedy)


def test_generate_does_not_use_compiled_layers():
    """The trainer can compile the layers for its own passes. generate() calls them once for every
    new token, with a cache that grows, and would first have to compile code of its own."""
    model, env = _model(), SimpleNamespace(format_prompt=str)
    compile_layers(model, backend="eager")
    compiled = torch._dynamo.utils.counters["stats"]
    before = compiled["calls_captured"]
    _sample(model, 1)
    _eval_generate_hf(model, _Tok(), PROMPTS, env, batch_size=3, max_new_tokens=4, device="cpu")
    _sample_generate_hf(model, _Tok(), PROMPTS, env, k=2, max_new_tokens=4, temperature=1.0,
                        top_p=1.0, device="cpu")
    assert compiled["calls_captured"] == before, "generate() compiled code of its own"


def test_gsm8k_example_id_is_stable_across_processes():
    import subprocess
    import sys
    code = ("from vivace.envs.gsm8k import parse_gsm8k_row;"
            "print(parse_gsm8k_row({'question': 'q?', 'answer': 'r #### 4'}).metadata['id'])")
    ids = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={"PYTHONHASHSEED": seed, "PATH": ""}).stdout.strip()
           for seed in ("1", "2")}
    assert len(ids) == 1 and len(next(iter(ids))) == 12
