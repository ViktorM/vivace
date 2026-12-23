"""What one training step computes, in numbers, compared with stored numbers (stored_values.json).

In nine settings the real rollout_phase samples from a tiny random model (in one of them from a
stand-in for vLLM), scores and chooses. The real rl_step computes the loss and the gradients. So a
change of the sampled rows, a reward, the choice of groups, the loss or a gradient shows up as
another number. Runs on the CPU in about 8 s.

This file guards one step. The loop around it (order, learning rate, logging, evaluation, two GPUs)
is guarded by test_training_run.py.

A wanted change moves numbers too. Then look at which ones moved, and store the new ones:

    python -m tests.test_stored_values write
"""

import hashlib
import json
import os
import sys
import tempfile
import types

import pytest

from tests.cpu_process import run_on_cpu

STORED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stored_values.json")
END = 256  # the end token of the tiny model
COMMON = dict(
    batch_size=2,
    group_size=4,
    grad_accum_steps=2,
    optim_epochs=1,
    warmup_steps=3,
    lr=1e-3,
    kl_coef=0.02,
    max_new_tokens=12,
    adam_beta2=0.95,
    adam_eps=1e-6,
    temperature=0.9,
    top_p=0.95,
    adaptive_sampling=False,
    oversample_factor=1.0,
)
CASES = {
    "grpo": dict(loss_type="grpo", adv_type="grpo"),
    "dr_grpo": dict(loss_type="dr_grpo", adv_type="rloo"),
    "dapo": dict(loss_type="dapo", adv_type="rloo", clip_low=0.2, clip_high=0.28),
    "gspo": dict(
        loss_type="gspo",
        adv_type="rloo",
        clip_low=0.02,
        clip_high=0.05,
        optim_epochs=2,
        lr_restart=True,
        entropy_chunk_size=4,
    ),
    "cispo": dict(loss_type="cispo", adv_type="rloo", clip_cispo_high=1.1),
    "cispo_sequence": dict(
        loss_type="cispo", adv_type="rloo", clip_cispo_high=1.1, cispo_normalization="sequence"
    ),
    "rloo": dict(loss_type="rloo", adv_type="rloo"),
    "grpo_no_kl_adaptive": dict(
        loss_type="grpo",
        adv_type="grpo",
        kl_coef=0.0,
        adaptive_sampling=True,
        oversample_factor=2.0,
    ),
    "gspo_vllm": dict(  # the one case that samples with a stand-in for vLLM
        loss_type="gspo",
        adv_type="rloo",
        clip_low=0.05,
        clip_high=0.05,
        adaptive_sampling=True,
        oversample_factor=1.2,
    ),
}
# These have to be equal. The others may move by a ten-thousandth, as they do on another CPU.
EXACT = ("rows", "lengths", "asked_of_vllm", "set_up")


def compute(folder: str) -> dict:
    """All cases, in one process of its own: it registers an environment and runs nine trainers."""
    path = os.path.join(folder, "now.json")
    run_on_cpu([__file__, "compute", folder, path], folder, WANDB_MODE="disabled")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def now(tmp_path_factory):
    return compute(str(tmp_path_factory.mktemp("stored_values")))


@pytest.fixture(scope="module")
def stored():
    with open(STORED) as f:
        return json.load(f)


@pytest.mark.parametrize("case", CASES)
def test_one_step_gives_the_stored_numbers(case, now, stored):
    def same(key):
        old, new = stored[case][key], now[case][key]
        if key in EXACT:
            return new == old
        # A loss is the sum of positive and negative parts, so it can be close to zero.
        return new == pytest.approx(old, rel=1e-4, abs=1e-6 if key == "loss" else 1e-9)

    moved = {key: (stored[case][key], now[case][key]) for key in stored[case] if not same(key)}
    assert moved == {}


# ---------------------------------------------------------- the step, in its own process


def save_tiny_model(folder: str) -> None:
    """Two layers, the 256 byte symbols and an end token as vocabulary.

    The end token comes up now and then, so that the responses differ in length.
    """
    import torch
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2Tokenizer

    vocab = {c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))}
    Qwen2Tokenizer(vocab={**vocab, "<|endoftext|>": END}, merges=[]).save_pretrained(folder)
    config = Qwen2Config(
        vocab_size=END + 1,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=END,
        eos_token_id=END,
        bos_token_id=None,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config).eval()
    with torch.no_grad():
        ids = torch.randint(0, 256, (64, 12), generator=torch.Generator().manual_seed(1))
        h = model.model(ids).last_hidden_state.reshape(-1, 32).mean(0)
        model.lm_head.weight[END] = h / h.dot(h) * 3.1
    model.save_pretrained(folder)


def child(folder: str, path: str) -> None:
    """Computes the numbers of all settings and writes them to `path`.

    A step uses three policies, and here they have to differ. Otherwise the KL would be zero and no
    ratio would be clipped. The reference has no adapter. The policy that is trained has an adapter
    of fixed random numbers. The old policy, which counts as the one that sampled, has the same
    adapter times 1.25. An optimizer that only writes the gradients down leaves the weights alone,
    so the second epoch sees the same policies as the first.
    """
    import numpy as np
    import torch

    from vivace.algos.policy_gradient import compute_token_logprobs
    from vivace.algos.types import RLConfig
    from vivace.envs import Env, Example, register_env
    from vivace.train.trainer import Trainer, TrainerConfig

    torch.set_num_threads(1)
    model_path = os.path.join(folder, "model")
    save_tiny_model(model_path)

    class Toy(Env):
        """Prompts of 2 to 9 letters.

        The reward is the share of characters whose code has the parity of the prompt's length. So
        random text already differs in reward, and a response that is scored against another prompt
        gives another number.
        """

        name = "toy"

        def load_split(self, split):
            r = np.random.RandomState(1 if split == "train" else 2)
            words = [
                "".join(chr(97 + c) for c in r.randint(0, 26, r.randint(2, 10)))
                for _ in range(64 if split == "train" else 4)
            ]
            return [Example(problem=word, answer="1") for word in words]

        def format_prompt(self, ex):
            return ex.problem

        @property
        def reward_fn(self):
            def reward(response, ex, response_token_count=None, max_new_tokens=None):
                right = sum((ord(c) + len(ex.problem)) % 2 == 0 for c in response)
                return right / max(len(response), 1)

            return reward

    register_env("toy", Toy, overwrite=True)

    class VLLM:
        """Stands in for the vLLM worker. The responses depend on the prompt alone.

        It writes down what it was asked.
        """

        colocated = True

        def __init__(self, tokenizer):
            self.tokenizer, self.asked = tokenizer, []

        def sleep(self):  # a second time does nothing, as in the real worker
            if self.asked[-1] != "sleep":
                self.asked.append("sleep")

        def generate(self, prompt_token_ids, n, max_tokens, **k):
            assert all(ids and ids[0] != END for ids in prompt_token_ids), (
                "vLLM got a padded prompt"
            )
            sampling = [k.get("temperature"), k.get("top_p"), k.get("top_k")]
            self.asked.append([len(prompt_token_ids), n, max_tokens, *sampling])
            groups = [
                [self.answer(sum(ids) * 31 + g, max_tokens) for g in range(n)]
                for ids in prompt_token_ids
            ]
            return [types.SimpleNamespace(outputs=group) for group in groups], None

        def answer(self, seed, budget):
            r = np.random.RandomState(seed)
            length = int(r.randint(2, budget + 1))
            ids = [int(x) for x in r.randint(0, 256, length)]
            if length < budget:
                ids[-1] = END
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            return types.SimpleNamespace(token_ids=ids, text=text)

    class OnlyWriteDown(torch.optim.AdamW):
        """Keeps the clipped gradient that would be applied, and applies nothing."""

        def step(self, closure=None):
            self.grads = [p.grad.detach().clone() for g in self.param_groups for p in g["params"]]

    def digest(tensors) -> str:
        data = b"".join(t.detach().contiguous().numpy().tobytes() for t in tensors)
        return hashlib.sha256(data).hexdigest()[:12]

    def without_padding(x):
        """The rows of a pass. How wide they are padded is not what this test is about."""
        for row, length in zip(x["full_ids"], x["response_lengths"]):
            prompt, response = row[: x["plen"]], row[x["plen"] : x["plen"] + int(length)]
            yield torch.cat([prompt[prompt != END], response])

    results = {}
    for name, settings in CASES.items():
        rl = RLConfig(**{**COMMON, **settings})
        cfg = TrainerConfig(
            model_name=model_path,
            env_name="toy",
            eval_envs=["toy"],
            dtype="float32",
            attn_implementation="eager",
            use_vllm=False,
            eval_use_vllm=False,
            weight_sync_method="ipc",
            lora_rank=4,
            lora_alpha=6,
            max_prompt_tokens=8,
            num_steps=12,
            eval_n=4,
            seed=7,
            run_dir=os.path.join(folder, "not_written"),
            rl=rl,
        )
        trainer = Trainer(cfg)
        set_up = [
            len(trainer.train_data),
            trainer.seed,
            trainer.tokenizer.padding_side,
            len(trainer.optimizer.param_groups[0]["params"]),
            *(trainer.optimizer.defaults[k] for k in ("betas", "eps", "weight_decay")),
        ]
        rates = []
        for _ in range(cfg.num_steps):
            rates.append(trainer.optimizer.param_groups[0]["lr"])
            trainer.scheduler.step()

        # The policy that is trained: an adapter of fixed random numbers.
        adapters = [p for p in trainer.model.parameters() if p.requires_grad]
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for p in adapters:
                p.copy_(torch.randn(p.shape, generator=g) * 0.25)
        weights = digest(trainer.model.parameters())
        if name == "gspo_vllm":
            trainer.rollout_worker = VLLM(trainer.tokenizer)
        trainer.optimizer = OnlyWriteDown(adapters, lr=1e-3)

        torch.manual_seed(11)
        np.random.seed(11)
        trainer.step, trainer.kl_ema = 0, rl.kl_target
        passes = trainer.rollout_phase()

        # The old policy: the same adapter times 1.25.
        with torch.no_grad():
            keep = [p.clone() for p in adapters]
            for p in adapters:
                p.mul_(1.25)
            for x in passes:
                x["old_logp"], _, _ = compute_token_logprobs(
                    trainer.model,
                    x["full_ids"],
                    x["plen"],
                    temperature=rl.temperature,
                    pad_token_id=x["pad_token_id"],
                    response_lengths=x["response_lengths"],
                )
            for p, k in zip(adapters, keep):
                p.copy_(k)

        metrics = trainer.train_phase(passes)
        assert digest(trainer.model.parameters()) == weights, "a weight changed"

        grads = trainer.optimizer.grads
        results[name] = dict(
            rows=digest([row for x in passes for row in without_padding(x)]),
            lengths=[int(n) for x in passes for n in x["response_lengths"]],
            rewards=[float(x["rewards"].mean()) for x in passes],
            trained_tokens=float(sum(x["mask"].sum() for x in passes)),
            loss=metrics["loss"],
            kl=metrics["kl"],
            clip_frac=metrics["clip_frac"],
            entropy=metrics["entropy"],
            grad_norm=metrics["grad_norm"],
            grad_norms=[float(x.norm()) for x in grads],
            grad_sum=float(sum(x.double().sum() for x in grads)),
            learning_rates=rates,
            asked_of_vllm=getattr(trainer.rollout_worker, "asked", None),
            set_up=set_up,
        )
    with open(path, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compute"]:
        child(sys.argv[2], sys.argv[3])
    elif sys.argv[1:] != ["write"]:
        sys.exit("To store new numbers: python -m tests.test_stored_values write")
    else:
        with tempfile.TemporaryDirectory() as folder:
            values = compute(folder)
        with open(STORED, "w") as f:
            json.dump(values, f, indent=1)
        print("stored", STORED)
