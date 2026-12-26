"""One training run on the CPU: `python tests/toy_run.py <settings as JSON> <folder>`.

test_training_run.py starts it, in a process of its own, because the stand-ins below replace whole
modules. The model is tiny and random, the task is one-digit sums, and a stand-in takes the place of
the vLLM worker. Like vLLM, the stand-in loads the model for itself, and every sync writes into this
copy. It samples from the hash of the copy. So the test can compare all of its weights with the
policy after every sync, and a sync that is missing, late or wrong changes everything after it.

The rest is the real code: rollout, choice of groups, loss, optimizer, both sides of the weight
sync, evaluation, saving. What happened is written to <folder>/result<rank>.json.

The stand-ins use three names that are set at the end of this file, before the training starts:
`cfg`, `policy` (the model that is trained) and `start` (its copy from before the training).
"""

import copy
import hashlib
import inspect
import json
import os
import queue
import sys
import time
import types
import weakref
from importlib.machinery import ModuleSpec

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file

settings, out, rank = json.loads(sys.argv[1]), sys.argv[2], int(os.environ.get("RANK", 0))
torch.set_num_threads(1)

seen = types.SimpleNamespace(
    events=[],  # "generate", "sleep", "train", "wake", "sync" and "eval", in the order they came
    asked=[],  # what vLLM was asked for in every step
    vllm_seconds=[],  # and how long it took
    train_prompts=[],  # the problems of every step
    steps=[],  # what went into the training pass of every step
    evals=[],  # what every evaluation asked, and what came back
    wandb=[],  # what was sent to W&B
    sync_error=[],  # after every sync: the largest difference between vLLM's weights and the policy
    sync_hash=[],  # and the hash of all of vLLM's weights
    reference_error=[],  # reference log-probs against those of the model the run started from
    gpu=None,  # with two trainers: the one that this trainer took before it joined the other
)
rewards_before_the_choice = []  # of all groups sampled in this step


# ---------------------------------------------------------- stand-ins for wandb, vLLM, CUDA


def stand_in(name, **names):
    module = types.ModuleType(name)
    module.__spec__, module.__path__ = ModuleSpec(name, None), []
    module.__dict__.update(names)
    sys.modules[name] = module


stand_in(
    "wandb",
    init=lambda **k: None,
    finish=lambda: None,
    config=types.SimpleNamespace(update=lambda *a, **k: None),
    log=lambda metrics, step=None: seen.wandb.append({"step": step, **metrics}),
)
stand_in("vllm", LLM=object, SamplingParams=types.SimpleNamespace, __version__="stand-in")
stand_in("vllm.lora")
stand_in("vllm.lora.request", LoRARequest=object)
stand_in("vllm.distributed")
stand_in(
    "vllm.distributed.utils",
    StatelessProcessGroup=types.SimpleNamespace(create=lambda **k: None),
)
stand_in("vllm.distributed.device_communicators")

wire = queue.Queue()  # NCCL: the trainer puts a tensor in, vLLM takes it out


class Communicator:
    def __init__(self, group, device):
        pass

    def broadcast(self, tensor, src):
        wire.put(tensor.detach().clone())


class Receiver:
    def broadcast(self, buffer, src):
        buffer.copy_(wire.get(timeout=30))


stand_in("vllm.distributed.device_communicators.pynccl", PyNcclCommunicator=Communicator)

torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.set_device = lambda gpu: setattr(seen, "gpu", gpu)
torch.cuda.current_device = lambda: 0

storages = {}  # CUDA IPC: the handle is the address of the storage


def share_cuda(storage):
    storages[storage.data_ptr()] = storage
    return 0, storage.data_ptr(), storage.nbytes(), 0, b"", 0, b"", False


torch.UntypedStorage._share_cuda_ = share_cuda

# Two GPUs: two processes that talk over gloo.
init_process_group = dist.init_process_group


def init_gloo(*args, **kwargs):
    world_size = int(os.environ["WORLD_SIZE"])
    init_process_group("gloo", init_method=f"file://{out}/store", rank=rank, world_size=world_size)


ddp_models = []  # weak references: they do not keep a model


class CpuDDP(torch.nn.parallel.DistributedDataParallel):
    def __init__(self, model, device_ids=None, **kwargs):
        super().__init__(model, **kwargs)
        ddp_models.append(weakref.ref(self))


destroy_process_group = dist.destroy_process_group


def close_the_group():
    seen.ddp_models_at_the_end = sum(model() is not None for model in ddp_models)
    destroy_process_group()


dist.init_process_group = init_gloo
dist.destroy_process_group = close_the_group
torch.nn.parallel.DistributedDataParallel = CpuDDP

import vivace.rollout.vllm_worker  # noqa: E402  (these import what was replaced above)
import vivace.utils.distributed  # noqa: E402
from vivace.algos.policy_gradient import compute_token_logprobs  # noqa: E402
from vivace.envs import register_env  # noqa: E402
from vivace.envs.base import Env, Example  # noqa: E402
from vivace.rewards import extract_answer  # noqa: E402
from vivace.utils.ipc_sync import receiver_copy_loop  # noqa: E402
from vivace.utils.weight_sync import BufferPool, receiver_broadcast_loop  # noqa: E402


class CpuTorch:
    """torch, as vivace.utils.distributed sees it: reduce_metrics puts its numbers on "cuda:0"."""

    def __getattr__(self, name):
        if name == "device":
            return lambda *a, **k: torch.device("cpu")
        return getattr(torch, name)


vivace.utils.distributed.torch = CpuTorch()


# ---------------------------------------------------------- the model and its tokenizer

VOCABULARY = ["<pad>", "<eos>", "<answer>", "</answer>", "\n", " "]
VOCABULARY += list("0123456789+-=?:.") + list("abcdefghijklmQA")
ZERO, EOS, OPEN, CLOSE = VOCABULARY.index("0"), 1, 2, 3


def save_model_and_tokenizer(path):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    ids = {token: i for i, token in enumerate(VOCABULARY)}
    tokenizer = Tokenizer(models.WordLevel(ids, unk_token="?"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"</?answer>|[\s\S]"), "isolated")
    tokenizer.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<eos>", pad_token="<pad>"
    )
    tokenizer.save_pretrained(path)

    config = Qwen2Config(
        vocab_size=len(VOCABULARY),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        bos_token_id=None,
        eos_token_id=EOS,
        pad_token_id=EOS,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(path)
    return tokenizer


model_path = os.path.join(out, f"model{rank}")
tokenizer = save_model_and_tokenizer(model_path)


# ---------------------------------------------------------- the task


class Toy(Env):
    """One-digit sums.

    Random text is right one time in ten, and gets a little more reward the longer it is.
    """

    name, seed, n_test = "toy", 0, 31  # an odd number: two GPUs cannot share it equally

    def load_split(self, split):
        r = np.random.RandomState(self.seed + (split == "train"))
        pairs = r.randint(0, 9, (32 if split == "train" else self.n_test, 2)).tolist()
        return [
            Example(problem=f"{a}+{b}=?" + "." * a, answer=str((a + b) % 10), metadata={"id": i})
            for i, (a, b) in enumerate(pairs)
        ]

    def format_prompt(self, ex):
        return f"Q: {ex.problem}\nA: "

    @property
    def reward_fn(self):
        return lambda response, ex: self.reward_breakdown([response], [ex])[0][0]

    def reward_breakdown(
        self, responses, examples, response_token_counts=None, max_new_tokens=None
    ):
        right = [2.0 * (extract_answer(r) == ex.answer) for r, ex in zip(responses, examples)]
        tail = [len(r) / 100 for r in responses]
        rewards = [a + b for a, b in zip(right, tail)]
        if response_token_counts is not None:  # training, not evaluation
            rewards_before_the_choice.extend(rewards)
        return rewards, {"correct": right, "tail": tail}


class ToyShort(Toy):
    name, seed, n_test = "toy_short", 2, 22


answers = {}  # of the test problems, by prompt
seen.test_prompts = {}
for env in (Toy, ToyShort):
    register_env(env.name, env)
    problems = env().load_split("eval")
    prompts = [env().format_prompt(ex) for ex in problems]
    seen.test_prompts[env.name] = prompts
    answers.update(zip(prompts, [ex.answer for ex in problems]))


# ---------------------------------------------------------- the stand-in for the vLLM worker

FUSED = {  # vLLM keeps these layers as one tensor
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


def checkpoint_as_vllm_loads_it(path):
    weights = load_file(os.path.join(path, "model.safetensors"))
    for fused, parts in FUSED.items():
        for first in [name for name in weights if parts[0] in name]:
            pieces = [weights.pop(first.replace(parts[0], part)) for part in parts]
            weights[first.replace(parts[0], fused)] = torch.cat(pieces)
    return weights


def weight_in_policy(name, with_adapter):
    """A weight or a bias as the policy has it now. Its adapter, if it has one, is added on top."""
    layer_name, kind = name.rsplit(".", 1)
    layer = policy.get_submodule("base_model.model." + layer_name if cfg.use_lora else layer_name)
    base = getattr(layer, "base_layer", layer)
    value = getattr(base, kind).detach().float()
    if with_adapter and layer is not base and kind == "weight":
        down, up = layer.lora_A["default"].weight, layer.lora_B["default"].weight
        value = value + (up.float() @ down.float()).detach() * layer.scaling["default"]
    return value


def weight_vllm_should_hold(name):
    """What vLLM has to hold under this name after a sync, worked out from the policy.

    An example: "model.layers.0.self_attn.qkv_proj.weight" is q_proj, k_proj and v_proj of layer 0,
    one below the other. With LoRA, each of the three is base + scaling * B @ A.

    A sync over the disk sends only the adapter. vLLM then keeps the base model as it is, and adds
    the adapter itself.
    """
    if name.startswith("adapter:"):
        parameters = {k.replace(".default", ""): p for k, p in policy.named_parameters()}
        return parameters[name.removeprefix("adapter:")].detach().float()
    with_adapter = cfg.weight_sync_method != "disk"
    for fused, parts in FUSED.items():
        if fused in name:
            pieces = [name.replace(fused, part) for part in parts]
            return torch.cat([weight_in_policy(piece, with_adapter) for piece in pieces])
    return weight_in_policy(name, with_adapter)


class Engine:
    def __init__(self, model_name, colocated, gpu_ids, enable_lora, dtype, **_):
        seen.engine = dict(
            gpu_ids=gpu_ids, colocated=colocated, enable_lora=enable_lora, dtype=dtype
        )
        self.colocated, self.asleep, self._current_lora = colocated, False, None
        self.weights = checkpoint_as_vllm_loads_it(model_name)
        self.llm = types.SimpleNamespace(generate=self._evaluate, reset_prefix_cache=lambda: None)

    # --- sampling

    def _sample(self, prompts, n, budget, greedy):
        assert not self.asleep, "generate on a sleeping engine"
        weights, requests = self._hash(), []
        for ids in prompts:
            outputs = []
            for i in range(n):
                key = repr((weights, list(ids), 0 if greedy else i))
                r = np.random.RandomState(int(hashlib.sha1(key.encode()).hexdigest()[:8], 16))
                tokens = r.randint(4, len(VOCABULARY), r.randint(4, budget + 1)).tolist()
                if r.rand() < 0.7:
                    tokens[-4:] = [OPEN, ZERO + int(r.randint(10)), CLOSE, EOS]
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                outputs.append(
                    types.SimpleNamespace(token_ids=tokens, text=text, finish_reason="stop")
                )
            requests.append(types.SimpleNamespace(outputs=outputs, prompt_token_ids=list(ids)))
        return requests

    def generate(self, prompt_token_ids, n, max_tokens, temperature, top_p, **_):
        seen.events.append("generate")
        seen.asked.append([len(prompt_token_ids), n, temperature, top_p, max_tokens])
        seen.train_prompts.append([tokenizer.decode(ids) for ids in prompt_token_ids])
        start = time.perf_counter()
        requests = self._sample(prompt_token_ids, n, max_tokens, greedy=False)
        seen.vllm_seconds.append(time.perf_counter() - start)
        return requests, None

    def _evaluate(self, prompts, sampling, lora_request=None, **_):
        assert lora_request == self._current_lora, "evaluation without the adapter"
        seen.events.append("eval")
        ids = [tokenizer(p).input_ids if isinstance(p, str) else p for p in prompts]
        requests = self._sample(ids, sampling.n, sampling.max_tokens, greedy=True)
        asked = [tokenizer.decode(r.prompt_token_ids) for r in requests]
        given = [extract_answer(r.outputs[0].text) for r in requests]
        lengths = [len(r.outputs[0].token_ids) for r in requests]
        seen.evals.append(
            dict(
                budget=sampling.max_tokens,
                temperature=sampling.temperature,
                prompts=asked,
                right=[answer == answers.get(prompt) for answer, prompt in zip(given, asked)],
                answered=[answer != "" for answer in given],
                lengths=lengths,
                capped=[length >= sampling.max_tokens for length in lengths],
            )
        )
        return requests

    # --- sleeping

    def sleep(self):  # a second time does nothing, as in the real worker
        if not self.asleep:
            seen.events.append("sleep")
        self.asleep = True

    def wake_up(self):
        if self.asleep:
            seen.events.append("wake")
        self.asleep = False

    # --- new weights: through shared memory, through NCCL, or as an adapter on disk

    def init_ipc_sync(self, handles, specs):
        self.shared, self.specs = {}, specs
        for h in handles:
            storage = storages[h["ipc_info"][1]]
            view = torch.empty(0, dtype=h["dtype"])
            self.shared[h["name"]] = view.set_(storage, h["tensor_offset"], h["shape"], h["stride"])

    def update_weights_via_ipc(self):
        receiver_copy_loop(self.shared, self.weights, self.specs)
        self._after_sync()

    def init_weight_sync(self, **_):
        pass

    def update_weights(self, specs):
        buffers = BufferPool(torch.device("cpu"))
        receiver_broadcast_loop(self.weights, specs, Receiver(), 0, buffers)
        self._after_sync()

    def update_lora(self, path):
        seen.adapter_folder = path
        adapter = load_file(os.path.join(path, "adapter_model.safetensors"))
        assert len(adapter) == sum(p.requires_grad for p in policy.parameters())
        self.weights.update({"adapter:" + name: tensor for name, tensor in adapter.items()})
        self._current_lora = f"the adapter of sync {len(seen.sync_hash)}"
        self._after_sync()

    def _after_sync(self):
        assert not self.asleep, "sync into a sleeping engine"
        seen.events.append("sync")
        errors = [
            (weight.float() - weight_vllm_should_hold(name)).abs().max()
            for name, weight in self.weights.items()
        ]
        seen.sync_error.append(float(max(errors)))
        seen.sync_hash.append(self._hash())

    def _hash(self):
        data = b"".join(self.weights[name].numpy().tobytes() for name in sorted(self.weights))
        return hashlib.sha1(data).hexdigest()


vivace.rollout.vllm_worker.VLLMRolloutWorker = Engine

import vivace.train.trainer  # noqa: E402  (imports the worker by name)
from vivace.algos.types import RLConfig  # noqa: E402
from vivace.config import TrainerConfig  # noqa: E402

# ---------------------------------------------------------- the training pass, written down

rl_step = vivace.train.trainer.rl_step


def recorded_rl_step(*args, **kwargs):
    given = inspect.signature(rl_step).bind(*args, **kwargs).arguments
    passes = given["micro_batches"]
    seen.events.append("train")

    for p in passes:
        with torch.no_grad():
            logp, _, _ = compute_token_logprobs(
                start,
                p["full_ids"],
                p["plen"],
                temperature=cfg.rl.temperature,
                pad_token_id=p["pad_token_id"],
                response_lengths=p["response_lengths"],
            )
        seen.reference_error.append(float(((p["ref_logp"] - logp) * p["mask"]).abs().max()))

    step = dict(
        lr=given["optimizer"].param_groups[0]["lr"],
        passes=len(passes),
        sampled=rewards_before_the_choice[:],
        rewards=[x for p in passes for x in p["rewards"].tolist()],
        advantages=[x for p in passes for x in p["adv"].tolist()],
        lengths=[x for p in passes for x in p["response_lengths"].tolist()],
        answered=[extract_answer(text) != "" for p in passes for text in p["responses"]],
    )
    rewards_before_the_choice.clear()
    result = rl_step(*args, **kwargs)
    returned = ("loss", "kl", "clip_frac", "grad_norm", "seq_ratio_p50")
    seen.steps.append({**step, **{key: result[0][key] for key in returned}})
    return result


vivace.train.trainer.rl_step = recorded_rl_step


# ---------------------------------------------------------- the run

settings["rl"] = RLConfig(**settings["rl"])
cfg = TrainerConfig(
    **settings,
    model_name=model_path,
    # As when the recipe names no folder: every process has another one, and rank 0 decides.
    run_dir=os.path.join(out, f"run{rank or ''}"),
)
trainer = vivace.train.trainer.Trainer(cfg)
assert cfg.run_dir == os.path.join(out, "run")
os.makedirs(cfg.run_dir, exist_ok=True)
policy = trainer._inner_model
start = copy.deepcopy(policy).eval()
trainer.train()

before = dict(start.named_parameters())
changed = {name: not torch.equal(p, before[name]) for name, p in policy.named_parameters()}
trained = {name: p for name, p in policy.named_parameters() if p.requires_grad}
seen.trainable_but_unchanged = [name for name in trained if not changed[name]]
seen.frozen_but_changed = [name for name in changed if changed[name] and name not in trained]
seen.optimizer_steps = int(next(iter(trainer.optimizer.state.values()))["step"])
seen.stats = dict(  # the curves of the plots
    accuracy=trainer.stats.eval_accuracy,
    loss=[float(x) for x in trainer.stats.losses],
    kl=[float(x) for x in trainer.stats.kl_values],
)
seen.vocabulary = len(VOCABULARY)

file = "adapter_model.safetensors" if cfg.use_lora else "model.safetensors"
saved = load_file(os.path.join(cfg.run_dir, "final_model", file))
trained = {name.replace(".default", ""): p.detach() for name, p in trained.items()}
assert set(saved) == set(trained)
seen.saved_error = max(float((saved[name] - p).abs().max()) for name, p in trained.items())

with open(os.path.join(out, f"result{rank}.json"), "w") as f:
    json.dump(vars(seen), f)
