"""Training without padding gives the same numbers as training with padding.

    python -m pytest -q tests/test_training_without_padding.py

A training pass holds several responses of different length. With padding they are the rows of a
table, and every row is filled up to the width of the longest. Without padding the real tokens
lie one after the other in one row. `lay_in_one_row` shows both in a drawing.

Two things must hold. The numbers stay the same, and no response sees its neighbour in the row.
flash-attention keeps the neighbours apart. It runs only on a GPU, so on the CPU a stand-in takes
its place. The last test uses flash-attention itself. It is skipped on a machine without a GPU.
"""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import is_flash_attn_2_available

from vivace.algos.policy_gradient import (
    ONE_ROW_MODELS,
    build_response_mask,
    compute_kl,
    compute_token_logprobs,
    lay_in_one_row,
    rl_step,
    takes_one_row,
)
from vivace.algos.types import RLConfig
from vivace.train.trainer import compile_layers

PAD, VOCABULARY, TEMPERATURE = 0, 97, 0.7
# Rounding in float32 moves a log-prob of these models by less than 0.00001 nats. If a response
# sees its neighbour, a log-prob moves by 1 nat or more. The limit lies between the two.
LIMIT = 1e-4

# (prompt length, response length) of every row of a pass.
PASSES = {
    "mixed lengths": [(3, 9), (7, 2), (1, 6), (5, 4)],
    # flash-attention works in blocks of 64 or 128 tokens. The long response needs more than one.
    "one short and one long": [(40, 3), (2, 140)],
    "a response of one token": [(4, 1), (2, 7)],
    "no padding": [(4, 5), (4, 5), (4, 5)],
    "a single response": [(4, 5)],
    "padding id inside the responses": [(3, 6), (5, 4)],
}
# A type that is added to ONE_ROW_MODELS must pass these tests too.
every_model = pytest.mark.parametrize("kind", sorted({"qwen2", "qwen3", *ONE_ROW_MODELS}))
every_pass = pytest.mark.parametrize("name", PASSES)


def attention_on_the_cpu(module, query, key, value, attention_mask, scaling,
                         cu_seq_lens_q=None, **_):
    """Stands in for flash-attention: the same rules, written as a table of who sees whom.

    A token sees itself and the tokens before it. Two arguments narrow that down.
    `cu_seq_lens_q`, given without padding: only the tokens between the same two boundaries.
    `attention_mask`, given with padding: only the tokens that are not padding.
    """
    columns = query.shape[2]                                    # [rows, heads, columns, head size]
    sees = torch.ones(1, columns, columns, dtype=torch.bool).tril()         # [row, token, seen]
    if cu_seq_lens_q is not None:       # boundaries 0 5 9 give the responses 0 0 0 0 0 1 1 1 1
        response = torch.bucketize(torch.arange(columns), cu_seq_lens_q[1:], right=True)
        sees = sees & (response[:, None] == response)
    if attention_mask is not None:
        sees = sees & attention_mask[:, None].bool()
        sees = sees | torch.eye(columns, dtype=torch.bool)      # softmax over nothing gives NaN
    shared = query.shape[1] // key.shape[1]                     # query heads for one key head
    out = F.scaled_dot_product_attention(
        query, key.repeat_interleave(shared, 1), value.repeat_interleave(shared, 1),
        attn_mask=sees[:, None], scale=scaling)
    return out.transpose(1, 2), None


@pytest.fixture(autouse=True)
def flash_attention_on_the_cpu(monkeypatch):
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", attention_on_the_cpu)


def tiny_model(kind="qwen3", attention="flash_attention_2", dtype=torch.float32, layers=2):
    """A small Qwen model with random weights. The same call gives the same model."""
    torch.manual_seed(0)
    config = AutoConfig.for_model(
        kind, vocab_size=VOCABULARY, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, initializer_range=0.2,
        use_cache=False)        # the trainer switches the key-value cache off too
    model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    model.config._attn_implementation = attention       # from_config would insist on a GPU
    return model


def one_pass(name="mixed lengths"):
    """One of the `PASSES`, filled with random tokens."""
    torch.manual_seed(1)
    prompts = [torch.randint(1, VOCABULARY, (p,)) for p, _ in PASSES[name]]
    responses = [torch.randint(1, VOCABULARY, (r,)) for _, r in PASSES[name]]
    if name == "padding id inside the responses":
        for response in responses:
            response[[0, 2, -1]] = PAD      # Qwen ends a response with the id that also pads
    return table(prompts, responses)


def table(prompts, responses):
    """The table of a pass, as the trainer builds it: padding, prompt, response, padding."""
    prompt_len = max(len(p) for p in prompts)
    full_ids = torch.full((len(prompts), prompt_len + max(len(r) for r in responses)), PAD)
    for row, prompt, response in zip(full_ids, prompts, responses):
        row[prompt_len - len(prompt):prompt_len] = prompt
        row[prompt_len:prompt_len + len(response)] = response
    return SimpleNamespace(
        full_ids=full_ids, prompt_len=prompt_len, prompts=prompts, responses=responses,
        response_lengths=torch.tensor([len(r) for r in responses]))


def logprobs(model, batch, **options):
    """Log-probs, response mask and entropy of a pass, each [rows, columns - 1]."""
    return compute_token_logprobs(
        model, batch.full_ids, batch.prompt_len, TEMPERATURE, return_entropy=True,
        pad_token_id=PAD, response_lengths=batch.response_lengths, **options)


def both_ways(model, batch, **options):
    """First the results without padding, then the results with padding."""
    for train_without_padding in (True, False):
        yield logprobs(model, batch, train_without_padding=train_without_padding, **options)


def gradient(model, loss):
    """The gradient of `loss` for all trained weights, as one long vector."""
    model.zero_grad()
    loss.backward()
    return torch.cat([p.grad.flatten().float() for p in model.parameters() if p.requires_grad])


def largest(difference):
    return difference.abs().max().item()


def relative(new, old):
    """The length of the difference of two vectors, as a share of the length of `old`."""
    return ((new - old).norm() / old.norm()).item()


def tables_seen(layer):
    """The [rows, columns] of everything that goes through `layer` from now on."""
    seen = []
    layer.register_forward_hook(lambda _, inputs, out: seen.append(list(out.shape[:2])))
    return seen


def named_arguments(model, batch):
    """Everything that `model` is given by name for a pass."""
    given = {}
    model.register_forward_pre_hook(lambda _, args, named: given.update(named), with_kwargs=True)
    logprobs(model, batch)
    return given


# --- what the model computes ---------------------------------------------------------------------
@every_model
def test_the_layers_compute_only_real_tokens(kind):
    """This is the gain: a padding token costs as much time as a real one and changes nothing."""
    model, batch = tiny_model(kind), one_pass()
    seen = tables_seen(model.get_input_embeddings())
    logprobs(model, batch)
    real = sum(len(p) + len(r) for p, r in zip(batch.prompts, batch.responses))
    assert seen == [[1, real]], f"{real} real tokens, but the model computed a table of {seen[0]}"


@every_model
def test_the_output_head_computes_only_response_tokens(kind):
    """The head turns a state into one number for every word of the vocabulary. The loss reads
    them only for response tokens, and in memory they are the largest tensor of the pass."""
    model, batch = tiny_model(kind), one_pass()
    seen = tables_seen(model.get_output_embeddings())
    logprobs(model, batch)
    wanted = int(batch.response_lengths.sum())
    assert seen == [[1, wanted]], f"{wanted} response tokens, but the head computed {seen[0]}"


def test_the_row_looks_like_the_drawing():
    """The drawing in `lay_in_one_row` in numbers: 1 2 for `a a`, 11 12 13 for `A A A`."""
    full_ids = torch.tensor([[PAD, 1, 2, 11, 12, 13],
                             [3, 4, 5, 14, PAD, PAD]])
    row = lay_in_one_row(
        full_ids, real=full_ids != PAD,
        position_ids=torch.tensor([[0, 0, 1, 2, 3, 4],
                                   [0, 1, 2, 3, 0, 0]]),
        scored=build_response_mask(3, 6, torch.tensor([3, 1])).bool())
    assert {name: torch.as_tensor(value).tolist() for name, value in row.items()} == {
        "tokens": [[1, 2, 11, 12, 13, 3, 4, 5, 14]],
        "positions": [[0, 1, 2, 3, 4, 0, 1, 2, 3]],
        "boundaries": [0, 5, 9],
        "longest": 5,
        "predicts": [1, 2, 3, 7],
    }


def test_the_boundaries_are_one_int32_tensor():
    """flash-attention accepts only int32. torch.compile fails in bf16 if queries and keys get two
    tensors, even with the same numbers in them (torch 2.13)."""
    given = named_arguments(tiny_model(), one_pass())
    assert given["cu_seq_lens_q"].dtype == torch.int32
    assert given["cu_seq_lens_q"] is given["cu_seq_lens_k"]


@every_pass
def test_flash_attention_is_told_the_longest_length(name):
    """flash-attention computes no further than this in any response. If the number were too small,
    the end of a long response would hold whatever was in the memory, without an error."""
    given = named_arguments(tiny_model(), one_pass(name))
    longest = max(prompt + response for prompt, response in PASSES[name])
    assert (given["max_length_q"], given["max_length_k"]) == (longest, longest)


# --- the same numbers ----------------------------------------------------------------------------
@every_model
@every_pass
def test_the_log_probs_are_the_same(kind, name):
    """The loss, the importance ratio and the KL term are built from these numbers."""
    (new, _, _), (old, mask, _) = both_ways(tiny_model(kind), one_pass(name))
    moved = largest((new - old) * mask)
    assert moved < LIMIT, f"a log-prob moved by {moved:.2g} nats"


@every_model
@every_pass
def test_the_entropy_is_the_same(kind, name):
    """A run logs the entropy, and a loss may add it as a bonus."""
    (_, _, new), (_, mask, old) = both_ways(tiny_model(kind), one_pass(name))
    moved = largest((new - old) * mask)
    assert moved < LIMIT, f"an entropy moved by {moved:.2g} nats"


@every_pass
def test_the_mask_is_the_same(name):
    """The mask says which places of the table count. The losses multiply everything by it."""
    (_, new, _), (_, old, _) = both_ways(tiny_model(), one_pass(name))
    assert torch.equal(new, old)


def test_the_number_types_are_the_same():
    """A bf16 model gives bf16 log-probs. The mask and the entropy are float32, so that sums over
    many tokens keep their digits."""
    new, old = both_ways(tiny_model(dtype=torch.bfloat16), one_pass())
    assert [x.dtype for x in new] == [x.dtype for x in old] == [
        torch.bfloat16, torch.float32, torch.float32]


@every_model
@every_pass
def test_the_gradient_is_the_same(kind, name):
    """The update is made from the gradient, so this check matters most."""
    model, batch = tiny_model(kind), one_pass(name)
    new, old = (gradient(model, (logp * mask).sum()) for logp, mask, _ in both_ways(model, batch))
    moved = relative(new, old)
    assert moved < LIMIT, f"the gradient moved by {moved:.2%} of its length"


@every_model
@every_pass
@pytest.mark.parametrize("train_without_padding", [True, False])
def test_a_response_gets_the_numbers_it_has_alone(kind, name, train_without_padding):
    """vLLM samples a response from its prompt, without padding and without neighbours. Training
    must give it the same log-probs. The judge computes one response at a time and uses the
    attention code of transformers, not the stand-in."""
    batch, judge = one_pass(name), tiny_model(kind, "eager")
    logp, _, _ = logprobs(tiny_model(kind), batch, train_without_padding=train_without_padding)
    for i, (prompt, response) in enumerate(zip(batch.prompts, batch.responses)):
        logits = judge(torch.cat([prompt, response])[None]).logits[0, len(prompt) - 1:-1]
        alone = (logits / TEMPERATURE).log_softmax(-1).gather(-1, response[:, None])[:, 0]
        moved = largest(logp[i, batch.prompt_len - 1:][:len(response)] - alone)
        assert moved < LIMIT, f"response {i} is {moved:.2g} nats away from the same response alone"


@every_model
def test_a_response_does_not_see_its_neighbours(kind):
    """All responses lie in one row. If one saw another, its log-probs would depend on what else
    is in the pass. No error would say so."""
    model, batch = tiny_model(kind), one_pass()
    before, _, _ = logprobs(model, batch)
    for changed in range(len(batch.responses)):
        responses = list(batch.responses)
        responses[changed] = responses[changed] % (VOCABULARY - 1) + 1      # every token differs
        after, _, _ = logprobs(model, table(batch.prompts, responses))
        for other in set(range(len(responses))) - {changed}:
            moved = largest(after[other] - before[other])
            assert moved < LIMIT, (
                f"response {changed} changed, and response {other} moved by {moved:.2g} nats")


# --- the options of a run ------------------------------------------------------------------------
@pytest.mark.parametrize("entropy_grad", [True, False])
@pytest.mark.parametrize("entropy_chunk_size", [0, 1, 8, 1000])
def test_the_entropy_does_not_depend_on_its_slices(entropy_chunk_size, entropy_grad):
    """To save memory the entropy is computed in slices of `entropy_chunk_size` tokens. Without
    padding they are slices of the row. It has 21 response tokens here, so the last slice of 8 is
    a shorter one."""
    model, batch = tiny_model(), one_pass()
    _, mask, whole = logprobs(model, batch, train_without_padding=False, entropy_chunk_size=0)
    _, _, sliced = logprobs(
        model, batch, entropy_chunk_size=entropy_chunk_size, entropy_grad=entropy_grad)
    moved = largest((sliced - whole) * mask)
    assert moved < LIMIT, f"an entropy moved by {moved:.2g} nats"


def test_the_gradient_of_the_entropy_is_the_same():
    """A loss with an entropy bonus needs it."""
    model, batch = tiny_model(), one_pass()
    new, old = (gradient(model, (entropy * mask).sum())
                for _, mask, entropy in both_ways(model, batch, entropy_grad=True))
    moved = relative(new, old)
    assert moved < LIMIT, f"the gradient moved by {moved:.2%} of its length"


@every_model
def test_gradient_checkpointing_changes_no_gradient(kind):
    """Checkpointing runs every layer again in the backward pass. If the second run did not get
    the boundaries, the gradient would be wrong and the log-probs would still look right."""
    model, batch = tiny_model(kind), one_pass()
    logp, mask, _ = logprobs(model, batch)
    old = gradient(model, (logp * mask).sum())

    model.gradient_checkpointing_enable({"use_reentrant": False})
    runs = tables_seen(model.model.layers[0].self_attn.q_proj)
    logp, mask, _ = logprobs(model, batch)
    new = gradient(model, (logp * mask).sum())
    assert len(runs) == 2, "the layer did not run a second time, so checkpointing is off"
    moved = relative(new, old)
    assert moved < LIMIT, f"the gradient moved by {moved:.2%} of its length"


# --- the wrappers of the trainer -----------------------------------------------------------------
LORA = LoraConfig(task_type="CAUSAL_LM", r=4, target_modules=["q_proj", "v_proj"])


def lora_ddp_compile(model):
    """In the order of the trainer. The layers are compiled in place, inside the wrappers."""
    inner = get_peft_model(model, LORA)
    wrapped = DistributedDataParallel(inner)
    compile_layers(inner, backend="eager")
    return wrapped


WRAPPERS = {
    "LoRA": lambda model: get_peft_model(model, LORA),
    "DDP": DistributedDataParallel,
    "LoRA, DDP, torch.compile": lora_ddp_compile,
}


@pytest.fixture
def process_group(tmp_path):
    """DDP needs a group of processes. This group has one."""
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/group", rank=0, world_size=1)
    yield
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("name", WRAPPERS)
def test_a_wrapped_model_gets_the_same_gradient(name, process_group):
    """The type of the model and of its attention must be found inside the wrappers, and the
    boundaries must arrive there."""
    model, batch = WRAPPERS[name](tiny_model()), one_pass()
    assert takes_one_row(model) == (True, "qwen3 with flash_attention_2")
    new, old = (gradient(model, (logp * mask).sum()) for logp, mask, _ in both_ways(model, batch))
    moved = relative(new, old)
    assert moved < LIMIT, f"the gradient moved by {moved:.2%} of its length"


@pytest.mark.parametrize("name", ["DDP", "LoRA, DDP, torch.compile"])
def test_the_pass_goes_through_the_wrapper(name, process_group):
    """DDP averages the gradients of all GPUs. If the pass went straight to the model inside, every
    GPU would follow its own gradient, without an error. The numbers of a single process cannot
    show that, so this test counts the calls of the wrapper."""
    model, calls = WRAPPERS[name](tiny_model()), []
    model.register_forward_pre_hook(lambda *_: calls.append(name))
    logprobs(model, one_pass())
    assert calls == [name], "the pass did not go through the wrapper"


# --- the training step and the KL term -----------------------------------------------------------
def test_a_new_adapter_has_a_kl_of_zero():
    """The KL term compares the policy with the model without its adapter. A new adapter changes
    nothing yet, so the KL must be exactly 0."""
    model, batch = get_peft_model(tiny_model(), LORA), one_pass()
    policy, mask, _ = logprobs(model, batch)
    with torch.no_grad(), model.disable_adapter():
        reference, _, _ = logprobs(model, batch)
    assert compute_kl(policy, reference, mask).tolist() == [0, 0, 0, 0]


def training_step(train_without_padding):
    """One `rl_step` over two passes, in two epochs. Returns the change of the weights, the metrics
    of the step, and the [rows, columns] of everything the model computed."""
    model = tiny_model()
    before = torch.cat([p.detach().flatten() for p in model.parameters()])
    seen = tables_seen(model.get_input_embeddings())
    passes = []
    for batch in (one_pass("mixed lengths"), one_pass("no padding")):
        rows = len(batch.responses)
        mask = build_response_mask(
            batch.prompt_len, batch.full_ids.shape[1], batch.response_lengths)
        passes.append({
            "full_ids": batch.full_ids, "plen": batch.prompt_len, "mask": mask,
            "adv": torch.linspace(-1, 1, rows), "old_logp": None, "ref_logp": None,
            "token_count": mask.sum(dim=1), "responses": [""] * rows,
            "rewards": torch.zeros(rows), "pad_token_id": PAD,
            "response_lengths": batch.response_lengths})
    cfg = RLConfig(loss_type="gspo", kl_coef=0.0, temperature=TEMPERATURE, optim_epochs=2,
                   train_without_padding=train_without_padding)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    metrics, _ = rl_step(cfg, passes, model, None, optimizer, None, step=0, kl_ema=0.0)
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    return after - before, metrics, seen


def test_a_training_step_changes_the_weights_the_same_way():
    """The whole step with its loss and its optimizer: the setting changes only the speed."""
    (new, _, _), (old, _, _) = training_step(True), training_step(False)
    moved = relative(new, old)
    assert moved < LIMIT, f"the update moved by {moved:.2%} of its length"


def test_a_training_step_reports_the_same_metrics():
    """The curves of a run must not show which way it trained."""
    (_, new, _), (_, old, _) = training_step(True), training_step(False)
    assert new == pytest.approx(old, abs=LIMIT, rel=LIMIT)


@pytest.mark.parametrize("lora", [True, False], ids=["LoRA", "full fine-tuning"])
@pytest.mark.parametrize("train_without_padding", [True, False])
def test_the_reference_pass_follows_the_setting(train_without_padding, lora):
    """For the KL term the trainer also runs the reference model: the policy without its adapter,
    or a frozen copy. If this pass did not go the same way as the policy's, the KL of an unchanged
    policy would be rounding, not 0."""
    from tests.test_trim_padding import SHORT, _Env, _Tokenizer, _Worker
    from vivace.train.trainer import Trainer

    model = tiny_model()
    seen = tables_seen(model.get_input_embeddings())
    trainer = object.__new__(Trainer)       # no vLLM, no dataset: only what rollout_phase reads
    trainer.compiled_ref = None if lora else model
    trainer.compiled_model = trainer._inner_model = get_peft_model(model, LORA) if lora else None
    trainer.rl_cfg = RLConfig(batch_size=1, group_size=2, grad_accum_steps=1, kl_coef=0.1,
                              adaptive_sampling=False, train_without_padding=train_without_padding)
    trainer.cfg, trainer.device = SimpleNamespace(rl=trainer.rl_cfg), torch.device("cpu")
    trainer.tokenizer, trainer.env, trainer.rollout_worker = _Tokenizer(), _Env(), _Worker()
    trainer.train_data = [{"kind": SHORT, "prompt_tokens": 2}]      # responses of 3 and 2 tokens
    trainer.rollout_phase()
    expected = [[1, 9]] if train_without_padding else [[2, 5]]
    assert seen == expected, f"the reference model computed tables of {seen}, not {expected}"


def test_a_training_step_follows_the_setting():
    """`train_without_padding: false` is there for a comparison, so the padding must come back."""
    _, _, seen = training_step(False)
    assert seen == [[4, 16], [3, 9]] * 2, f"the model computed tables of {seen}"     # two epochs


# --- torch.compile -------------------------------------------------------------------------------
@pytest.fixture
def the_compiler_stops_at_attention(monkeypatch):
    """flash-attention is not written in PyTorch. When a pass needs a gradient, torch.compile stops
    in front of it and starts again behind it. Without a gradient it goes through."""
    def attention(*args, **options):
        if torch.is_grad_enabled():
            torch._dynamo.graph_break()
        return attention_on_the_cpu(*args, **options)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", attention)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def compiled_policy(layers=2):
    model = get_peft_model(tiny_model(layers=layers), LORA)
    compile_layers(model, backend="eager")      # it finds the graphs and builds no fast code
    return model


def step_of_passes(model, name="mixed lengths"):
    """A pass of the reference model and a pass that trains. Returns how many operations had to be
    compiled for them."""
    compiled = torch._dynamo.utils.counters["stats"]
    before, batch = compiled["calls_captured"], one_pass(name)
    with torch.no_grad(), model.disable_adapter():
        logprobs(model.eval(), batch)
    logp, mask, _ = logprobs(model.train(), batch)
    gradient(model, (logp * mask).sum())
    return compiled["calls_captured"] - before


def test_only_the_first_step_compiles(the_compiler_stops_at_attention):
    """Compiled as a whole, Qwen3-1.7B had to be compiled a second time for the reference pass of
    the second step. That took 17 to 36 s."""
    model = compiled_policy()
    assert step_of_passes(model) > 0, "nothing was compiled"
    again = step_of_passes(model, "one short and one long")
    assert again == 0, f"the second step compiled {again} more operations"


def test_a_deeper_model_takes_no_longer_to_compile(the_compiler_stops_at_attention):
    """All layers are built alike, so the code for one of them serves all."""
    operations = {}
    for layers in (3, 6):
        torch._dynamo.reset()
        operations[layers] = step_of_passes(compiled_policy(layers))
    assert operations[3] == operations[6], f"compiled operations by number of layers: {operations}"


def test_a_model_without_known_layers_cannot_be_compiled():
    """The run would go on uncompiled, and slower, without a word."""
    layer = torch.nn.Linear(2, 2)
    layer._no_split_modules = set()
    with pytest.raises(ValueError, match="Linear names no layers"):
        compile_layers(layer)


@pytest.mark.parametrize("train_without_padding", [True, False])
def test_a_compiled_model_gets_the_same_gradient(
        the_compiler_stops_at_attention, train_without_padding):
    batch = one_pass()
    new, old = (
        gradient(model, (logp * mask).sum())
        for model in (compiled_policy(), get_peft_model(tiny_model(), LORA))
        for logp, mask, _ in [logprobs(model, batch, train_without_padding=train_without_padding)])
    moved = relative(new, old)
    assert moved < LIMIT, f"the gradient moved by {moved:.2%} of its length"


# --- when the padding stays ----------------------------------------------------------------------
def assert_padding_stays(model, batch):
    seen = tables_seen(model.get_input_embeddings())
    logprobs(model, batch)
    assert seen == [[4, 16]], f"the model computed a table of {seen[0]}, not the padded one"


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_padding_stays_with_another_attention(attention):
    """Only flash-attention takes the boundaries. Eager attention and sdpa ignore them, without an
    error. A response would then see its neighbours if the model keeps a key-value cache."""
    assert_padding_stays(tiny_model(attention=attention), one_pass())


def test_padding_stays_with_another_model_type():
    """Qwen3.5 also carries information from token to token outside of attention. In one row it can
    run on into the next response. The log-probs would be wrong, without an error."""
    model = tiny_model()
    model.config.model_type = "qwen3_5_text"        # the name decides, so the name is enough here
    assert_padding_stays(model, one_pass())


def test_padding_stays_without_response_lengths():
    """Padding has the same id as the end of a response. Only the lengths tell them apart."""
    batch = one_pass()
    batch.response_lengths = None
    assert_padding_stays(tiny_model(), batch)


def test_the_setting_is_on_by_default():
    """A config that does not name the setting trains without padding."""
    assert RLConfig().train_without_padding


@pytest.mark.parametrize("attention, setting, line", [
    ("flash_attention_2", True, "removed in training (qwen3 with flash_attention_2)"),
    ("flash_attention_2", False, "kept in training (train_without_padding is off)"),
    ("eager", True, "kept in training (attention is eager, not flash_attention_2)"),
])
def test_a_run_says_at_its_start_which_way_it_trains(attention, setting, line, capsys):
    """A run that keeps the padding is slower, and no other number would tell why."""
    from vivace.train.trainer import TrainerConfig, _print_training_info

    cfg = TrainerConfig(rl=RLConfig(train_without_padding=setting))
    _print_training_info(cfg, tiny_model(attention=attention), [], [])
    printed = [text for text in capsys.readouterr().out.splitlines() if "Padding" in text]
    assert printed == [f"  Padding:         {line}"]


@pytest.mark.parametrize("gpus, responses", [([0], 32), ([0, 1], 64)])
def test_a_run_says_at_its_start_how_many_responses_it_trains_on(gpus, responses, capsys):
    """Without torchrun a recipe for two GPUs trains on one, with half of the responses."""
    from vivace.train.trainer import TrainerConfig, _print_training_info

    cfg = TrainerConfig(trainer_gpus=gpus)
    cfg.rl = RLConfig(batch_size=1, group_size=8, grad_accum_steps=4)
    _print_training_info(cfg, tiny_model(), [], [])
    batch = f"1 prompts x 8 group x 4 accum x {len(gpus)} trainer GPUs = {responses} responses\n"
    assert batch in capsys.readouterr().out


# --- on a GPU ------------------------------------------------------------------------------------
@pytest.mark.skipif(not (torch.cuda.is_available() and is_flash_attn_2_available()),
                    reason="needs a GPU and the flash-attn package")
def test_on_a_gpu_with_flash_attention_itself(monkeypatch):
    """Log-probs, gradient and neighbours once more, with the real attention and in bf16, as in a
    run. The numbers of bf16 lie 0.06 apart between 8 and 16, so the limits are wider here. In this
    pass a response still moves by more than 2 nats if it sees its neighbour, or if
    flash-attention does not compute it to the end."""
    monkeypatch.undo()          # flash-attention itself instead of the stand-in
    model = tiny_model(dtype=torch.bfloat16).to("cuda")
    batch = one_pass("one short and one long")
    batch.full_ids = batch.full_ids.to("cuda")
    (new, mask, _), (old, _, _) = both_ways(model, batch)
    moved = largest((new.float() - old.float()) * mask)
    assert moved < 1, f"a log-prob moved by {moved:.2g} nats"

    moved = relative(*(gradient(model, (logp * mask).sum()) for logp in (new, old)))
    assert moved < 0.15, f"the gradient moved by {moved:.2%} of its length"

    batch.full_ids[0, batch.prompt_len:][:len(batch.responses[0])] = 5
    other, _, _ = logprobs(model, batch)
    moved = largest((other - new)[1:])
    assert moved < 1, f"response 0 changed, and another response moved by {moved:.2g} nats"
