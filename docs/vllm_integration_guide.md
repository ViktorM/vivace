# vLLM integration guide: how `full_ids` is rebuilt from vLLM's output

This doc explains how the trainer turns the output of vLLM, the engine that
samples the responses, into the token tensor that the loss code expects. Read
it before you change the vLLM branch of `rollout_phase` or the masks in
`compute_token_logprobs`. It compares three approaches and says which one the
repo uses.

Contents:

- [The problem: vLLM returns no padded tensor](#the-problem-vllm-returns-no-padded-tensor)
- [Re-tokenizing prompt and response as one string](#approach-1-re-tokenize-prompt-and-response-as-one-string),
  which is broken
- [Using vLLM's output token IDs](#approach-2-use-vllms-output-token-ids-recommended),
  which is what the repo does
- [Per-sequence prompt lengths](#approach-3-per-sequence-prompt-lengths-cleanest-future),
  a later improvement
- [Summary: which approach to use](#summary-which-approach-to-use)
- [Checklist for the vLLM path](#checklist-for-the-vllm-path-in-rollout_phase-all-shipped)
- [Future cleanup](#future-cleanup-encapsulate-vllm-generation-in-the-worker)

## The problem: vLLM returns no padded tensor

The training pipeline (`compute_token_logprobs`, `compute_loss`, `rl_step`)
works on two inputs:

- `full_ids` is a tensor of token IDs with shape `[B*G, S]`. Each row holds a
  **prompt and its response** concatenated, and the rows are left-padded. B is
  the number of prompts, G is the number of responses per prompt, and S is the
  sequence length.
- `plen` is the padded prompt length. The pipeline needs it to mask the prompt
  tokens out of the loss.

**The HF sampler gives you both for free.** The HF sampler is the alternative
to vLLM that samples with Hugging Face's `model.generate()`. That call returns
the full `[B*G, prompt_len + response_len]` tensor directly, and `plen` is
just `enc["input_ids"].shape[1]`.

**vLLM gives you `RequestOutput` objects.** `generate()` returns
`(raw_outputs, texts)`. These hold the `token_ids` and the `text` of each
completion, and no padded tensor. You must rebuild `full_ids` and `plen`
yourself.

There are three approaches, ordered from the simplest to the most reliable.

## Approach 1: Re-tokenize prompt and response as one string

**Idea.** Concatenate the prompt text and the response text, and tokenize the
whole string.

```python
prompts_flat = [p for p in unique_prompts for _ in range(G)]
responses_flat = [r for group in vllm_output for r in group]

full_texts = [p + r for p, r in zip(prompts_flat, responses_flat)]
enc = tokenizer(full_texts, return_tensors="pt", padding=True)
full_ids = enc.input_ids.to(device)
```

**First problem: `plen` is ambiguous.** Each response has a different length.
With left-padding, the prompt then does not start at the same position in
every sequence, so `plen` as a single int breaks.

**Second problem: the token boundaries do not match.** A BPE or SentencePiece
tokenizer may produce different tokens for "promptresponse" as one string
than for "prompt" and "response" tokenized separately and then concatenated.
An example:

    prompt ends with "\n", response starts with "<"
    Separately: [..., token("\n"), token("<"), ...]
    Together:   [..., token("\n<"), ...]             ← merged into one token!

As a result, `full_ids[:, :plen]` does not match the original prompt tokens,
and the response mask in `compute_token_logprobs` is off by one or more
positions. The log-probs are subtly wrong, the importance ratio is wrong, and
training produces garbage without any error.

**Verdict.** Do not use this approach. The token boundary problem is a silent
correctness bug.

## Approach 2: Use vLLM's output token IDs (recommended)

**Idea.** vLLM's `RequestOutput` contains `prompt_token_ids`, and each
`CompletionOutput` contains `token_ids`. Concatenate them directly. Nothing is
re-tokenized, so there is no boundary problem.

There is one subtlety. You must make sure that vLLM uses the **exact same
tokenization** as your HF tokenizer. The safest way is to pass
`prompt_token_ids` to `llm.generate()` instead of raw text, so that vLLM does
not tokenize the prompt itself.

### Step-by-step implementation

**Step 1: Tokenize the prompts ONCE with your HF tokenizer.**

```python
unique_prompts = [self.env.format_prompt(ex) for ex in batch_ex]

# Left-pad prompts to uniform length (same as HF sampler does)
prompt_enc = self.tokenizer(unique_prompts, return_tensors="pt", padding=True)
prompt_ids_batch = prompt_enc.input_ids.tolist()   # list of list[int], shape [B, plen]
plen = prompt_enc.input_ids.shape[1]               # single int, uniform across batch
```

**Step 2: Pass token IDs to vLLM (not raw text), with the leading pads
stripped.**

```python
# vLLM has no attention_mask: fed the pads it conditions on them and diverges from HF.
stripped = [ids[next((j for j, t in enumerate(ids) if t != pad_id), len(ids)):]
            for ids in prompt_ids_batch]
outputs, _ = self.rollout_worker.generate(
    prompt_token_ids=stripped, temperature=rl.temperature,
    top_p=rl.top_p, max_tokens=rl.max_new_tokens, n=G,
)
```

**Step 3: Collect the response token IDs and right-pad them.**

```python
all_resp_ids, responses = [], []
for req_output in outputs:
    for completion in req_output.outputs:
        all_resp_ids.append(list(completion.token_ids))
        responses.append(completion.text)

# True lengths before padding drive both the attention and loss masks
# (pad_id == eos_id on Qwen, so pads can't be told from EOS afterwards).
response_lengths = torch.tensor([len(r) for r in all_resp_ids], device=self.device)
max_resp_len = max(len(r) for r in all_resp_ids)
all_resp_ids = [r + [pad_id] * (max_resp_len - len(r)) for r in all_resp_ids]
```

**Step 4: Prepend the *padded* prompt from step 1 (not the stripped one).**

```python
# [left_pad | prompt | response | right_pad], every row plen + max_resp_len wide
all_ids = [prompt_ids_batch[b] + all_resp_ids[b * G + g]
           for b in range(len(outputs)) for g in range(G)]
full_ids = torch.tensor(all_ids, device=self.device)
```

**Why this works:**

- `plen` is still a single int. The prompts were padded to the same length in
  step 1, and the responses are padded on the right. So every response starts
  at target index `plen - 1`.
- The loss mask needs no forward pass.
  `build_response_mask(plen, S, response_lengths)` is the range
  `[plen-1, plen-1+resp_len)`.
- `compute_token_logprobs` masks the left pads with `1 - cumprod(is_pad)` and
  the right pads with `pos < plen + resp_len`. It then sets
  `position_ids = cumsum(mask) - 1`, so that RoPE (the rotary position
  encoding) starts at 0 on the first real token. Those are the positions that
  vLLM used on the stripped prompt. Without this, a differently padded batch
  shifts every rotary angle, and the HF and vLLM log-probs disagree.

### Why strip the pads instead of letting vLLM see them?

The reason is correctness, not efficiency. HF masks the pads with
`attention_mask`. vLLM has no such input, so `[pad ... pad | prompt]` yields
different logits than `[prompt]`, and the rollout policy no longer matches
what `compute_token_logprobs` scores. The padded `prompt_ids_batch` still
builds `full_ids`, so `plen` stays one int. Per-sequence prompt lengths (the
third approach) would drop the padding entirely.

## Approach 3: Per-sequence prompt lengths (cleanest, future)

**Idea.** Change `plen` from a single `int` to a tensor of shape `[B*G]`, in
which each entry is the un-padded prompt length of that sequence. This removes
all the workarounds for padding.

It requires a change of the mask logic in `compute_token_logprobs`, from:

```python
start = max(prompt_len - 1, 0)        # single int
mask[:, start:] = ...
```

to per-sequence masking:

```python
for i in range(B):
    start = max(prompt_lens[i] - 1, 0)
    mask[i, start:] = ...
```

The loop can also be vectorized with `torch.arange` broadcasting.

**Benefits:**

- vLLM receives un-padded prompts, so no compute is wasted on padding tokens.
- It works naturally with prompts of variable length (multi-turn, tool-use).
- It is conceptually cleaner.

**Cost:**

- It touches the API of `compute_token_logprobs`. Everything that passes
  `plen` needs updating.
- The vectorized mask construction is trickier to get right.

**Recommendation.** Implement Approach 2 now. Move to Approach 3 when you add
multi-turn or tool-use, where prompts really have different lengths within a
batch.

## Summary: which approach to use

The table gives, for each approach, whether it is correct, how complex it is
and when to use it.

| Approach | Correctness | Complexity | When to use |
|----------|-------------|------------|-------------|
| 1. Re-tokenize | Broken (token boundaries) | Simple | Never |
| 2. vLLM token IDs + uniform plen | Correct | Medium | Now |
| 3. Per-sequence plen | Correct + efficient | Higher | Multi-turn / tool-use |

**Approach 2 is what the repo uses** (`rollout_phase`, vLLM branch). Its key
steps:

1. Tokenize the prompts with the HF tokenizer. This gives `prompt_ids_batch`
   and `plen`.
2. Strip the leading pads and pass `prompt_token_ids=` to
   `rollout_worker.generate`.
3. Record `response_lengths` and right-pad `completion.token_ids`.
4. Build `full_ids` from the padded prompt and the padded response.
5. `plen` stays a single int. `build_response_mask` is the loss mask, and no
   forward pass is needed.

## Checklist for the vLLM path in rollout_phase (all shipped)

Every item of this list is implemented. Together the items describe what the
vLLM branch of `rollout_phase` does, in order.

- [x] Build `unique_prompts`: B prompts, NOT repeated G times.
- [x] Tokenize with the HF tokenizer to get `prompt_ids_batch` and `plen`, and
  strip the leading pads for vLLM.
- [x] Call `rollout_worker.generate(prompt_token_ids=..., n=G)`. vLLM handles
  the G responses per prompt internally.
- [x] Flatten the outputs from `[B][G]` to `[B*G]`, for the token IDs and the
  response strings, and record `response_lengths`.
- [x] Build the `examples` list as `[ex for ex in batch_ex for _ in range(G)]`,
  the same as in the HF path.
- [x] Construct `full_ids` from the padded prompt and the right-padded
  response.
- [x] Compute rewards, advantages and ref_logp exactly as in the HF path.
  `old_logp` comes from the epoch-1 forward of `rl_step`.
- [x] Pack the micro_batch dict with the same keys as in the HF path.

## Future cleanup: encapsulate vLLM generation in the worker

This cleanup is half done. `VLLMRolloutWorker.generate()` accepts
`prompt_token_ids`, and `rollout_phase` calls it and no longer reaches into
`rollout_worker.llm`. But it returns the raw `RequestOutput` objects, so
`rollout_phase` still reads `completion.token_ids` and `completion.text`
itself.

The remaining step is to give it this signature:

```python
def generate(self, prompt_token_ids: list[list[int]], *,
             temperature: float, top_p: float, top_k: int,
             max_tokens: int, n: int,
) -> tuple[list[list[str]], list[list[list[int]]]]:
    """Returns (response_texts[B][G], response_token_ids[B][G][T])"""
```

The construction of `full_ids` would then move into the worker or a shared
helper. This has low priority, for two reasons. The raw-output access is three
lines. And `verify_weights_match` reads `outputs[0].outputs[0].logprobs`, so
the raw return value has a second caller.
