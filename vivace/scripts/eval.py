"""`vivace-eval`: score a model and its LoRA adapters on problem sets, without a training run.

    vivace-eval --model Qwen/Qwen2.5-7B --adapter dapo=runs/my_run/final_model \\
        --sets aime24 aime25 aime26 --max-new-tokens 16384 \\
        --samples 32 --temperature 1.0 --out aime.json

There is one vLLM engine, and each model answers all sets in one call. The prompt and the check are
those of the trainer. The default is one greedy answer for each problem, as in the trainer.

The numbers of a training run come out again with its budgets (--max-new-tokens), its --dtype, and
`eval_n: -1` in its recipe. With another `eval_n` the trainer scores that many problems of each set,
chosen at random.

It prints for each model and set, in percent:

    mean      samples that are right
    any       problems with at least one right sample          (only with several samples)
    vote      problems whose most frequent answer is right    (only with several samples)
              Sentences are compared word for word: "It is 12." and "12" are two answers.
    cut_off   samples that use up the whole budget

mean_tokens is the average length of a sample.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial

from vivace.envs import ENV_REGISTRY, make_env
from vivace.eval.runner import EvalSet, answer_in_one_call, maj_at_k
from vivace.rewards import warm_verify_pool
from vivace.utils.processes import end_vllm_with_the_run

end_vllm_with_the_run()  # Python reads this file in vLLM's processes too, before vLLM loads


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="vivace-eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add = p.add_argument
    add("--model", required=True, help="name on the Hub or folder of the full model")
    add("--adapter", action="append", default=[], metavar="NAME=DIR",
        help="a LoRA adapter; repeatable")
    add("--no-base", action="store_true", help="score only the adapters")
    add("--sets", nargs="+", default=["math500"], choices=sorted(ENV_REGISTRY))
    add("--max-new-tokens", nargs="+", type=int, default=[1024],
        help="one budget, or one for each set; a set can be named twice")
    add("--n", type=int, default=0, help="the first n problems of each set; 0 or less: all")
    add("--samples", type=int, default=1, help="answers to each problem")
    add("--temperature", type=float, default=0.0)
    add("--top-p", type=float, default=1.0)
    add("--seed", type=int, default=0, help="another seed gives other samples")
    add("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"),
        help="as `dtype` in the recipe of the training run")
    add("--gpu-memory", type=float, default=0.85)
    add("--tensor-parallel", type=int, default=1, help="GPUs that share one model")
    add("--out", default=None, help="JSON file for the numbers and every answer")
    a = p.parse_args(argv)
    if a.samples > 1 and a.temperature == 0:
        p.error("--samples above 1 needs a --temperature above 0: greedy answers are all the same")
    if len(a.max_new_tokens) not in (1, len(a.sets)):
        p.error("--max-new-tokens takes one budget, or one for each of --sets")
    if any("=" not in spec for spec in a.adapter):
        p.error("--adapter takes NAME=DIR, for example mine=runs/my_run/final_model")
    if a.no_base and not a.adapter:
        p.error("--no-base without an --adapter leaves no model to score")
    return a


def adapter_settings(folder: str) -> dict:
    with open(os.path.join(folder, "adapter_config.json")) as f:
        return json.load(f)


def max_lora_rank(folders: list[str]) -> int:
    """Room for the largest of these adapters, in a size that vLLM takes.

    It reads every adapter's settings. So a wrong folder stops the command here, and not when the
    base model has answered everything.
    """
    ranks = [adapter_settings(folder)["r"] for folder in folders]
    sizes = (8, 16, 32, 64, 128, 256, 320, 512)
    return next((size for size in sizes if size >= max(ranks)), max(ranks))


def context_needed(tokenizer, prompts: list[str], max_new_tokens: int) -> int:
    """The longest prompt in real tokens and the whole budget after it."""
    return max(len(ids) for ids in tokenizer(prompts)["input_ids"]) + max_new_tokens + 64


def grade(s: EvalSet, answers: list[list], samples: int) -> tuple[dict, list[dict]]:
    """The numbers of one set, and every problem with its answers and verdicts.

    `answers` has for every problem the `samples` outputs of vLLM, each with `text` and `token_ids`.
    """
    texts = [[out.text for out in of_problem] for of_problem in answers]
    lengths = [len(out.token_ids) for of_problem in answers for out in of_problem]
    all_texts = [text for of_problem in texts for text in of_problem]
    all_right = s.env.is_correct_batch(all_texts, [p for p in s.problems for _ in range(samples)])
    right = [all_right[i:i + samples] for i in range(0, len(all_right), samples)]
    numbers = {
        "problems": len(s.problems),
        "samples": samples,
        "max_new_tokens": s.max_new_tokens,
        "mean": 100 * sum(all_right) / len(all_right),
    }
    if samples > 1:
        numbers["any"] = 100 * sum(any(of_problem) for of_problem in right) / len(right)
        numbers["vote"] = 100 * maj_at_k(texts, s.problems, s.env, samples)
    numbers["mean_tokens"] = sum(lengths) / len(lengths)
    numbers["cut_off"] = 100 * sum(n >= s.max_new_tokens for n in lengths) / len(lengths)
    rows = [
        {"question": p.problem, "ground_truth": p.answer, "responses": t, "right": r}
        for p, t, r in zip(s.problems, texts, right)
    ]
    return numbers, rows


def shown(name: str, value) -> str:
    return f"{name} {value:.2f}" if isinstance(value, float) else f"{name} {value}"


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    adapters = [spec.split("=", 1) for spec in a.adapter]
    lora = {}
    if adapters:
        rank = max_lora_rank([folder for _, folder in adapters])
        lora = dict(enable_lora=True, max_lora_rank=rank, max_cpu_loras=len(adapters))
    for name, folder in adapters:
        trained_on = adapter_settings(folder).get("base_model_name_or_path")
        # vLLM says nothing as long as the sizes fit
        if trained_on and os.path.realpath(trained_on) != os.path.realpath(a.model):
            print(f"vivace-eval: adapter {name} was trained on {trained_on}, not on {a.model}",
                  file=sys.stderr)
    warm_verify_pool()  # forks processes, so it comes before vLLM starts threads
    if a.out:           # a path that cannot be written stops here, not after the sampling
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out, "a").close()
        open(a.out + ".new", "w").close()       # it is written first
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    os.environ.setdefault("VLLM_USE_FASTOKENS", "1")        # as in training
    # A forked engine would keep the pipes of the checkers open: a dead checker could stop the run.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if a.tensor_parallel > 1:
        # With several GPUs vLLM has a process of its own between this one and its workers. It does
        # not notice when this one is killed. Without it the workers are ours and end with us.
        # Not with one GPU: this process would be the worker itself, and would end with its shell.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    budgets = a.max_new_tokens * len(a.sets) if len(a.max_new_tokens) == 1 else a.max_new_tokens
    sets = []
    for name, budget in zip(a.sets, budgets, strict=True):
        env = make_env(name)
        problems = env.load_split("eval")
        sets.append(EvalSet(name, env, problems[:a.n] if a.n > 0 else problems, budget))

    models = [] if a.no_base else [("base", None)]
    models += [(name, LoRARequest(name, i, path)) for i, (name, path) in enumerate(adapters, 1)]
    prompts = [s.env.format_prompt(problem) for s in sets for problem in s.problems]
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(
        model=a.model,
        dtype=a.dtype,
        # Not in SamplingParams: sample 2 of --seed 0 would repeat sample 1 of --seed 1.
        seed=a.seed,
        gpu_memory_utilization=a.gpu_memory,
        tensor_parallel_size=a.tensor_parallel,
        max_model_len=context_needed(tokenizer, prompts, max(budgets)),
        worker_extension_cls="vivace.rollout.vllm_worker.InVLLMsProcess",
        **lora,
    )
    llm.collective_rpc("end_with_the_run")  # otherwise it stays on the GPU when this is killed

    def generate(lora_request, prompts: list[str], budgets: list[int]) -> list[list]:
        """The samples for every prompt, from the base model or from one adapter."""
        params = [
            SamplingParams(
                temperature=a.temperature,
                top_p=a.top_p,
                n=a.samples,
                max_tokens=budget,
            )
            for budget in budgets
        ]
        # llm.generate() starts with the first prompts that arrive. How many these are changes from
        # run to run, and with it the rounding. Here vLLM waits for all, so the same command gives
        # the same responses. Not with an adapter: vLLM adds up its parts in a changing order.
        llm.sleep(level=0)
        llm.enqueue(prompts, params, lora_request=lora_request)
        llm.wake_up(tags=["scheduling"])
        return [out.outputs for out in llm.wait_for_completion()]

    results = []
    for model, lora_request in models:
        for s, answers in zip(sets, answer_in_one_call(sets, partial(generate, lora_request))):
            numbers, rows = grade(s, answers, a.samples)
            line = {"model": model, "set": s.name, **numbers}
            print("  ".join(shown(k, v) for k, v in line.items()), flush=True)
            results.append({**line, "answers": rows})
        if a.out:       # after every model: when a later one fails, these answers stay
            with open(a.out + ".new", "w") as f:
                json.dump({"args": vars(a), "results": results}, f, indent=1)
            os.replace(a.out + ".new", a.out)       # a full disk leaves the old file as it is


if __name__ == "__main__":
    main()
