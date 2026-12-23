"""Score saved evaluation answers again with today's rules. CPU only, changes no file.

    python tools/rescore_evals.py 'runs/*/*/eval_samples_*.json'

Use it after a change of the rules: it prints the old and the new accuracy of every file. It takes
several patterns or files.
A file is judged by the rule of its set. The name of the set is the end of the file name:
eval_samples_final_gsm8k.json. Very old files have no set in their name; they are left out.
"""

import glob
import json
import os
import re
import sys

from vivace.envs import ENV_REGISTRY, Example, make_env


def main(patterns: list[str]) -> None:
    # A file that exists is taken as it is: its folder can be called `[best] run`.
    found = {p: [p] if os.path.isfile(p) else glob.glob(p) for p in patterns}
    missing = [pattern for pattern, files in found.items() if not files]
    if missing or not patterns:
        sys.exit(f"no file matches {missing}\n\n{__doc__}")
    files = sorted({path for files in found.values() for path in files})
    print(f"{'file':<90} {'n':>5} {'was %':>7} {'is %':>7} {'+':>4} {'-':>4}")
    for path in files:
        match = re.fullmatch(r"eval_samples_[^_]+_(.+)\.json", os.path.basename(path))
        if match is None or match[1] not in ENV_REGISTRY:
            print(f"{path:<90} left out: its name does not end in the name of a set")
            continue
        with open(path) as f:
            dump = json.load(f)
        samples = dump["correct"] + dump["incorrect"]
        env = make_env(match[1])
        # Old files hold a reference as a number, 30.0, and nothing if it is not one.
        references = [s["ground_truth"] for s in samples]
        if None in references:
            answer_to = {p.problem: p.answer for p in env.load_split("eval")}
            references = [answer_to[s["question"]] for s in samples]
        problems = [Example(s["question"], str(r)) for s, r in zip(samples, references)]
        right = env.is_correct_batch([s["response"] for s in samples], problems)

        was = len(dump["correct"])      # these come first in `samples`
        now = sum(right)
        n = max(len(samples), 1)
        gained = sum(right[was:])
        lost = was - sum(right[:was])
        numbers = f"{len(samples):5d} {100 * was / n:7.2f} {100 * now / n:7.2f}"
        print(f"{path:<90} {numbers} {gained:4d} {lost:4d}")


if __name__ == "__main__":
    main(sys.argv[1:])
