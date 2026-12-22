"""One vLLM call writes the responses of several updates: the setting rl.updates_per_call.

The tests do whole training runs with the real Trainer.train and Trainer.rollout_phase, on the CPU
and in a few seconds. Stand-ins take the place of what needs a GPU: vLLM, rl_step, the pass of the
reference model, the weight copy and _run_eval. They note in a diary what happens, and the tests
read the diary.

What the tests fix:
  - one vLLM call writes the responses of `updates_per_call` updates; the last call writes only
    what is still needed
  - every update trains on as many responses as before, and every response is trained on once
  - vLLM gets its prompts and sampling settings as before, and every row keeps what belongs to it
  - everything else stays once an update: the learning rate, the line in the log, the evaluation
  - vLLM has the newest weights when it writes and when it is evaluated
  - when vLLM shares the GPU with the trainer, it sleeps while the reference model runs and while
    the model trains
  - the log shows the real speed of sampling, and counts every response and every second once
  - with updates_per_call = 1 a run is the same as before, also without vLLM

What is free: how you write it. For example which responses of a call go to which update, where the
waiting ones are kept, and whether the weights are copied after every update or only when vLLM
needs them. One limit: with updates_per_call = 1, rollout_phase() still works without arguments and
returns one list of micro-batches, also before train() has started. Older tests call it that way.
"""

import ast
import gc
import inspect
import textwrap
import time
from collections import Counter, defaultdict, deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vivace.utils.stats
from vivace.algos.types import RLConfig, validate_rl_config
from vivace.train.trainer import Trainer, TrainerConfig
from vivace.utils.profiling import ProfilingConfig

BATCH, GROUP, PASSES = 2, 4, 3  # batch_size, group_size, grad_accum_steps
PROBLEMS = BATCH * PASSES  # one update trains on 6 problems
RESPONSES = PROBLEMS * GROUP  # and 4 responses to each: 24
LENGTHS = [4, 5, 5, 6]  # tokens in the 4 responses to every problem; 6 is max_new_tokens
TOKENS = 5  # in a response, on average
UPDATE_SECONDS = 1.0
TRAINING_SET = 100  # problems, enough for a call of 8 updates


# ---------------------------------------------------------- the stand-ins


class Clock:
    """Time passes only where a stand-in says so, plus one millisecond at every look at it."""

    now = 1000.0

    def __call__(self):
        self.now += 0.001
        return self.now


class ScriptedVLLM:
    """Takes the place of the vLLM worker. It knows whether it sleeps and which weights it has."""

    def __init__(self, trainer, colocated):
        self.trainer, self.colocated, self.llm = trainer, colocated, "the engine"
        self.awake, self.weights = True, 0

    def generate(
        self,
        prompts=None,
        prompt_token_ids=None,
        temperature=0.7,
        top_p=0.95,
        top_k=-1,
        max_tokens=1024,
        n=8,
        **_,
    ):  # the names and the defaults of the real worker
        problems = [ids[-1] - 100 for ids in prompt_token_ids]
        call, responses = len(self.trainer.noted("call")), len(problems) * n
        seconds = 4.0 * (responses / RESPONSES) * (1 + call)  # every call is slower than the last
        self.trainer.note(
            "call",
            problems=problems,
            responses=responses,
            seconds=seconds,
            padded=sum(ids[0] == ScriptedTokenizer.pad_token_id for ids in prompt_token_ids),
            settings=dict(
                temperature=temperature, top_p=top_p, top_k=top_k, max_new_tokens=max_tokens
            ),
        )
        self.trainer.clock.now += seconds
        return [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        token_ids=[200 + p, 300 + i] + [7] * (LENGTHS[i % GROUP] - 2),
                        text=f"{call} {row} {p} {i}",
                    )
                    for i in range(n)
                ]
            )
            for row, p in enumerate(problems)
        ], None

    def sleep(self):
        self.awake = False

    def wake_up(self):
        self.awake = True

    @property
    def _asleep(self):  # the real worker has this name for it
        return not self.awake


def write_without_vllm(model, tokenizer, prompts, **_):
    """Takes the place of sample_responses, which writes the responses when there is no vLLM."""
    rows = [[100 + int(p), 200 + int(p), 300 + i % GROUP, 7, 7] for i, p in enumerate(prompts)]
    texts = [f"0 0 {p} {i % GROUP}" for i, p in enumerate(prompts)]
    return torch.tensor(rows), texts, 1, torch.full((len(rows),), 4)


def reward_of(problem, i):
    """The four rewards of problem p are p, p + 0.1, p + 0.2 and p + 0.3. If p is odd, they rise."""
    return problem + (i if problem % 2 else GROUP - 1 - i) / 10


class ScriptedEnv:
    """A problem is a number. The reward tells which problem and response were scored together."""

    def __init__(self, flat_problems):
        self.flat_problems = flat_problems  # here all responses get the same reward

    def format_prompt(self, problem):
        return str(problem)

    def reward_breakdown(self, responses, examples, **_):
        rewards = [
            float(p) if p in self.flat_problems else reward_of(p, int(text.split()[3]))
            for text, p in zip(responses, examples)
        ]
        return rewards, {"correct": rewards}


class ScriptedTokenizer:
    pad_token_id = 0

    def __call__(self, prompts, **_):  # prompts of different lengths: some get padding on the left
        assert prompts, "a call asked for the responses to 0 problems"
        rows = [[9] * (int(p) % 3) + [100 + int(p)] for p in prompts]
        width = max(map(len, rows))
        return SimpleNamespace(
            input_ids=torch.tensor([[0] * (width - len(row)) + row for row in rows])
        )

    def save_pretrained(self, folder):
        pass


class ScriptedTrainer(Trainer):
    """The real trainer without its model. Only what needs a GPU is replaced."""

    def __init__(
        self,
        folder,
        clock,
        vllm=True,
        colocated=True,
        num_steps=6,
        eval_interval=2,
        flat_problems=(),
        **rl,
    ):
        settings = dict(batch_size=BATCH, group_size=GROUP, grad_accum_steps=PASSES)
        settings.update(adaptive_sampling=False, kl_coef=0.01, max_new_tokens=max(LENGTHS))
        settings.update(temperature=0.8, top_p=0.9, top_k=50)  # not the defaults of vLLM
        rl_cfg = RLConfig(**{**settings, **rl})
        validate_rl_config(rl_cfg)
        self.cfg = TrainerConfig(rl=rl_cfg, num_steps=num_steps, eval_interval=eval_interval)
        self.cfg.mode = "colocated" if colocated else "disaggregated"
        self.cfg.run_dir, self.cfg.log_interval = str(folder), 1
        self.cfg.weight_sync_method = "disk"  # allowed with and without a GPU of its own
        self.__dict__.update(plain_values_of_the_real_init(self.cfg))
        self.clock, self.diary, self.updates_so_far = clock, [], 0
        self.vllm = ScriptedVLLM(self, colocated)
        self.rollout_worker = self.eval_worker = self.vllm if vllm else None
        self.env, self.tokenizer = ScriptedEnv(flat_problems), ScriptedTokenizer()
        self.train_data, self.eval_envs = list(range(TRAINING_SET)), [("toy", self.env)]
        self.device = torch.device("cpu")
        self.compiled_model, self.ref_model, self.compiled_ref = None, None, "the reference model"
        self.stats = vivace.utils.stats.TrainingStats(method="toy")
        self.console_rows, self.wandb_rows = [], []
        self.console = SimpleNamespace(log=lambda step, perf, **_: self.console_rows.append(perf))
        self.profiling_cfg = ProfilingConfig()
        self.optimizer = SimpleNamespace(param_groups=[{"lr": 1e-3}])
        self.scheduler = SimpleNamespace(step=lambda: self.note("step of the learning rate"))
        self._inner_model = SimpleNamespace(save_pretrained=lambda folder: None)

    def __getattr__(self, name):  # Python asks here only when the attribute does not exist
        if name.startswith("_last_"):
            raise AttributeError(f"the log reads self.{name}, but rollout_phase has not set it yet")
        raise AttributeError(
            f"self.{name} does not exist in these tests. Of Trainer.__init__ they run only the "
            f"plain lines, such as self.x = [] or self.x = cfg.num_steps. Set it there first"
        )

    def note(self, kind, **more):
        """One line of the diary: what happened, after how many updates, and the state of vLLM."""
        now = dict(updates=self.updates_so_far, awake=self.vllm.awake, weights=self.vllm.weights)
        self.diary.append(SimpleNamespace(kind=kind, **now, **more))

    def noted(self, *kinds):
        return [line for line in self.diary if line.kind in kinds]

    def scripted_rl_step(self, cfg, micro_batches, *_, **__):
        self.note("update", micro_batches=[dict(mb) for mb in micro_batches])
        self.clock.now += UPDATE_SECONDS
        self.updates_so_far += 1
        return defaultdict(float), 0.0  # the learning metrics and kl_ema

    def scripted_reference_pass(self, model, full_ids, *_, **__):
        self.note("pass of the reference model")
        return torch.zeros(full_ids.shape[0], full_ids.shape[1] - 1), None, None

    def _reduce_learning_metrics(self, metrics):
        return metrics

    def _sync_weights_disk(self):
        self.note("weight copy")
        self.vllm.weights = self.updates_so_far

    def _eval_data_for(self, *_):
        return []

    def _run_eval(self, *_, **__):
        self.note("evaluation")
        return dict(accuracy_pct=0.0, format_rate_pct=0.0, avg_reward=0.0), [], []

    def _save_eval_samples(self, *_):
        pass


def plain_values_of_the_real_init(cfg):
    """What Trainer.__init__ sets to a plain value, such as `self.x = []`. The rest is skipped."""
    values, known = {}, dict(list=list, dict=dict, set=set, deque=deque, cfg=cfg)
    known.update(__builtins__={}, rank=0, local_rank=0, world_size=1)
    for line in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(Trainer.__init__)))):
        if not isinstance(line, (ast.Assign, ast.AnnAssign)):
            continue
        target, value = line.targets[0] if isinstance(line, ast.Assign) else line.target, line.value
        pairs = [(target, value)]
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):  # self.a, self.b = 1, 2
            pairs = zip(target.elts, value.elts)
        for name, value in pairs:
            if isinstance(name, ast.Attribute):
                try:
                    values[name.attr] = eval(ast.unparse(value), known)
                except Exception:
                    pass  # not a plain value: it needs a name that is not in `known`
    return values


@pytest.fixture
def build(monkeypatch, tmp_path):
    """build(updates_per_call=2) makes a trainer that is ready to run."""
    clock = Clock()
    for name in ("time", "perf_counter", "monotonic"):
        monkeypatch.setattr(time, name, clock)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # leaves the GPUs alone
    for plot in ("plot_stats", "plot_perf", "plot_health", "plot_wallclock"):
        monkeypatch.setattr(vivace.utils.stats, plot, lambda *a, **k: None)
    monkeypatch.setattr("matplotlib.pyplot.savefig", lambda *a, **k: None)
    for slow in ("collect", "freeze"):
        monkeypatch.setattr(gc, slow, lambda *a: 0)

    def make(**settings):
        np.random.seed(7)
        trainer = ScriptedTrainer(tmp_path, clock, **settings)
        stand_ins = dict(
            rl_step=trainer.scripted_rl_step,
            compute_token_logprobs=trainer.scripted_reference_pass,
            sample_responses=write_without_vllm,
            log_metrics=lambda row, step, **_: trainer.wandb_rows.append({**row, "step": step}),
        )
        for name, stand_in in stand_ins.items():
            monkeypatch.setattr(f"vivace.train.trainer.{name}", stand_in)
        return trainer

    return make


@pytest.fixture
def train(build):
    """train(updates_per_call=2) does a whole run and returns the trainer with its diary."""

    def run(**settings):
        trainer = build(**settings)
        trainer.train()
        calls, updates = trainer.noted("call"), trainer.noted("update")
        wanted = trainer.cfg.num_steps
        if len(updates) != wanted:
            pytest.fail(
                f"num_steps is {wanted}, but the model was updated {len(updates)} times",
                pytrace=False,
            )
        if settings["updates_per_call"] > 1 and len(calls) == wanted:
            own = "" if trainer.vllm.colocated else " (in this test vLLM has a GPU of its own)"
            written, trained = calls[0].responses, len(responses_of(updates[0]))
            pytest.fail(
                f"every update still makes a vLLM call of its own{own}. A call writes "
                f"{written} responses, an update trains on {trained}",
                pytrace=False,
            )
        return trainer

    return run


# ---------------------------------------------------------- for the tests


def responses_of(update):
    """The responses of one update: (call, row in the call, problem, number of the response)."""
    texts = [text for mb in update.micro_batches for text in mb["responses"]]
    return [tuple(map(int, text.split())) for text in texts]


def check_that_every_update_is_whole(run):
    for number, update in enumerate(run.noted("update")):
        sizes = [len(mb["responses"]) for mb in update.micro_batches]
        assert sizes == [BATCH * GROUP] * PASSES, (
            f"update {number} got micro-batches of {sizes} responses, "
            f"it should get {PASSES} (grad_accum_steps) of {BATCH * GROUP}"
        )


def check_that_every_response_is_trained_on_once(run):
    trained = Counter(r for update in run.noted("update") for r in responses_of(update))
    twice = [r for r, times in trained.items() if times > 1]
    assert not twice, f"{len(twice)} responses were trained on more than once"
    written, n = sum(call.responses for call in run.noted("call")), len(trained)
    if run.rl_cfg.adaptive_sampling:  # it samples twice as many and drops half
        written //= 2
    assert n == written, f"{written} responses are there to train on, but only {n} were used"


def short(numbers):
    """Three digits are enough to read a message."""
    return [x and float(f"{x:.3g}") for x in numbers]


class TestTaskA:
    """One call writes the responses of several updates."""

    @pytest.mark.parametrize("k", [2, 3])
    def test_every_update_trains_on_as_many_responses_as_before(self, train, k):
        check_that_every_update_is_whole(train(updates_per_call=k))

    @pytest.mark.parametrize("k", [2, 3])
    def test_one_call_writes_the_responses_of_k_updates(self, train, k):
        calls = train(updates_per_call=k, num_steps=6).noted("call")
        asked = [len(call.problems) for call in calls]
        assert asked == [k * PROBLEMS] * (6 // k), (
            f"an update trains on {PROBLEMS} problems. So 6 updates with {k} a call need "
            f"{6 // k} calls for {k * PROBLEMS} problems. The calls asked for {asked} problems, "
            f"after {[call.updates for call in calls]} updates"
        )
        for number, call in enumerate(calls):
            different = len(set(call.problems))
            assert different > PROBLEMS, (
                f"call {number} asked for {asked[number]} problems, but only {different} of them "
                f"are different: every update of this call trains on the same problems"
            )
            assert call.responses == asked[number] * GROUP, (
                f"call {number} asked for {call.responses / asked[number]:g} responses to each "
                f"problem, not {GROUP}"
            )
        assert calls[0].problems != calls[1].problems, "every call asks for the same problems"

    @pytest.mark.parametrize("k", [2, 3])
    def test_every_response_is_trained_on_exactly_once(self, train, k):
        check_that_every_response_is_trained_on_once(train(updates_per_call=k))

    @pytest.mark.parametrize("k", [2, 3])
    def test_no_response_waits_longer_than_the_updates_of_its_call(self, train, k):
        run = train(updates_per_call=k)
        written_after = [call.updates for call in run.noted("call")]
        for number, update in enumerate(run.noted("update")):
            responses = responses_of(update)
            assert responses, f"update {number} got no responses to train on"
            age = max(number - written_after[call] for call, *_ in responses)
            assert age < k, (
                f"update {number} trained on responses that were written {age} updates earlier. "
                f"With {k} updates a call, {k - 1} is the most"
            )

    @pytest.mark.parametrize("k", [2, 3])
    def test_the_rest_of_the_loop_still_runs_once_an_update(self, train, k):
        run = train(updates_per_call=k, num_steps=6, eval_interval=2)
        moved = [line.updates for line in run.noted("step of the learning rate")]
        assert moved == [1, 2, 3, 4, 5, 6], (
            f"the learning rate moves after every update. Here it moved after {moved} updates"
        )
        wandb = [row["step"] for row in run.wandb_rows if "perf/tokens_per_sec" in row]
        for place, steps in (("the stats file", run.stats.steps), ("W&B", wandb)):
            assert steps == [0, 1, 2, 3, 4, 5], (
                f"{place} gets one line for every update, steps 0 to 5. It got the steps {steps}"
            )
        evaluated = [line.updates for line in run.noted("evaluation")]
        assert evaluated == [0, 3, 5, 6], (
            f"with eval_interval = 2 and 6 updates the evaluations come after 0, 3, 5 and 6 "
            f"updates, as before. Here they came after {evaluated}"
        )

    @pytest.mark.parametrize("k", [1, 2])
    def test_vllm_gets_its_prompts_and_settings_as_before(self, train, k):
        run = train(updates_per_call=k)
        for number, call in enumerate(run.noted("call")):
            assert not call.padded, (
                f"call {number}: {call.padded} of {len(call.problems)} prompts have padding in "
                f"front. vLLM would read it as a part of the prompt"
            )
            for name, value in call.settings.items():
                wanted = getattr(run.rl_cfg, name)
                assert value == wanted, (
                    f"call {number}: vLLM got {value} for {name}, but rl.{name} is {wanted}"
                )

    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_every_row_keeps_what_belongs_to_it(self, train, k):
        for update in train(updates_per_call=k).noted("update"):
            for mb in update.micro_batches:
                for row, text in enumerate(mb["responses"]):
                    _, _, problem, i = map(int, text.split())
                    tokens, start = mb["full_ids"][row].tolist(), mb["plen"]
                    row_of = f"the row of response {i} to problem {problem} has"
                    assert tokens[start - 1] == 100 + problem, f"{row_of} another prompt"
                    assert tokens[start : start + 2] == [200 + problem, 300 + i], (
                        f"{row_of} the tokens of another response"
                    )
                    length = mb["response_lengths"][row].item()
                    assert length == LENGTHS[i], (
                        f"{row_of} the length {length}, but the response has {LENGTHS[i]} tokens"
                    )
                    # The model predicts the token at position t + 1 from the tokens up to t.
                    trained = [t + 1 for t in mb["mask"][row].nonzero().flatten().tolist()]
                    wanted = list(range(start, start + LENGTHS[i]))
                    assert trained == wanted, (
                        f"{row_of} a mask that trains the tokens at the positions {trained}. "
                        f"The response is at {wanted}"
                    )
                    reward = reward_of(problem, i)
                    assert mb["rewards"][row].item() == pytest.approx(reward), (
                        f"{row_of} the reward of another response"
                    )
                    # The mean of the four rewards is p + 0.15, their standard deviation 0.1118.
                    advantage, wanted = mb["adv"][row].item(), (reward - problem - 0.15) / 0.1118
                    assert advantage == pytest.approx(wanted, abs=0.01), (
                        f"{row_of} the advantage {advantage:.2f}. Compared with the other "
                        f"responses to the same problem it is {wanted:.2f}"
                    )

    def test_adaptive_sampling_still_samples_twice_the_problems(self, train):
        run = train(updates_per_call=2, adaptive_sampling=True, oversample_factor=2.0)
        asked = [len(call.problems) for call in run.noted("call")]
        assert asked == [2 * 2 * PROBLEMS] * 3, (
            f"every update samples {2 * PROBLEMS} problems and trains on {PROBLEMS} of them, "
            f"so a call for 2 updates asks for {4 * PROBLEMS}. The calls asked for {asked}"
        )
        check_that_every_update_is_whole(run)
        check_that_every_response_is_trained_on_once(run)

    @pytest.mark.parametrize("k", [1, 2])
    def test_adaptive_sampling_still_drops_problems_that_teach_nothing(self, train, k):
        flat = range(0, TRAINING_SET, 5)  # all four responses to these get the same reward
        settings = dict(num_steps=12, adaptive_sampling=True, oversample_factor=2.0)
        run = train(updates_per_call=k, flat_problems=flat, **settings)
        trained = [
            problem
            for update in run.noted("update")
            for _, _, problem, i in responses_of(update)
            if i == 0
        ]
        n = sum(problem in flat for problem in trained)
        assert n < 6, (
            f"every fifth problem gets the same reward for all its responses. The choice drops "
            f"such problems, but {n} of the {len(trained)} problems trained on are of this kind. "
            f"Without a choice it would be about {len(trained) / 5:.0f}"
        )


class TestTaskB:
    """The number of updates is not a multiple of updates_per_call."""

    @pytest.mark.parametrize("k, updates", [(2, [2, 2, 1]), (3, [3, 2])])
    def test_the_last_call_writes_only_what_is_still_needed(self, train, k, updates):
        run = train(updates_per_call=k, num_steps=5)
        asked = [len(call.problems) for call in run.noted("call")]
        wanted = [n * PROBLEMS for n in updates]
        assert asked == wanted, (
            f"5 updates with {k} a call: the calls are for {updates} updates. "
            f"In problems that is {wanted}, the calls asked for {asked}"
        )
        check_that_every_update_is_whole(run)
        check_that_every_response_is_trained_on_once(run)

    def test_more_updates_a_call_than_the_run_has(self, train):
        run = train(updates_per_call=8, num_steps=3)
        asked = [len(call.problems) for call in run.noted("call")]
        assert asked == [3 * PROBLEMS], f"3 updates need one call for 18 problems, not {asked}"
        check_that_every_update_is_whole(run)
        check_that_every_response_is_trained_on_once(run)


class TestTaskC:
    """vLLM sleeps and wakes at the right times, and always has the newest weights."""

    # With 3 updates a call, a run of 4 updates ends after a call for one update.
    RUNS = pytest.mark.parametrize("k, num_steps", [(1, 6), (2, 6), (3, 6), (3, 4)])

    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_vllm_sleeps_when_the_trainer_needs_the_memory(self, train, k):
        before = ""
        for line in train(updates_per_call=k).diary:
            if line.kind in ("pass of the reference model", "update"):
                woken = "An evaluation had woken it up. " if before == "evaluation" else ""
                assert not line.awake, (
                    f"vLLM was awake during the {line.kind} (updates before it: {line.updates}). "
                    f"{woken}It shares the GPU with the trainer, and the memory is not enough for "
                    f"both"
                )
            before = line.kind

    @RUNS
    def test_vllm_is_awake_whenever_it_is_used(self, train, k, num_steps):
        run = train(updates_per_call=k, num_steps=num_steps)
        for line in run.noted("call", "weight copy", "evaluation"):
            assert line.awake, (
                f"vLLM was asleep during the {line.kind} (updates before it: {line.updates})"
            )

    @RUNS
    @pytest.mark.parametrize("colocated", [True, False])
    def test_vllm_has_the_newest_weights_when_they_count(self, train, k, num_steps, colocated):
        run = train(updates_per_call=k, num_steps=num_steps, colocated=colocated)
        for line in run.noted("call", "evaluation"):
            assert line.weights == line.updates, (
                f"at the {line.kind} after {line.updates} updates "
                f"vLLM still had the weights from after {line.weights}"
                + ("" if colocated else ". In this test vLLM has a GPU of its own")
            )

    @pytest.mark.parametrize("k", [1, 2])
    def test_vllm_on_a_gpu_of_its_own_never_sleeps(self, train, k):
        for number, update in enumerate(train(updates_per_call=k, colocated=False).noted("update")):
            assert update.awake, f"vLLM was put to sleep before update {number}, for nothing"


class TestTaskD:
    """The numbers in the log."""

    @pytest.mark.parametrize("k, num_steps", [(1, 6), (2, 6), (3, 6), (2, 5)])
    def test_the_log_shows_the_real_speed_of_sampling(self, train, k, num_steps):
        run = train(updates_per_call=k, num_steps=num_steps)
        calls = [run.noted("call")[responses_of(update)[0][0]] for update in run.noted("update")]
        responses = [call.responses / call.seconds for call in calls]
        tokens, name = [TOKENS * speed for speed in responses], "perf/tokens_per_sec"
        for place, real, logged in (
            ("the console", tokens, [row["tokens_per_sec"] for row in run.console_rows]),
            (f"{name} in W&B", tokens, [row[name] for row in run.wandb_rows if name in row]),
            ("tokens_per_sec in the stats file", tokens, run.stats.tokens_per_sec),
            ("samples_per_sec in the stats file", responses, run.stats.samples_per_sec),
        ):
            assert logged == pytest.approx(real, rel=0.05), (
                f"{place}: the {num_steps} updates show {short(logged)} a second. "
                f"vLLM wrote their responses with {short(real)} a second"
            )

    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_the_log_counts_every_response_and_every_second_once(self, train, k):
        run = train(updates_per_call=k)
        seconds = sum(call.seconds for call in run.noted("call"))
        for name, real in (
            ("rollout_samples", 6 * RESPONSES),
            ("rollout_tokens", 6 * RESPONSES * TOKENS),
            ("rollout_time", seconds),
            ("step_time", seconds + 6 * UPDATE_SECONDS),
        ):
            logged = sum(getattr(run.stats, name))
            assert logged == pytest.approx(real, rel=0.05), (
                f"{name}: the 6 updates in the log add up to {logged:g}, the run had {real:g}"
            )
        assert run.stats.cap_rates == [0.25] * 6, (
            f"one response in four is as long as max_new_tokens allows, so the share of cut "
            f"responses is 0.25 at every update. The log shows {short(run.stats.cap_rates)}"
        )


class TestUnchanged:
    """What stays as it was with one update a call. And the check of the setting."""

    def test_with_one_update_a_call_a_run_is_the_same_as_before(self, train):
        run = train(updates_per_call=1, num_steps=5)
        np.random.seed(7)
        before = [
            np.random.choice(TRAINING_SET, PROBLEMS, replace=False).tolist() for _ in range(5)
        ]
        problems = [call.problems for call in run.noted("call")]
        assert problems == before, "with the same seed the run draws other problems than before"
        for number, update in enumerate(run.noted("update")):
            calls = {call for call, *_ in responses_of(update)}
            assert calls == {number}, f"update {number} trained on the responses of calls {calls}"

    def test_rollout_phase_still_works_on_its_own(self, build):
        trainer = build(updates_per_call=1)
        trainer.step = 0
        got = trainer.rollout_phase()  # older tests call it like this: no arguments, before train()
        kinds = [type(x).__name__ for x in got] if isinstance(got, (list, tuple)) else type(got)
        assert kinds == ["dict"] * PASSES, (
            f"with one update a call, rollout_phase() returns one list of {PASSES} micro-batches, "
            f"because older tests need that. Here it returned {kinds}"
        )

    @pytest.mark.parametrize("k", [1, 2])
    def test_without_vllm_the_run_works_or_says_why_not(self, train, k):
        try:
            check_that_every_update_is_whole(train(updates_per_call=k, vllm=False))
        except (ValueError, NotImplementedError, RuntimeError) as error:
            assert k > 1 and "updates_per_call" in str(error), (
                f"without vLLM and with {k} update(s) a call the run stopped with: {error!r}"
            )

    @pytest.mark.parametrize("value", [0, -1, 1.5, None])
    def test_the_setting_is_a_whole_number_from_one(self, value):
        with pytest.raises(ValueError, match="updates_per_call"):
            validate_rl_config(RLConfig(updates_per_call=value))
