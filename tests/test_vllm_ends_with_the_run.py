"""vLLM ends with the program that started it, also when that is killed.

vLLM works in a process of its own. A program that is killed cannot tell it to end. Without help
that process stays, and with it its memory on the GPU, until somebody finds it.
"""

import subprocess
import sys

import pytest

from tests.cpu_process import REPO, errors_until_all_have_ended, killed, terminated

STAND_IN = r"""
import importlib, multiprocessing, os, sys, time, types


def engine(pipe, extension):
    '''Like vLLM's process: it calls what it is asked for by name, and nothing else ends it.'''
    module, name = extension.rsplit(".", 1)
    worker = getattr(importlib.import_module(module), name)()
    while True:
        pipe.send(getattr(worker, pipe.recv())())


def leader(*its_worker):
    '''With several GPUs vLLM has this process too. It starts the workers, and no call reaches it.'''
    multiprocessing.get_context("fork").Process(target=engine, args=its_worker).start()
    time.sleep(1000)


class LLM:
    def __init__(self, worker_extension_cls="builtins.object", tensor_parallel_size=1, **settings):
        self.pipe, its_end = multiprocessing.Pipe()
        leads = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1") == "1"
        first = leader if tensor_parallel_size > 1 and leads else engine
        start = multiprocessing.get_context("fork").Process
        # A daemon does not keep a program alive that stops with an error. A killed one leaves it.
        start(target=first, args=(its_end, worker_extension_cls), daemon=first is engine).start()

    def collective_rpc(self, method):
        self.pipe.send(method)
        return [self.pipe.recv()]

    def generate(self, *args, **settings):
        print("ready", flush=True)
        time.sleep(1000)

    def enqueue(self, *args, **settings):
        pass

    sleep = wake_up = enqueue
    wait_for_completion = generate


for name, content in {
    "vllm": dict(LLM=LLM, SamplingParams=dict),
    "vllm.lora": {},
    "vllm.lora.request": dict(LoRARequest=object),
    "vllm.distributed": {},
    "vllm.distributed.utils": dict(StatelessProcessGroup=object),
}.items():
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__dict__.update(content)
"""

TRAINING = STAND_IN + r"""
from vivace.rollout.vllm_worker import VLLMRolloutWorker

VLLMRolloutWorker(model_name="none").llm.generate()
"""

SCORING = STAND_IN + r"""
import transformers
from vivace.envs import Example, make_env
from vivace.scripts.eval import main

type(make_env("math500")).load_split = lambda self, split: [Example("p", "1")]
transformers.AutoTokenizer.from_pretrained = lambda name: lambda texts: {"input_ids": [[0]]}
main(["--model", "none", "--sets", "math500"])
"""

SCORING_ON_TWO_GPUS = SCORING.replace('"math500"])', '"math500", "--tensor-parallel", "2"])')


@pytest.mark.parametrize("stop", [killed, terminated])
@pytest.mark.parametrize("program", [TRAINING, SCORING, SCORING_ON_TWO_GPUS],
                         ids=["vivace-train", "vivace-eval", "vivace-eval on two GPUs"])
def test_vllm_ends_with_the_run(program, stop):
    errors_until_all_have_ended(program, stop)


# Like the file that pip installs for the command. vLLM works in a process that Python starts anew,
# and there Python reads this file first. `vllm` stands for the half minute that vLLM needs until it
# can be called. The process has the name that vLLM gives it.
KILLED_AT_THE_START = """
import multiprocessing, time
from vivace.scripts.{script} import main


def vllm():
    print("ready", flush=True)
    time.sleep(1000)


if __name__ == "__main__":
    process = multiprocessing.get_context("spawn").Process(target=vllm, name="EngineCore")
    process.start()
    process.join()
"""


@pytest.mark.parametrize("script", ["train", "eval"])
def test_vllm_ends_with_a_run_that_is_killed_while_vllm_starts(script, tmp_path):
    program = tmp_path / f"vivace-{script}"
    program.write_text(KILLED_AT_THE_START.format(script=script))
    errors_until_all_have_ended([program], killed)


@pytest.mark.parametrize("script", ["train", "eval"])
def test_the_run_itself_goes_on_when_its_shell_ends(script):
    """For example after `nohup vivace-eval ... &`."""
    program = f"""
import ctypes, vivace.scripts.{script}

signal = ctypes.c_int()
ctypes.CDLL(None).prctl(2, ctypes.byref(signal))  # 2 is PR_GET_PDEATHSIG
assert signal.value == 0, "Linux kills this run when the process that started it ends"
"""
    subprocess.run([sys.executable, "-c", program], cwd=REPO, check=True)
