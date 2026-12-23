"""vLLM ends with the run, also when the run is killed.

vLLM works in a process of its own. A run that is killed cannot tell it to end. Without help that
process stays, and with it its memory on the GPU, until somebody finds it.
"""

import pytest

from tests.cpu_process import errors_until_all_have_ended, killed, terminated

A_RUN = r"""
import importlib, multiprocessing, sys, time, types


def engine(pipe, extension):
    '''Like vLLM's process: it calls what it is asked for by name, and nothing else ends it.'''
    module, name = extension.rsplit(".", 1)
    worker = getattr(importlib.import_module(module), name)()
    while True:
        pipe.send(getattr(worker, pipe.recv())())


class LLM:
    def __init__(self, worker_extension_cls="builtins.object", **settings):
        self.pipe, its_end = multiprocessing.Pipe()
        start = multiprocessing.get_context("fork").Process
        start(target=engine, args=(its_end, worker_extension_cls), daemon=True).start()

    def collective_rpc(self, method):
        self.pipe.send(method)
        return [self.pipe.recv()]


for name, content in {
    "vllm": dict(LLM=LLM, SamplingParams=object),
    "vllm.lora": {},
    "vllm.lora.request": dict(LoRARequest=object),
    "vllm.distributed": {},
    "vllm.distributed.utils": dict(StatelessProcessGroup=object),
}.items():
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__dict__.update(content)

from vivace.rollout.vllm_worker import VLLMRolloutWorker

VLLMRolloutWorker(model_name="none")
print("ready", flush=True)
time.sleep(1000)
"""


@pytest.mark.parametrize("stop", [killed, terminated])
def test_vllm_ends_with_the_run(stop):
    errors_until_all_have_ended(A_RUN, stop)
