"""With several GPUs torchrun starts one trainer for each. They end with it, also when it is killed.

Without help the trainers go on: they train to the last step, and nobody sees it.
"""

from tests.cpu_process import errors_until_all_have_ended, killed

TWO_TRAINERS = r"""
import sys
from torch.distributed.run import main

TRAINER = '''
import os, time, torch, torch.distributed as dist
from vivace.utils.distributed import init_distributed

os.environ["GLOO_SOCKET_IFNAME"] = "lo"
torch.cuda.set_device = lambda gpu: None
join = dist.init_process_group
dist.init_process_group = lambda **nccl: join("gloo")
rank, _, _ = init_distributed()
dist.barrier()
if rank == 0:
    print("ready", flush=True)
time.sleep(60)
'''
main(["--standalone", "--nproc-per-node=2", "--no-python", sys.executable, "-c", TRAINER])
"""


def test_the_trainers_end_with_torchrun():
    errors_until_all_have_ended(TWO_TRAINERS, killed)
