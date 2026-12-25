"""The archived CPU FP32 worker, limited to the one core this episode owns."""
import sys,torch
_set=torch.set_num_threads
torch.set_num_threads=lambda n:_set(1)
from scripts import cpu_kitchen
cpu_kitchen.worker(sys.argv[1])
