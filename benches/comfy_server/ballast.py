"""Holds device memory so that `target_free` bytes stay free on the card, until stdin closes.

usage: ballast.py <bytes to leave free>
"""
import sys

import torch

target = int(sys.argv[1])
torch.cuda.init()
n_bytes = max(0, torch.cuda.mem_get_info(0)[0] - target)
held = torch.zeros(n_bytes, dtype=torch.uint8, device="cuda")
torch.cuda.synchronize()
print("ready", torch.cuda.mem_get_info(0)[0], flush=True)
sys.stdin.read()
