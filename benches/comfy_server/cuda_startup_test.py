"""Check CUDA context charges with other processes and in-process Torch allocations."""

import multiprocessing as mp
import sys
from pathlib import Path


def worker(budget, ready, charges, index):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from dinkster_runtime.patcher import DinksterBackend, _get_ffi

    _get_ffi()
    ready.wait()
    try:
        backend = DinksterBackend(budget)
        charges[index] = (
            backend.pool_stats()["context_allocated_bytes"]
            - backend.pool_residency()["device_bytes"]
        )
        # Hold every context until the last process has measured its charge.
        ready.wait()
        backend.close()
    except Exception:
        ready.abort()
        raise


def measure(budget, count):
    ctx = mp.get_context("spawn")
    ready = ctx.Barrier(count, timeout=45)
    charges = ctx.Array("Q", count)
    children = [ctx.Process(target=worker, args=(budget, ready, charges, i)) for i in range(count)]
    for child in children:
        child.start()
    for child in children:
        child.join()
    print(f"{budget} GiB, {count} processes: {charges[:]}", flush=True)
    assert all(child.exitcode == 0 for child in children)
    return charges[:]


def check_torch_reservation():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from dinkster_runtime.patcher import DinksterBackend

    import torch

    torch.cuda.init()
    backend = DinksterBackend(4)
    try:
        backend.resize_budget(4 << 30)
        before = backend.pool_residency()["shared_context_bytes"]
        weights = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
        backend.resize_budget(4 << 30)
        after = backend.pool_residency()["shared_context_bytes"]
        print(f"Native context before and after Torch weights: {before}, {after}")
        assert abs(after - before) <= 32 << 20
        del weights
    finally:
        backend.close()


if __name__ == "__main__":
    for budget in (4, 1):
        solo, = measure(budget, 1)
        pair = measure(budget, 2)
        assert solo > 0 and all(abs(charge - solo) <= 32 << 20 for charge in pair)
    check_torch_reservation()
