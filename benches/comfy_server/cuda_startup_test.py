"""Compare cold CUDA context charges with and without another process starting on the card."""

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


if __name__ == "__main__":
    for budget in (4, 1):
        solo, = measure(budget, 1)
        pair = measure(budget, 2)
        assert solo > 0 and all(abs(charge - solo) <= 32 << 20 for charge in pair)
