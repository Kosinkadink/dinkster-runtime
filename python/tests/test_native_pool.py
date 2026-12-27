"""Worker pool contracts, without a compiled runtime or GPU."""

import gc
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context

from dinkster_runtime import native_pool
from dinkster_runtime.memory import NativePool


class Backend:
    _handle = 1

    def __init__(self, ordinal, size, revision):
        self.device_ordinal = ordinal
        self.allocated_vmm_bytes = size
        self.revision = revision

    def pool_residency(self):
        return {
            "revision": self.revision,
            "device_uuid": f"GPU-{self.device_ordinal}",
            "host_pool": 1,
            "host_bytes": 10 * self.revision,
            "device_pool": 1,
            "device_bytes": self.allocated_vmm_bytes,
            "shared_context_bytes": 3,
        }

    @staticmethod
    def idle_context_bytes(ordinal):
        return 3

    @staticmethod
    def last_process_vram_bytes(ordinal):
        return None if ordinal == 2 else 100

    def reclaim_vram(self, size):
        self.allocated_vmm_bytes -= min(7, size, self.allocated_vmm_bytes)
        return size

    def release_host_ram(self, size):
        return 0


class WorkerPool(unittest.TestCase):
    def test_rank_threads_resolve_only_the_live_unambiguous_peer(self):
        pool = native_pool()
        self.assertIs(Context().run(native_pool), pool)
        reclaim = pool.peer_reclaimer(2)
        with ThreadPoolExecutor(1) as rank:
            self.assertIs(rank.submit(native_pool).result(), pool)
            with pool.use_devices((2, 0), lambda device, n: n if device == "vram:cuda:2" else 0):
                self.assertEqual(rank.submit(reclaim, 31).result(), 31)
                with pool.use_devices((2,)):
                    self.assertEqual(rank.submit(reclaim, 31).result(), 0)
                self.assertEqual(rank.submit(reclaim, 17).result(), 17)
            self.assertEqual(rank.submit(reclaim, 31).result(), 0)

    def test_physical_pools_and_competing_backends(self):
        pool = NativePool()
        a, b, old = Backend(2, 40, 3), Backend(0, 11, 2), Backend(2, 50, 1)
        pool.track(a, shared=True)
        pool.track(b, shared=True)
        pool.track(old)
        self.assertEqual(pool.footprint("ram"), 30)
        self.assertEqual(pool.footprint("vram:cuda:2"), 43)
        self.assertEqual(pool.device_uuids(), {"vram:cuda:2": "GPU-2", "vram:cuda:0": "GPU-0"})
        self.assertEqual(pool.unmeasured_process_devices(), ("vram:cuda:2",))
        self.assertEqual(pool.reusable_bytes(2), 0)
        self.assertEqual(pool.reusable_bytes(0), 11)
        old._handle = None
        self.assertEqual(pool.reusable_bytes(2), 40)
        with pool.use_devices((2,)):
            self.assertEqual(pool.full_release(), "busy")
            self.assertEqual(pool.trim("vram:cuda:2", 20), 0)
            self.assertEqual(pool.trim("vram:cuda:0", 10), 7)
        self.assertEqual(pool.trim("vram:cuda:2", 20), 7)
        self.assertEqual(pool.full_release(), "complete")
        del a
        gc.collect()
        self.assertEqual(pool.footprint("vram:cuda:2"), 3)

    def test_model_label_tracks_physical_ordinals_without_keeping_model_alive(self):
        class Model:
            def __init__(self):
                self.backends = (Backend(2, 40, 3), Backend(0, 11, 2))

            def mapped_bytes_by_rank(self):
                return [backend.allocated_vmm_bytes for backend in self.backends]

            def park_rank(self, rank):
                return self.backends[rank].reclaim_vram(50)

        pool = NativePool()
        model = Model()
        for backend in model.backends:
            pool.track(backend)
        sizes, park = pool.model_label(model)
        with pool.use_devices((2, 0)):
            model.backends[1].allocated_vmm_bytes = 17
            self.assertEqual(park("vram:cuda:0"), 0)
            self.assertEqual(sizes["vram:cuda:0"], 11)
        self.assertEqual(sizes["vram:cuda:0"], 17)
        self.assertEqual(park("vram:cuda:0"), 7)
        self.assertEqual(sizes, {"vram:cuda:2": 40, "vram:cuda:0": 10, "ram": 0})
        ref = weakref.ref(model)
        del model
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(park("vram:cuda:2"), 0)
