"""Physical pool accounting shared by the native backends in one worker."""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

if TYPE_CHECKING:
    from .patcher import DinksterBackend


class _Pool(NamedTuple):
    revision: int
    nbytes: int
    device: str
    backend: DinksterBackend | None


class NativePool:
    """Keep only weak references to backends and models owned by the caller.

    Trim and release are synchronous. An async adapter should run them in a
    worker thread so cancellation cannot release the lock while CUDA is busy.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reclaim_lock = threading.Lock()
        self._backends: list[weakref.ReferenceType[DinksterBackend]] = []
        self._shared: weakref.WeakValueDictionary[int, DinksterBackend] = (
            weakref.WeakValueDictionary()
        )
        self._contexts: dict[int, tuple[str, type[DinksterBackend]]] = {}
        self._leases: dict[str, dict[object, Callable[[str, int], int] | None]] = {}
        self._mapped: weakref.WeakKeyDictionary[Any, dict[str, int]] = weakref.WeakKeyDictionary()

    @contextmanager
    def use_devices(
        self, ordinals: Sequence[int], peer: Callable[[str, int], int] | None = None
    ) -> Iterator[None]:
        devices = tuple(f"vram:cuda:{i}" for i in ordinals)
        if len(set(devices)) != len(devices) or any(type(i) is not int or i < 0 for i in ordinals):
            raise ValueError("Expected distinct nonnegative device ordinals")
        lease = object()
        with self._reclaim_lock, self._lock:
            for device in devices:
                self._leases.setdefault(device, {})[lease] = peer
        try:
            yield
        finally:
            with self._reclaim_lock:
                with self._lock:
                    for device in devices:
                        del self._leases[device][lease]
                        if not self._leases[device]:
                            del self._leases[device]
                self._refresh_mappings()

    def peer_reclaimer(self, ordinal: int) -> Callable[[int], int]:
        device = f"vram:cuda:{ordinal}"

        def reclaim(size: int) -> int:
            # Rank threads have no invocation context. A backend can outlive
            # many leases, so resolve the unique current peer on every call.
            with self._lock:
                leases = self._leases.get(device)
                peer = next(iter(leases.values())) if leases and len(leases) == 1 else None
            return peer(device, size) if peer else 0

        return reclaim

    def track(self, backend: DinksterBackend, *, shared: bool = False) -> None:
        ordinal = backend.device_ordinal
        with self._lock:
            if shared:
                self._shared[ordinal] = backend
            if any(ref() is backend for ref in self._backends):
                return
            self._backends.append(weakref.ref(backend))
        if getattr(backend, "_handle", None) is not None:
            uuid = str(backend.pool_residency()["device_uuid"])
            if uuid != "cpu":
                with self._lock:
                    self._contexts[ordinal] = (uuid, type(backend))

    def reusable_bytes(self, ordinal: int) -> int:
        with self._lock:
            shared = self._shared.get(ordinal)
            context = self._contexts.get(ordinal)
            if any(
                (b := ref()) is not None
                and b.device_ordinal == ordinal
                and b is not shared
                and getattr(b, "_handle", None) is not None
                for ref in self._backends
            ):
                return 0
        if shared is not None and getattr(shared, "_handle", None) is not None:
            return shared.allocated_vmm_bytes
        return context[1].idle_context_bytes(ordinal) if context else 0

    def _pools(self) -> dict[tuple[str, int], _Pool]:
        with self._lock:
            self._backends = [ref for ref in self._backends if ref() is not None]
            refs = tuple(self._backends)
            contexts = dict(self._contexts)
        pools: dict[tuple[str, int], _Pool] = {}
        for ref in refs:
            backend = ref()
            if backend is None or getattr(backend, "_handle", None) is None:
                continue
            snap = backend.pool_residency()
            revision = int(snap["revision"])
            uuid = str(snap["device_uuid"])
            if uuid != "cpu":
                contexts.pop(backend.device_ordinal, None)
            # Host pools can span GPUs, and separate handles can report the
            # same device pool. Pick the newest revision of each independently.
            for key, device, nbytes in (
                (("ram", int(snap["host_pool"])), "ram", int(snap["host_bytes"])),
                (
                    (uuid, int(snap["device_pool"])),
                    "ram" if uuid == "cpu" else f"vram:cuda:{backend.device_ordinal}",
                    int(snap["device_bytes"]) + int(snap["shared_context_bytes"]),
                ),
            ):
                if key not in pools or revision > pools[key].revision:
                    pools[key] = _Pool(revision, nbytes, device, backend)
        for ordinal, (uuid, driver) in contexts.items():
            if retained := driver.idle_context_bytes(ordinal):
                pools[uuid, 0] = _Pool(0, retained, f"vram:cuda:{ordinal}", None)
        return pools

    def unmeasured_process_devices(self) -> tuple[str, ...]:
        with self._lock:
            contexts = dict(self._contexts)
        return tuple(
            f"vram:cuda:{i}"
            for i, (_, driver) in contexts.items()
            if driver.last_process_vram_bytes(i) is None
        )

    def footprint_devices(self) -> tuple[str, ...]:
        return tuple(sorted({pool.device for pool in self._pools().values()}))

    def device_uuids(self) -> dict[str, str]:
        return {
            pool.device: uuid for (uuid, _), pool in self._pools().items() if pool.device != "ram"
        }

    def footprint(self, device: str) -> int:
        return sum(pool.nbytes for pool in self._pools().values() if pool.device == device)

    def _refresh_mappings(self) -> None:
        # Native ranks are mutably borrowed during execution. Readers see the
        # last completed snapshot until every lease has returned its ranks.
        if self._leases or not self._mapped:
            return
        from .patcher import host_weight_bytes_by_model

        models = list(self._mapped)
        try:
            host = host_weight_bytes_by_model(models)
        except RuntimeError:
            for model in models:
                self._mapped[model].clear()
            logging.getLogger(__name__).warning("Cannot read native host mappings", exc_info=True)
            return
        for model, ram in zip(models, host, strict=True):
            sizes = self._mapped[model]
            try:
                if hasattr(model, "mapped_bytes_by_rank"):
                    ranks = zip(model.backends, model.mapped_bytes_by_rank(), strict=True)
                else:
                    ranks = [(model.backend, model.mapped_vmm_bytes)]
                current = {f"vram:cuda:{be.device_ordinal}": size for be, size in ranks}
                sizes.clear()
                sizes.update(current, ram=ram)
            except RuntimeError:
                sizes.clear()
                logging.getLogger(__name__).warning(
                    "Cannot read native model mappings", exc_info=True
                )

    def model_label(self, model: Any) -> tuple[dict[str, int], Callable[[str], int]]:
        with self._reclaim_lock:
            sizes = self._mapped.setdefault(model, {})
            self._refresh_mappings()
        ref = weakref.ref(model)

        def park(device: str) -> int:
            if not self._reclaim_lock.acquire(blocking=False):
                return 0
            try:
                target = ref()
                if target is None or self._leases or not sizes.get(device) or device == "ram":
                    return 0
                before = self.footprint(device)
                if hasattr(target, "park_rank"):
                    rank = next(
                        i
                        for i, backend in enumerate(target.backends)
                        if device == f"vram:cuda:{backend.device_ordinal}"
                    )
                    reported = target.park_rank(rank)
                else:
                    reported = target.park_to_host()
                self._refresh_mappings()
                return min(max(0, reported), max(0, before - self.footprint(device)))
            finally:
                self._reclaim_lock.release()

        return sizes, park

    @staticmethod
    def _trim(pool: _Pool, physical: str, size: int) -> int:
        if pool.backend is None or not pool.nbytes:
            return 0
        if physical == "ram":
            return pool.backend.release_host_ram(size)
        return pool.backend.reclaim_vram(size)

    def full_release(self) -> Literal["busy", "complete"]:
        with self._reclaim_lock:
            if self._leases:
                return "busy"
            for (physical, _), pool in self._pools().items():
                self._trim(pool, physical, pool.nbytes)
            self._refresh_mappings()
            return "complete"

    def trim(self, device: str, size: int) -> int:
        with self._reclaim_lock:
            if size <= 0 or device in self._leases:
                return 0
            pools = self._pools()
            initial = sum(pool.nbytes for pool in pools.values() if pool.device == device)
            credit = 0
            for (physical, _), pool in pools.items():
                if pool.device != device or not pool.nbytes or pool.backend is None:
                    continue
                before = self.footprint(device)
                reported = self._trim(pool, physical, size - credit)
                credit += min(max(0, reported), max(0, before - self.footprint(device)))
                if credit >= size:
                    break
            self._refresh_mappings()
            return min(credit, max(0, initial - self.footprint(device)))


_pool = NativePool()


def native_pool() -> NativePool:
    """Return this worker's registry without loading the native library."""
    return _pool
