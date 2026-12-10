"""Streams the weights a PyTorch model keeps off the device through dinkster-runtime.

`dinkster_inference` loads as much of a model as fits and leaves the other modules' weights in
host memory, copying each to the device every time its module runs. `DinksterPyTorchStreamer`
takes those weights over: it packs them once into a page-locked host buffer, one group per
repeated block, and copies a block's group to the device ahead of the block's forward on this
library's own stream, through a few device slots. While a block runs, its modules' parameters
are views of a slot, so the model's own code finds its weights already on the device.

The packed bytes are the checkpoint's weights as loaded, quantized data included. LoRA patches
are not baked in: `dinkster_inference` attaches them to offloaded modules as weight functions
that run on the device, so a strength that changes between steps needs no repacking.

`install_governor` connects `dinkster_inference` to the streamer and to the memory ledger
through `dinkster_inference.model_management.register_external_cuda_governor`.
"""

from __future__ import annotations

import ctypes
import threading
import weakref
from typing import Any, Callable

import torch

from .patcher import DinksterBackend, _get_ffi, _raise_last_err

_ALIGN = 256
_NUM_SLOTS = 3

# torch dtype -> (DLPack type code, bits)
_DL_TYPES = {
    torch.float32: (2, 32),
    torch.float16: (2, 16),
    torch.float64: (2, 64),
    torch.bfloat16: (4, 16),
    torch.uint8: (1, 8),
    torch.int8: (0, 8),
    torch.int16: (0, 16),
    torch.int32: (0, 32),
    torch.int64: (0, 64),
}
if hasattr(torch, "float8_e4m3fn"):
    # DLPack has no 8-bit float; the bytes travel as uint8 and are viewed back.
    _VIEW_AS_UINT8 = {torch.float8_e4m3fn, torch.float8_e5m2}
else:
    _VIEW_AS_UINT8 = set()

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


def _bind_ffi() -> ctypes.CDLL:
    lib = _get_ffi()
    if getattr(lib, "_dk_ring_bound", False):
        return lib
    lib.dk_ring_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t, ctypes.c_size_t]
    lib.dk_ring_create.restype = ctypes.c_void_p
    lib.dk_ring_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_ring_destroy.restype = None
    lib.dk_ring_group_host_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dk_ring_group_host_ptr.restype = ctypes.c_void_p
    lib.dk_ring_seal.argtypes = [ctypes.c_void_p]
    lib.dk_ring_seal.restype = ctypes.c_int
    lib.dk_ring_begin_pass.argtypes = [ctypes.c_void_p]
    lib.dk_ring_begin_pass.restype = None
    lib.dk_ring_acquire.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.dk_ring_acquire.restype = ctypes.c_int
    lib.dk_ring_release.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.dk_ring_release.restype = ctypes.c_int
    lib.dk_ring_overflow_acquires.argtypes = [ctypes.c_void_p]
    lib.dk_ring_overflow_acquires.restype = ctypes.c_uint64
    lib.dk_ring_mapped_bytes.argtypes = [ctypes.c_void_p]
    lib.dk_ring_mapped_bytes.restype = ctypes.c_size_t
    lib.dk_dlpack_cuda_view.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
    ]
    lib.dk_dlpack_cuda_view.restype = ctypes.c_void_p
    lib._dk_ring_bound = True
    return lib


def _device_view(lib: ctypes.CDLL, address: int, device_index: int, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    """A tensor over `shape` elements of `dtype` at a device address this library owns."""
    wire_dtype = torch.uint8 if dtype in _VIEW_AS_UINT8 else dtype
    code, bits = _DL_TYPES[wire_dtype]
    dims = (ctypes.c_int64 * len(shape))(*shape)
    managed = lib.dk_dlpack_cuda_view(ctypes.c_void_p(address), device_index, code, bits, dims, len(shape))
    if not managed:
        raise RuntimeError("dk_dlpack_cuda_view failed")
    # torch renames the capsule when it takes the tensor and then owns the descriptor.
    view = torch.from_dlpack(_PyCapsule_New(managed, b"dltensor", None))
    return view.view(dtype) if wire_dtype is not dtype else view


def _outermost_block(root: torch.nn.Module, module_name: str) -> str | None:
    """Name of the outermost repeated block (a direct child of a ModuleList) that holds
    `module_name`, or None when the module is in no repeated block."""
    parts = module_name.split(".")
    node = root
    for i, part in enumerate(parts[:-1]):
        node = getattr(node, part)
        if isinstance(node, (torch.nn.ModuleList, torch.nn.Sequential)) and parts[i + 1].isdigit():
            return ".".join(parts[: i + 2])
    return None


class _StreamedTensor:
    """One parameter of an offloaded module: where its bytes sit in its group and how to
    present them on the device."""

    __slots__ = ("module", "name", "host_param", "offset", "storage_dtype", "storage_shape", "quantized")

    def __init__(self, module, name, host_param, offset, storage):
        self.module = module
        self.name = name
        self.host_param = host_param
        self.offset = offset
        self.storage_dtype = storage.dtype
        self.storage_shape = tuple(storage.shape)
        # (layout name, layout parameters on the device) for a quantized weight.
        self.quantized = None


def _storage_of(param: torch.Tensor) -> torch.Tensor:
    return param._qdata if hasattr(param, "_qdata") else param.data


class DinksterPyTorchStreamer:
    """Supplies the offloaded weights of one loaded model from a ring of device slots."""

    def __init__(self, backend: DinksterBackend, patcher: Any, device: torch.device):
        self._lib = _bind_ffi()
        self._backend = backend
        self._patcher = weakref.ref(patcher)
        self._root = patcher.get_model_object("diffusion_model")
        self._device = device
        self._device_index = device.index if device.index is not None else torch.cuda.current_device()
        self._handle = None
        self._hooks: list[Any] = []
        self._groups: list[list[_StreamedTensor]] = []
        self._bound: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
        self._in_use: dict[int, list[list[torch.nn.Parameter]]] = {}
        self.group_bytes: list[int] = []
        self.locked = False
        self.rebuilds = 0
        # Set while the patcher has the model unloaded; the packed weights are kept for its return.
        self.detached = False
        self._pass_hook = self._root.register_forward_pre_hook(self._begin_pass)
        self._loaded_bytes = patcher.loaded_size()
        self._build()

    @property
    def num_groups(self) -> int:
        return len(self._groups)

    @property
    def overflow_acquires(self) -> int:
        return int(self._lib.dk_ring_overflow_acquires(self._handle)) if self._handle else 0

    @property
    def mapped_bytes(self) -> int:
        return int(self._lib.dk_ring_mapped_bytes(self._handle)) if self._handle else 0

    def _offloaded(self) -> dict[str, list[tuple[torch.nn.Module, str, torch.Tensor]]]:
        """The parameters the patcher keeps in host memory, by outermost repeated block."""
        root = self._root
        blocks: dict[str, list[tuple[torch.nn.Module, str, torch.Tensor]]] = {}
        for module_name, module in root.named_modules():
            if not getattr(module, "comfy_cast_weights", False):
                continue
            block = _outermost_block(root, module_name)
            if block is None:
                continue
            for name, param in module._parameters.items():
                if param is not None and param.device.type == "cpu":
                    blocks.setdefault(block, []).append((module, name, param))
        return blocks

    def serves(self, patcher: Any) -> bool:
        """Whether the packed groups are exactly what `patcher` keeps off the device now, so
        that another patcher of the same model (a different LoRA strength) can reuse them."""
        packed = {id(st.host_param) for group in self._groups for st in group}
        now = {id(param) for tensors in self._offloaded().values() for _, _, param in tensors}
        if packed != now:
            return False
        self._patcher = weakref.ref(patcher)
        self._loaded_bytes = patcher.loaded_size()
        self.detached = False
        return True

    def keep_patches_on_device(self) -> None:
        """Puts the LoRA matrices of streamed modules on the device once. Left in host memory
        they are copied on every step with a blocking copy, which waits behind the queued
        group copies and stops them overlapping the blocks."""
        for group in self._groups:
            for st in group:
                for fn in (*st.module.weight_function, *st.module.bias_function):
                    if getattr(fn, "is_lowvram_patch", False) and not fn.patch_on_device:
                        fn.patch_on_device = True
                        fn.move_to(self._device)

    def _build(self) -> None:
        root = self._root
        blocks = self._offloaded()
        if not blocks:
            return

        block_names = list(blocks)
        for block in block_names:
            tensors, offset = [], 0
            for module, name, param in blocks[block]:
                storage = _storage_of(param)
                st = _StreamedTensor(module, name, param, offset, storage)
                if hasattr(param, "_qdata"):
                    st.quantized = (param._layout_cls, param._params.to_device(self._device))
                tensors.append(st)
                offset += (storage.numel() * storage.element_size() + _ALIGN - 1) & ~(_ALIGN - 1)
            self._groups.append(tensors)
            self.group_bytes.append(max(offset, _ALIGN))

        sizes = (ctypes.c_size_t * len(self.group_bytes))(*self.group_bytes)
        for slots in range(min(_NUM_SLOTS, len(self.group_bytes)), 0, -1):
            self._handle = self._lib.dk_ring_create(self._backend._handle, sizes, len(self.group_bytes), slots)
            if self._handle:
                break
        if not self._handle:
            self._groups = []
            _raise_last_err(self._lib, "dk_ring_create")

        for g, tensors in enumerate(self._groups):
            base = self._lib.dk_ring_group_host_ptr(self._handle, g)
            host = torch.frombuffer((ctypes.c_ubyte * self.group_bytes[g]).from_address(base), dtype=torch.uint8)
            for st in tensors:
                raw = _storage_of(st.host_param).contiguous().reshape(-1).view(torch.uint8)
                host[st.offset : st.offset + raw.numel()].copy_(raw)
        self.locked = self._lib.dk_ring_seal(self._handle) == 1

        for g, block in enumerate(block_names):
            module = root.get_submodule(block)
            self._hooks.append(module.register_forward_pre_hook(lambda _m, _a, g=g: self._acquire(g)))
            self._hooks.append(module.register_forward_hook(lambda _m, _a, _o, g=g: self._release(g), always_call=True))

    def _stream(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(torch.cuda.current_stream(self._device).cuda_stream)

    def _begin_pass(self, _module, _args) -> None:
        patcher = self._patcher()
        if patcher is not None and patcher.loaded_size() != self._loaded_bytes:
            # The patcher moved weights on or off the device since the groups were packed.
            self._loaded_bytes = patcher.loaded_size()
            self._drop_ring()
            self._build()
            self.keep_patches_on_device()
            self.rebuilds += 1
        if not self._handle:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("a model whose weights are streamed cannot be captured into a CUDA graph")
        self._lib.dk_ring_begin_pass(self._handle)

    def _acquire(self, g: int) -> None:
        address = ctypes.c_void_p()
        if self._lib.dk_ring_acquire(self._handle, g, self._stream(), ctypes.byref(address)) != 0:
            _raise_last_err(self._lib, "dk_ring_acquire")
        params = self._bound.get((g, address.value))
        if params is None:
            params = []
            for st in self._groups[g]:
                view = _device_view(self._lib, address.value + st.offset, self._device_index, st.storage_dtype, st.storage_shape)
                if st.quantized is not None:
                    layout, layout_params = st.quantized
                    view = type(st.host_param)(view, layout, layout_params)
                params.append(torch.nn.Parameter(view, requires_grad=False))
            self._bound[(g, address.value)] = params
        for st, param in zip(self._groups[g], params):
            # A module the patcher has since loaded fully keeps its own weights.
            if st.module._parameters[st.name] is st.host_param:
                st.module._parameters[st.name] = param
        self._in_use.setdefault(g, []).append(params)

    def _release(self, g: int) -> None:
        params = self._in_use[g].pop()
        if not self._in_use[g]:
            for st, param in zip(self._groups[g], params):
                if st.module._parameters[st.name] is param:
                    st.module._parameters[st.name] = st.host_param
        if self._lib.dk_ring_release(self._handle, g, self._stream()) != 0:
            _raise_last_err(self._lib, "dk_ring_release")

    def _drop_ring(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self._bound = {}
        self._in_use = {}
        if self._handle:
            torch.cuda.synchronize(self._device)
            self._lib.dk_ring_destroy(self._handle)
            self._handle = None
        self._groups = []
        self.group_bytes = []

    def close(self) -> None:
        """Frees the slots and the host buffer and leaves the model as the patcher holds it."""
        self._drop_ring()
        if self._pass_hook is not None:
            self._pass_hook.remove()
            self._pass_hook = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_STREAMERS: dict[int, DinksterPyTorchStreamer] = {}
_DETACH_HOOKED: "weakref.WeakSet[Any]" = weakref.WeakSet()
# Device bytes held back from the patcher's plan for a model's slots, by model.
_RING_RESERVED: dict[int, int] = {}
# How many times weights were packed for a model; reuse across patchers does not count.
STREAMERS_BUILT = 0


def ring_bytes_for(root: torch.nn.Module) -> int:
    """Device bytes the slots need when any of `root`'s repeated blocks may stream: one slot
    holds the largest block."""
    per_block: dict[str, int] = {}
    for module_name, module in root.named_modules():
        block = _outermost_block(root, module_name) if getattr(module, "comfy_cast_weights", False) else None
        if block is None:
            continue
        for param in module._parameters.values():
            if param is not None:
                storage = _storage_of(param)
                size = (storage.numel() * storage.element_size() + _ALIGN - 1) & ~(_ALIGN - 1)
                per_block[block] = per_block.get(block, 0) + size
    return _NUM_SLOTS * max(per_block.values(), default=0)


def _close_streamer_of(patcher: Any, *_args: Any) -> None:
    streamer = _STREAMERS.pop(id(patcher.get_model_object("diffusion_model")), None)
    if streamer is not None:
        streamer.close()


def _on_detach(patcher: Any, *_args: Any) -> None:
    # The patcher often unloads a model only to load it again with other patches. The packed
    # weights stay until the model comes back or the memory is wanted.
    streamer = _STREAMERS.get(id(patcher.get_model_object("diffusion_model")))
    if streamer is not None:
        streamer.detached = True


def close_detached_streamers(keep: Any = None) -> None:
    """Frees the slots and host buffers of models the patcher has unloaded."""
    for key, streamer in list(_STREAMERS.items()):
        if streamer.detached and streamer is not keep:
            streamer.close()
            del _STREAMERS[key]
            _RING_RESERVED.pop(key, None)


def attach_streamer(backend: DinksterBackend, loaded_model: Any) -> DinksterPyTorchStreamer:
    """Gives `loaded_model`'s diffusion model a streamer for the weights it keeps off the
    device. The streamer follows later changes to what is loaded and goes away when the
    patcher detaches the model."""
    from dinkster_inference.patcher_extension import CallbacksMP

    global STREAMERS_BUILT
    patcher = loaded_model.model
    streamer = _STREAMERS.get(id(patcher.get_model_object("diffusion_model")))
    close_detached_streamers(keep=streamer)
    if streamer is None or not streamer.serves(patcher):
        _close_streamer_of(patcher)
        if patcher.loaded_size() < patcher.model_size():
            # The patcher filled the memory it was given; the slots need some of it back.
            root = patcher.get_model_object("diffusion_model")
            short = ring_bytes_for(root) - _RING_RESERVED.get(id(root), 0)
            if short > 0:
                patcher.partially_unload(patcher.offload_device, short)
            _RING_RESERVED[id(root)] = ring_bytes_for(root)
        streamer = DinksterPyTorchStreamer(backend, patcher, loaded_model.device)
        _STREAMERS[id(streamer._root)] = streamer
        STREAMERS_BUILT += 1
    streamer.keep_patches_on_device()
    if patcher not in _DETACH_HOOKED:
        patcher.add_callback(CallbacksMP.ON_DETACH, _on_detach)
        _DETACH_HOOKED.add(patcher)
    return streamer


_RECLAIM_FN = ctypes.CFUNCTYPE(
    ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int
)
_BACKEND_KIND_CUDA = 0


class Governor:
    """Connects `dinkster_inference` in this process to dinkster-runtime's memory ledger.

    The host calls `set_idle(False)` before a job and `set_idle(True)` after it. Between jobs
    another process that is short of device memory may ask for some, and this process then
    unloads models as `dinkster_inference.model_management.free_memory` decides.
    """

    def __init__(self, backend: DinksterBackend, when_still_short: Callable[[int], Any] | None = None):
        import dinkster_inference.model_management as mm

        self._mm = mm
        self._when_still_short = when_still_short
        self._lib = _bind_ffi()
        self._backend = backend
        self._lock = threading.Lock()
        self._idle = False
        self.requests_answered = 0
        self._reclaim_cb = _RECLAIM_FN(self._reclaim)
        self._lib.dk_register_external_memory_reclaimer(ctypes.cast(self._reclaim_cb, ctypes.c_void_p), None)
        mm.register_external_cuda_governor(self._get_free, self._free_memory, self._attach)

    def set_idle(self, idle: bool) -> None:
        with self._lock:
            self._idle = bool(idle)
            self._lib.dk_ledger_set_worker_idle(int(self._idle))

    def close(self) -> None:
        self._mm.register_external_cuda_governor(None, None, None)
        self._lib.dk_register_external_memory_reclaimer(None, None)
        for streamer in list(_STREAMERS.values()):
            streamer.close()
        _STREAMERS.clear()

    def _get_free(self, device: torch.device, mem_free_total: int, mem_free_torch: int):
        # Other processes read what PyTorch holds here from the ledger.
        index = device.index if device.index is not None else torch.cuda.current_device()
        self._lib.dk_ledger_report_external(
            _BACKEND_KIND_CUDA, index, torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device), 0, 0
        )
        # Memory promised to slots that are not mapped at the moment is not free for weights.
        unmapped = sum(_RING_RESERVED.values()) - sum(s.mapped_bytes for s in _STREAMERS.values())
        return mem_free_total - max(0, unmapped), mem_free_torch

    def _free_memory(self, memory_short: int, device: torch.device) -> None:
        close_detached_streamers()
        freed_vram, freed_ram = ctypes.c_size_t(), ctypes.c_size_t()
        self._lib.dk_reclaim_for_external(
            self._backend._handle, int(memory_short), 0, ctypes.byref(freed_vram), ctypes.byref(freed_ram)
        )
        if freed_vram.value < memory_short and self._when_still_short is not None:
            self._when_still_short(int(memory_short) - freed_vram.value)

    def _attach(self, loaded_model: Any, lowvram_model_memory: int) -> None:
        attach_streamer(self._backend, loaded_model)

    def _reclaim(self, _ctx, backend_kind, ordinal, need_vram, _need_ram, _trim) -> int:
        # Runs on a dinkster-runtime thread. A job in progress keeps its models.
        if backend_kind != _BACKEND_KIND_CUDA or need_vram == 0 or not self._lock.acquire(blocking=False):
            return 0
        try:
            if not self._idle:
                return 0
            device = torch.device("cuda", ordinal)
            before = torch.cuda.mem_get_info(device)[0]
            close_detached_streamers()
            self._mm.free_memory(self._mm.get_free_memory(device) + need_vram, device)
            self._mm.soft_empty_cache()
            self.requests_answered += 1
            return max(0, torch.cuda.mem_get_info(device)[0] - before)
        except Exception:
            return 0
        finally:
            self._lock.release()


def install_governor(backend: DinksterBackend, when_still_short: Callable[[int], Any] | None = None) -> Governor:
    """Makes `dinkster_inference` stream offloaded weights through `backend`, ask the other
    processes on the memory ledger when it is short of device memory, and answer theirs.
    `when_still_short` is called with the bytes still missing after the other processes gave
    less than a job asked for; a host that can stop idle processes, whose CUDA contexts the
    ledger cannot free, does so there."""
    return Governor(backend, when_still_short)
