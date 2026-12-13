"""The two NVML readings the comparison needs, through the driver's library and no package."""
import ctypes
import os


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Process(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("used", ctypes.c_ulonglong),
        ("gpu_instance", ctypes.c_uint),
        ("compute_instance", ctypes.c_uint),
    ]


_NVML_VALUE_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF


def _load_nvml() -> ctypes.CDLL:
    if os.name == "nt":
        for cand in (
            "nvml.dll",
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ):
            try:
                return ctypes.CDLL(cand)
            except OSError:
                continue
        raise RuntimeError("Could not load nvml.dll on Windows")
    return ctypes.CDLL("libnvidia-ml.so.1")


class Device:
    """One GPU, by the UUID `nvidia-smi -L` prints (`GPU-...`)."""

    def __init__(self, uuid: str) -> None:
        self._lib = _load_nvml()
        self._check(self._lib.nvmlInit_v2())
        self._handle = ctypes.c_void_p()
        self._check(self._lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(self._handle)))

    @staticmethod
    def _check(rc: int) -> None:
        if rc != 0:
            raise RuntimeError(f"NVML call failed with code {rc}")

    def free_bytes(self) -> int:
        mem = _Memory()
        self._check(self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)))
        return int(mem.free)

    def process_bytes(self, pid: int) -> int:
        """Device memory NVML attributes to `pid`, 0 when it holds none."""
        count = ctypes.c_uint(64)
        procs = (_Process * 64)()
        self._check(self._lib.nvmlDeviceGetComputeRunningProcesses_v3(self._handle, ctypes.byref(count), procs))
        return sum(
            int(p.used)
            for p in procs[: count.value]
            if p.pid == pid and int(p.used) != _NVML_VALUE_NOT_AVAILABLE
        )

    def driver_version(self) -> str:
        buf = ctypes.create_string_buffer(96)
        self._check(self._lib.nvmlSystemGetDriverVersion(buf, 96))
        return buf.value.decode()
