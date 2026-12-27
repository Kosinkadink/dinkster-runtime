"""External Windows counters. System cache and disk traffic are host-wide, not per file."""

import csv
import ctypes as ct
import os
import sys
import threading
import time
from pathlib import Path

import psutil


class PerformanceInfo(ct.Structure):
    _fields_ = (
        [("cb", ct.c_ulong)]
        + [
            (k, ct.c_size_t)
            for k in [
                "commit",
                "limit",
                "peak",
                "total",
                "available",
                "cache",
                "kernel",
                "paged",
                "nonpaged",
                "page_size",
            ]
        ]
        + [(k, ct.c_ulong) for k in ("handles", "processes", "threads")]
    )


stop = threading.Event()


def listen():
    sys.stdin.buffer.read()
    stop.set()


threading.Thread(target=listen, daemon=True).start()
root = Path.cwd() / "managed-h3full/installation/builds"
# A Windows virtualenv launcher can sit between this monitor and the series driver.
driver = int(sys.argv[2])
info = PerformanceInfo()
with open(sys.argv[1] + "-memory.csv", "x", newline="", buffering=1) as f:
    w = csv.writer(f)
    w.writerow(
        [
            "utc_ns",
            "cache",
            "available",
            "disk_read",
            "pid",
            "parent",
            "born",
            "rss",
            "private",
            "faults",
            "read",
            "cpu",
            "end_ns",
        ]
    )
    first = True
    while not stop.is_set():
        start = time.time_ns()
        if not ct.windll.psapi.GetPerformanceInfo(ct.byref(info), ct.sizeof(info)):
            raise ct.WinError()
        disk = psutil.disk_io_counters(nowrap=False)
        system = [
            start,
            info.cache * info.page_size,
            info.available * info.page_size,
            disk.read_bytes if disk else -1,
        ]
        w.writerow(system + [0] * 8 + [time.time_ns()])
        children = {p.pid for p in psutil.Process(driver).children(recursive=True)}
        for p in psutil.process_iter(["name"]):
            if (
                not (p.info["name"] or "").lower().startswith("python")
                or p.pid == os.getpid()
            ):
                continue
            try:
                with p.oneshot():
                    if p.pid not in children and not Path(p.exe()).is_relative_to(root):
                        continue
                    mem = p.memory_info()
                    cpu = p.cpu_times()
                    w.writerow(
                        system
                        + [
                            p.pid,
                            p.ppid(),
                            p.create_time(),
                            mem.rss,
                            getattr(mem, "private", -1),
                            getattr(mem, "num_page_faults", -1),
                            p.io_counters().read_bytes,
                            cpu.user + cpu.system,
                            time.time_ns(),
                        ]
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if first:
            print("ready", flush=True)
            first = False
        stop.wait(0.2)
