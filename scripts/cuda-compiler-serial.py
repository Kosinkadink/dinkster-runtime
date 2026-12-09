#!/usr/bin/env python3
"""Bound nvcc memory without changing fatbin architectures or kernel sources."""

import errno
import os
import subprocess
import sys
import tempfile
import time


with open(os.path.join(tempfile.gettempdir(), "dinkster-nvcc.lock"), "a+b") as lock:
    if os.name == "nt":
        import msvcrt

        deadline = time.monotonic() + 5 * 60 * 60
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for the CUDA compiler lock") from error
                time.sleep(0.1)
    else:
        import fcntl

        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)

    env = dict(os.environ)
    env["NVCC_APPEND_FLAGS"] = env.get("NVCC_APPEND_FLAGS", "") + " --threads 1"
    command = sys.argv[1:]
    if os.name != "nt":
        command = ["ccache", *command]
    sys.exit(subprocess.call(command, env=env))
