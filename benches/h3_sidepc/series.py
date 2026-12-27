import os
import subprocess
import sys
import time
from pathlib import Path

tag, policy, *cases = sys.argv[1:]
scripts = Path(__file__).resolve().parent
assert Path(tag).name == tag and cases and cases[0] == "0"
assert policy == ("comfy_kitchen_int8" if tag.startswith("managed-") else "ck")
assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7"
assert not any(
    os.getenv(k)
    for k in (
        "GUIDE",
        "INTERVALS",
        "TRACE_WARM",
        "DIRECT_SAVE",
        "CUDA_INJECTION64_PATH",
        "SM86_LOG",
        "SM86_TRACE",
        "H3_CAPTURE",
        "DK_LOAD_TRACE",
        "DK_H3_SPANS",
    )
)
if "-capture-" in tag:
    capture = Path(tag + "-capture").resolve()
    capture.mkdir()
    os.environ["H3_CAPTURE"] = str(capture)
    if tag.startswith("stock-"):
        os.environ["CUDA_INJECTION64_PATH"] = str(
            Path("profile74.dll").resolve(strict=True)
        )
        os.environ["SM86_TRACE"] = str(capture / "stock")
if "-first-trace-" in tag:
    assert "-capture-" not in tag and "ck2" not in tag
    os.environ["CUDA_INJECTION64_PATH"] = str(
        Path("profile74.dll").resolve(strict=True)
    )
    os.environ["SM86_TRACE"] = str(Path(tag).resolve())
    if tag.startswith("managed-"):
        os.environ["DK_H3_SPANS"] = str(Path(tag + "-spans").resolve())
os.environ.update(
    PYTHONPATH=str(Path("comfy").resolve()),
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    DO_NOT_TRACK="1",
    PYTHONUTF8="1",
    PYTHONDONTWRITEBYTECODE="1",
)
with open(tag + "-gpu.csv", "x") as f:
    proc = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,uuid,enforced.power.limit,power.draw,clocks.sm,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv",
            "--loop-ms=200",
        ],
        stdout=f,
    )
    monitor = None
    try:
        if "-first-" in tag:
            assert "ck2" not in tag
            monitor = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    scripts / "residency.py",
                    tag,
                    str(os.getpid()),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            assert monitor.stdout.readline().strip() == b"ready"
        print("driver_launch_ns", time.time_ns())
        if tag.startswith("managed-"):
            m = Path("managed-h3full").resolve()
            os.environ.pop("PYTHONPATH")
            os.environ.update(
                DINKSTER_LANE_PORT="24786",
                HOME=str(m / "home"),
                USERPROFILE=str(m / "home"),
                DINKSTER_HOME=str(m / "home/Dinkster"),
                LOCALAPPDATA=str(m / "local"),
                APPDATA=str(m / "roaming"),
                XDG_DATA_HOME=str(m / "data"),
                TMP=str(m / "tmp"),
                TEMP=str(m / "tmp"),
                TMPDIR=str(m / "tmp"),
            )
            subprocess.run(
                [
                    sys.executable,
                    "-P",
                    "-u",
                    scripts / "managed_run.py",
                    tag,
                    policy,
                    *cases,
                ],
                cwd=m,
                check=True,
            )
        else:
            assert tag.startswith("stock-") and not os.getenv("DINKSTER_FFI_LIB")
            subprocess.run(
                [
                    sys.executable,
                    "-P",
                    "-u",
                    scripts / "comfy_render.py",
                    tag,
                    policy,
                    *cases,
                ],
                check=True,
            )
    finally:
        proc.terminate()
        proc.wait()
        if monitor:
            monitor.communicate(timeout=15)
            assert monitor.returncode == 0
