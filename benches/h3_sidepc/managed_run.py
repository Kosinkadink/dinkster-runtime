import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request as http
from pathlib import Path

import psutil

root = Path.cwd()
assert root.name == "managed-h3full"
build = (
    root / "installation/builds" / (root / "installation/current").read_text().strip()
)
dll = Path(os.environ["DINKSTER_FFI_LIB"]).resolve(strict=True)
assert dll.is_relative_to(root.parent / "h3full") and dll.name == "dinkster_ffi.dll"
with dll.open("rb") as source:
    digest = hashlib.file_digest(source, "sha256").hexdigest()
assert digest == os.environ["SM86_EXPECTED_SHA"]
install = build / "python/Lib/site-packages/dinkster_runtime"
with (install / "_bin/dinkster_ffi.dll").open("rb") as source:
    assert (
        hashlib.file_digest(source, "sha256").hexdigest()
        == os.environ["SM86_INSTALLED_SHA"]
    )
if not os.getenv("H3_CAPTURE"):
    assert (install / "patcher.py").read_text() == (
        root.parent / "h3full/clean/python/dinkster_runtime/patcher.py"
    ).read_text()
supervisor = [
    str(build / "python/python.exe"),
    "-I",
    "-B",
    "-m",
    "dinkster_supervisor.environment",
    "--root",
    str(root / "installation"),
]
frontend = ["--frontend-root", str(root / "static")]
port = os.environ["DINKSTER_LANE_PORT"]
device = os.environ["CUDA_VISIBLE_DEVICES"]
assert port == "24786" and device == "GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7"
base = "http://127.0.0.1:" + port
tag, attn, *cases = sys.argv[1:]
out = root / tag
out.mkdir()


def api(route, data=None):
    try:
        with http.urlopen(
            http.Request(
                base + route,
                data=json.dumps(data).encode() if data else None,
                headers={"Content-Type": "application/json"},
            ),
            timeout=60,
        ) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        print(route, e.code)
        raise


def wait(probe):
    for _ in range(240):
        try:
            if probe():
                return
        except urllib.error.URLError:
            pass
        time.sleep(1)
    raise TimeoutError(probe)


assets = json.loads(Path("assets.json").read_text())
model, encoder, audio, video, adapter = assets.values()


def link(n, o):
    return {"$link": {"node": n, "output": o}}


nodes = {}


def node(n, t, **inputs):
    nodes[n] = {"nodeType": "dinkster." + t, "inputs": inputs}


node("load", "models.unet_loader", unet_name=model, weight_dtype="default")
node("clip", "models.clip_loader", clip_name=encoder, type="minimax")
for n, a in [("video", video), ("audio", audio)]:
    node(n, "models.vae_loader", vae_name={"$typed": {"type": "ASSET", "value": a}})
node(
    "lora",
    "models.lora_loader_model_only",
    model=link("load", "MODEL"),
    lora_name=adapter,
    strength_model=1.0,
)
node(
    "pref",
    "models.execution_preferences",
    model=link("lora", "MODEL"),
    backend="rust",
    gpu_count="auto",
    strategy="auto",
    allow_approximate=attn != "default",
    transfer="uncompressed",
    attention=attn,
)
node(
    "text",
    "minimax.mini_max_h3_image_to_video",
    clip=link("clip", "CLIP"),
    vae=link("video", "VAE"),
    width=736,
    height=1312,
    length=73,
)
node(
    "prepare",
    "sampling.prepare_sampling",
    model=link("pref", "MODEL"),
    steps=6,
    sampler_name="euler",
    scheduler="simple",
    denoise=1.0,
    add_noise="enable",
    start_at_step=0,
    end_at_step=10000,
    return_with_leftover_noise=False,
)
node(
    "guide",
    "sampling.optional_cfg_guider",
    model=link("prepare", "prepared_model"),
    positive=link("text", "positive"),
    cfg=1.0,
)
node(
    "schedule",
    "sampling.manual_sigmas",
    sigmas="1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
)
node(
    "sample",
    "sampling.sampler_custom_advanced",
    noise=link("prepare", "noise"),
    sampler=link("prepare", "sampler"),
    guider=link("guide", "GUIDER"),
    sigmas=link("schedule", "sigmas"),
    latent_image=link("text", "LATENT"),
)
for n, t in [("video", "vae_decode"), ("audio", "vae_decode_audio")]:
    node(n + "dec", "latent." + t, samples=link("sample", "output"), vae=link(n, "VAE"))
node(
    "combine",
    "video.create_video",
    images=link("videodec", "IMAGE"),
    audio=link("audiodec", "AUDIO"),
    fps=24.0,
)
node(
    "save",
    "video.save_video",
    video=link("combine", "video"),
    filename_prefix="parity/" + tag,
)
nodes["save"]["slotVariants"] = {"video": "video", "format": "h264"}
assert not any(
    c.laddr.port == int(port) and c.status == "LISTEN"
    for c in psutil.net_connections(kind="tcp")
)
try:
    start = time.monotonic()
    print("supervisor_launch_ns", time.time_ns())
    subprocess.run(
        [*supervisor, "start", "--yes", "--port", port, "--gpu", device, *frontend],
        check=True,
    )
    wait(
        lambda: (
            api("/api/health").get("ok")
            and not api("/api/composition").get("composing")
        )
    )
    print("startup", time.monotonic() - start)
    mounts = {
        "model": "diffusion",
        "encoder": "text-encoder",
        "adapter": "lora",
        "vae": "vae",
    }
    existing = {m["id"] for m in api("/api/mounts")["mounts"]}
    for name, kind in mounts.items():
        if name not in existing:
            api(
                "/api/mounts",
                {"id": name, "path": str(root / name), "kind": "model/" + kind},
            )

    def ready():
        rows = api("/api/mounts")["mounts"]
        for m in rows:
            assert m["state"] != "failed", m
        return set(mounts) <= {m["id"] for m in rows if m.get("state") == "ready"}

    wait(ready)
    print("mounts_ready_ns", time.time_ns())
    for i in map(int, cases):
        nodes["text"]["inputs"]["prompt"] = Path(f"prompt{i}.txt").read_text()
        nodes["prepare"]["inputs"]["noise_seed"] = 41 + max(1, i)
        body = {
            "clientId": "parity",
            "jobId": str(time.time_ns()),
            "graph": {"nodes": nodes},
            "targets": ["save"],
            "cacheEnabled": False,
        }
        reference = json.loads(
            next(root.parent.glob(f"packet/*/jobs/{i}.request.json")).read_text()
        )
        reference["jobId"] = body["jobId"]
        expected = reference["graph"]["nodes"]
        expected["save"]["inputs"]["filename_prefix"] = "parity/" + tag
        expected["pref"]["inputs"].update(
            attention=attn, allow_approximate=attn != "default"
        )
        assert body == reference
        (out / f"{i}.request.json").write_text(json.dumps(body))
        submitted = time.time_ns()
        start = time.monotonic()
        resp = api("/api/jobs", body)
        accepted = time.time_ns()
        states = []
        while time.monotonic() - start < 600:
            j = api("/api/jobs/" + body["clientId"] + "/" + body["jobId"])
            elapsed = time.monotonic() - start
            if not states or states[-1][1] != j.get("nodeStates"):
                states.append((elapsed, j.get("nodeStates")))
                print(round(elapsed, 3), states[-1][1])
            if j["state"] in ("completed", "cancelled", "failed"):
                break
            time.sleep(0.1)
        (out / f"{i}.json").write_text(
            json.dumps(
                {
                    "job": j,
                    "request_s": elapsed,
                    "states": states,
                    "submit_ns": submitted,
                    "accepted_ns": accepted,
                }
            )
        )
        (out / f"{i}.events.json").write_text(
            json.dumps(api("/api/jobs/by-ref/" + j["jobRef"] + "/events?after=0"))
        )
        print(i, elapsed, j["state"])
        assert j["state"] == "completed"
        events = json.loads((out / f"{i}.events.json").read_text())["events"]
        policy = [
            e["data"]["attentionPolicy"]
            for e in events
            if e.get("nodeId") == "sample" and "attentionPolicy" in e.get("data", {})
        ]
        assert policy == ["auto_exact" if attn == "default" else "ck_int8"], policy
        print("Rust dispatch", policy)
        if i == int(cases[0]):
            found = []
            for proc in psutil.process_iter(["exe"]):
                if proc.info["exe"] and Path(proc.info["exe"]).is_relative_to(build):
                    found.extend(
                        Path(m.path)
                        for m in proc.memory_maps()
                        if Path(m.path).name.lower() == "dinkster_ffi.dll"
                    )
            assert set(found) == {dll}, found
            print("Loaded DLL", dll, digest)
finally:
    subprocess.run([*supervisor, "stop", "--yes"], check=True)
