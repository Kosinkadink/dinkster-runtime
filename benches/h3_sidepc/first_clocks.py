"""Emit a reversible git patch from the pinned private SidePC build, without editing it."""

import difflib
import hashlib
import sys
from pathlib import Path

# Locations before statements, keyed to normalized sources at 0122fb1 and bb12654.
SITE = "python/Lib/site-packages/"
PROBES = {
    SITE + "dinkster_server/app.py": (
        "0f3a8c35a90f41b343bcc289802f0f7965db3189293cf4a1b85eb0a8e66e8740",
        {
            3557: "assets",
            3558: "assets_done",
            3782: "preflight",
            3783: "preflight_done",
            5009: "prepare_job",
            5031: "licenses_done",
        },
    ),
    SITE + "dinkster_engine/engine.py": (
        "4538736b225bc59f0e0907fb4c8fa84b3c032b1a50e723547b0c651abc3f35cf",
        {
            2890: "prepare_types",
            2891: "types_ready",
            2241: "validate",
            2252: "plan",
            2257: "planned",
            2577: "lease",
            2584: "invoke",
        },
    ),
    SITE + "dinkster_workers/isolated.py": (
        "3b7909d182a51abbcd14815ae68d6325be6279ed144f97bac80cfd9041ef812d",
        {
            688: "interpreter",
            691: "interpreter_done",
            738: "spawn",
            750: "spawned",
            769: "connected",
            779: "sessions_ready",
        },
    ),
    SITE + "dinkster_workers/host.py": (
        "65df76e646451db71bc8c0185903c738875c0107658e84dbc9ab8b0b1e37ca76",
        {
            3598: "main",
            3686: "bootstrap",
            3690: "bootstrapped",
            1007: "providers",
            1011: "load_pack",
            1012: "pack_loaded",
            499: "attention",
            502: "attention_done",
            1037: "registry_ready",
            1467: "measure",
            1470: "hello",
            1471: "hello_sent",
        },
    ),
}

# Snapshot packs are immutable. Observe lines in the worker after normal loading.
NATIVE = "pack-sources/dinkster-minimax/dinkster_minimax/native.py"
LINES = {
    511: "tokenizer_import",
    514: "inference_init",
    515: "fallback_import",
    516: "fallback_tokenizer",
    519: "from_pretrained",
    520: "special_tokens",
    556: "weights_path",
    557: "path_ready",
    560: "weight_plan",
    571: "plan_ready",
    575: "resident_path",
    576: "resident",
    585: "tokenize",
    595: "tokenizer",
    600: "vocabulary_ready",
    601: "tokens_ready",
    604: "condition",
    605: "devices",
    606: "obtain",
    607: "encode",
    608: "encoded",
}


def profile_source():
    return f"""
def _h3_profile():
    import sys
    module = sys.modules.get("dinkster_minimax.native")
    if module is None:
        return
    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    monitor.use_tool_id(tool, "h3-first")
    marks = {LINES!r}
    def line_event(code, line):
        if line in marks:
            _h3_mark(marks[line])
    monitor.register_callback(tool, monitor.events.LINE, line_event)
    clip = module.NativeClip
    for fn in (module._bundled_tokenizer, clip.tokenize, clip.native_host_plan,
               clip.resident, clip.encode_from_tokens_scheduled):
        monitor.set_local_events(tool, fn.__code__, monitor.events.LINE)
    _h3_mark("profile_ready")
"""


def patch(root):
    native = (root / NATIVE).read_text(encoding="utf-8")
    if (
        hashlib.sha256(native.encode()).hexdigest()
        != "e02ad56bbfde771e81834fdecccffb0d2899dc182a5430324e893fec55db87c2"
    ):
        raise ValueError("Unexpected MiniMax source")
    for name, (digest, marks) in PROBES.items():
        src = (root / name).read_text(encoding="utf-8")
        if hashlib.sha256(src.encode()).hexdigest() != digest:
            raise ValueError(f"Unexpected source: {name}")
        original = src.splitlines(keepends=True)
        lines = original.copy()
        for number, event in marks.items():
            line = lines[number - 1]
            indent = line[: len(line) - len(line.lstrip())]
            detail = ""
            if name.endswith("engine.py") and number < 2800:
                detail = ", label"
            if event in {"load_pack", "pack_loaded", "attention", "attention_done"}:
                detail = ", manifest.name"
            lines[number - 1] = f"{indent}_h3_mark('{event}'{detail})\n" + line
        index = original.index("from __future__ import annotations\n") + 1
        lines.insert(
            index,
            f"""
def _h3_mark(event, detail="-"):
    import time, os
    begin = time.time_ns()
    pid = os.getpid()
    with open({str(root / "first-clock-")!r} + str(pid) + '.csv', 'a') as stream:
        print(begin, time.process_time_ns(), event, detail, time.time_ns(), sep=',', file=stream)
""",
        )
        if name.endswith("/host.py"):
            lines.insert(index, profile_source())
            lines.insert(
                lines.index("    registries = [item[1][1] for item in loaded]\n"),
                "    _h3_profile()\n",
            )
        result = "".join(lines)
        compile(result, name, "exec")
        yield from difflib.unified_diff(
            original, result.splitlines(keepends=True), "a/" + name, "b/" + name
        )


if __name__ == "__main__":
    sys.stdout.buffer.write("".join(patch(Path.cwd())).encode())
