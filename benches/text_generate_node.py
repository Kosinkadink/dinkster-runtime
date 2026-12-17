"""Run the first-party TextGenerate node with raw Qwen3 prompts and no torch.

Install dinkster-engine, dinkster-llm and dinkster-runtime[text]. Pass a Qwen3 model directory.
"""

import argparse
import asyncio
import gc
import importlib.util
import json
import weakref
from importlib.metadata import distribution
from pathlib import Path


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--sample", action="store_true", help="Exercise the node's sampling defaults")
    args = parser.parse_args()
    if importlib.util.find_spec("torch") is not None:
        raise RuntimeError("Use an environment without torch")

    from dinkster_assets import register_asset_type
    from dinkster_assets.mounts import MountDef, MountTable
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_graph import Graph, GraphNode, Link
    from dinkster_memory import PressureSignal
    from dinkster_memory.resident import default_pool
    from dinkster_schema import elaborate
    from dinkster_values import ResourcePins, TypeRegistry, register_core_types
    from dinkster_workers.host import load_pack
    from dinkster_workers.manifest import load_manifest

    mounts = MountTable()
    registry = TypeRegistry()
    register_core_types(registry)
    register_asset_type(registry, mounts)
    path = distribution("dinkster-llm").locate_file("dinkster_llm/dinkster-pack.toml")
    worker, registry, _, _ = load_pack(load_manifest(path), import_from_pack_root=True, registry=registry)
    schema = worker.schemas["dinkster.llm.text_generate"]
    pool = default_pool()
    cache = MemoryLRUCache()
    pins = ResourcePins()
    pool.register_invalidator(cache.drop_referencing)
    pool.register_pins(pins)
    engine = Engine(schemas=worker.schemas, registry=registry, worker=worker, cache=cache, pins=pins)
    kind = "model/text-encoder"
    root = args.model.resolve()
    mounts.add(MountDef("qwen", root, kind=kind))
    assets = {key: mounts.bind_relative_file(kind, root, name).to_wire() for key, name in (
        ("weights", "model.safetensors"), ("config", "config.json"), ("tokenizer", "tokenizer.json")
    )}
    loader = GraphNode("dinkster.llm.load_qwen3", assets)
    await worker.start()
    try:
        previous = None
        for i, prompt in enumerate(args.prompts):
            inputs = {
                "clip": Link("load", "CLIP"),
                "prompt": prompt,
                "max_length": 12,
                "use_default_template": False,
            }
            mode = "on" if args.sample else "off"
            variants = {"sampling_mode": mode}
            generate = GraphNode(schema.node_type, inputs, slot_variants=variants)
            graph = Graph({"load": loader, "generate": generate})
            result = await engine.run(graph, ["load", "generate"])
            clip = result.outputs["load"]["CLIP"].resolve()
            if i:
                assert clip is previous and "load" not in result.executed
            previous = clip
            effective = elaborate(schema, inputs, slot_variants=variants)
            options = {}
            for spec in effective.inputs:
                if spec.id.startswith("sampling_mode."):
                    options[spec.id.removeprefix("sampling_mode.")] = spec.default
            text = result.outputs["generate"]["generated_text"].resolve()
            assert result.outputs["generate"]["thinking"].resolve() == ""
            ids, _ = clip.engine.generate(
                clip.tokenizer.encode(prompt).ids, max_new_tokens=12, do_sample=args.sample, **options
            )
            stop = next((i for i, token in enumerate(ids) if token in clip.stop_ids), len(ids))
            assert text == clip.decode(ids[:stop]).strip()
            print(json.dumps({"prompt": prompt, "tokens": ids[:stop], "text": text}))

        # A graph cache miss must not create a second decoder for the same assets.
        cache.clear()
        result = await engine.run(graph, ["load", "generate"])
        assert "load" in result.executed and result.outputs["load"]["CLIP"].resolve() is clip
        cost = pool.footprint("ram")
        assert len(pool) == 2 and cost == clip.engine.resident_ram_bytes + assets["tokenizer"]["size"]
        pressure = PressureSignal("ram", cost)
        candidates = pool.propose_release(pressure)
        for candidate in candidates:
            pinned = pins.pin(candidate.resource_id)
            assert pinned
        released = await pool.shed(pressure)
        assert released == 0
        for candidate in candidates:
            pins.unpin(candidate.resource_id)
        refs = [weakref.ref(item) for item in (clip, clip.engine, clip.engine.backend)]
        del clip, previous, result
        released = await pool.shed(pressure)
        assert released == cost and pool.footprint("ram") == 0
        gc.collect()
        assert not any(ref() is not None for ref in refs)
        result = await engine.run(graph, ["load", "generate"])
        assert "load" in result.executed and "generate" in result.executed
        assert result.outputs["generate"]["generated_text"].resolve() == text
        print(json.dumps({"resident_ram_bytes": cost, "reload_matched": True}))
    finally:
        await pool.full_release()
        await worker.close()


if __name__ == "__main__":
    asyncio.run(main())
