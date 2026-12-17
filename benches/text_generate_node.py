"""Run the first-party TextGenerate node with raw Qwen3 prompts and no torch.

Install dinkster-llm and dinkster-runtime[text]. Pass a Qwen3 model directory.
"""

import argparse
import asyncio
import importlib.util
import json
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

    from dinkster_protocol import Invocation
    from dinkster_schema import elaborate
    from dinkster_workers.host import load_pack
    from dinkster_workers.manifest import load_manifest
    from dinkster_runtime import DinksterBackend
    from dinkster_runtime.qwen3 import Qwen3TextEncoder

    path = distribution("dinkster-llm").locate_file("dinkster_llm/dinkster-pack.toml")
    worker, registry, _, _ = load_pack(load_manifest(path), import_from_pack_root=True)
    schema = worker.schemas["dinkster.llm.text_generate"]
    backend = DinksterBackend()
    clip = Qwen3TextEncoder(backend, args.model)
    await worker.start()
    try:
        resident = registry.wrap("CLIP", clip)
        for i, prompt in enumerate(args.prompts):
            inputs = {
                "clip": resident,
                "prompt": registry.wrap("STRING", prompt),
                "max_length": registry.wrap("INT", 12),
                "use_default_template": registry.wrap("BOOLEAN", False),
            }
            mode = "on" if args.sample else "off"
            effective = elaborate(schema, inputs, slot_variants={"sampling_mode": mode})
            # Direct worker invocation bypasses graph input binding.
            options = {}
            for spec in effective.inputs:
                if spec.id.startswith("sampling_mode."):
                    inputs[spec.id] = registry.wrap(spec.type.types[0], spec.default)
                    options[spec.id.removeprefix("sampling_mode.")] = spec.default
            result = await worker.invoke(Invocation(str(i), "generate", schema.node_type, inputs, effective))
            if result.error:
                raise RuntimeError(result.error.message)
            text = result.outputs["generated_text"].resolve()
            assert result.outputs["thinking"].resolve() == ""
            ids, _ = clip.engine.generate(
                clip.tokenizer.encode(prompt).ids, max_new_tokens=12, do_sample=args.sample, **options
            )
            stop = next((i for i, token in enumerate(ids) if token in clip.stop_ids), len(ids))
            assert text == clip.decode(ids[:stop]).strip()
            print(json.dumps({"prompt": prompt, "tokens": ids[:stop], "text": text}))
    finally:
        await worker.close()
        clip.close()
        backend.close()


if __name__ == "__main__":
    asyncio.run(main())
