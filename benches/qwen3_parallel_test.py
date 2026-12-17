"""Exercise the ordinary decoder with a Qwen3-0.6B checkpoint on two CUDA devices."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from dinkster_runtime import DinksterBackend, DinksterLlmEngine


def main(checkpoint: Path) -> None:
    first = DinksterBackend(4, 0)
    second = DinksterBackend(3, 1)
    pair = (second, first)
    for devices, mode in ((pair, "invalid"), (pair, None), (first, "tp"), ((first, first), "pp")):
        try:
            DinksterLlmEngine(devices, checkpoint, mode=mode)
        except RuntimeError:
            continue
        raise AssertionError(f"Accepted invalid placement: {devices}, {mode}")

    prompt = [1, 7, 90, 234]
    baseline = DinksterLlmEngine(first, checkpoint)
    expected, _ = baseline.generate(prompt, max_new_tokens=4)
    baseline.close()
    for mode in ("tp", "pp"):
        engine = DinksterLlmEngine(pair, checkpoint, mode=mode)
        try:
            try:
                engine.generate(prompt, max_new_tokens=4, min_p=1.1)
            except RuntimeError as error:
                assert "probabilities" in str(error)
            else:
                raise AssertionError(f"{mode} ignored min_p")
            actual, _ = engine.generate(prompt, max_new_tokens=4)
            assert actual == expected, (mode, actual, expected)
            pools = [be.pool_residency() for be in pair]
            assert pools[0]["device_uuid"] != pools[1]["device_uuid"]
            assert all(pool["weights_bytes"] > 0 for pool in pools)
            assert pools[0]["host_bytes"] == pools[1]["host_bytes"] == engine.resident_ram_bytes
            print(mode, actual, pools)
        finally:
            engine.close()
        assert all(be.pool_residency()["weights_bytes"] == 0 for be in pair)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
