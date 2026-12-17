"""Compare split guidance with separate predictions on Wan 2.1 T2V 1.3B and Flux.1-dev."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from dinkster_runtime import DinksterBackend, DinksterMultiGpuFluxEngine, DinksterMultiGpuWanEngine


def main(wan: Path, flux: Path) -> None:
    torch.manual_seed(42)
    pair = (DinksterBackend(32, 1), DinksterBackend(28, 0))
    for cls, path, shape, timestep in (
        (DinksterMultiGpuWanEngine, wan, (1, 16, 3, 16, 16), 500.0),
        (DinksterMultiGpuFluxEngine, flux, (1, 16, 24, 24), 0.5),
    ):
        try:
            cls(path, backends=(pair[0], pair[0]))
        except RuntimeError as error:
            assert "distinct GPUs" in str(error)
        else:
            raise AssertionError("Accepted a duplicate device")
        engine = cls(path, backends=pair)
        try:
            assert engine.backends == pair
            x = torch.randn(shape)
            pos, neg = torch.randn(2, 1, 32, 4096)
            y = torch.randn(1, 768)
            args = {"pos_y": y} if cls is DinksterMultiGpuFluxEngine else {}
            # Auto selects sequence splitting on Flux without a negative prompt.
            positive = engine.forward(x, timestep, pos, cfg_scale=1.0, mode="guidance", **args)
            negative = engine.forward(x, timestep, neg, cfg_scale=1.0, mode="guidance", **args)
            assert not torch.equal(positive, negative)
            if args:
                auto = engine.forward(x, timestep, pos, **args)
                sequence = engine.forward(x, timestep, pos, mode="sequence", **args)
                torch.testing.assert_close(auto, sequence)
                print("Flux sequence cosine", torch.cosine_similarity(positive.flatten(), sequence.flatten(), dim=0).item())
                args["neg_y"] = y
            split = engine.forward(x, timestep, pos, neg_context=neg, cfg_scale=2.0, mode="guidance", **args)
            expected = negative + 2 * (positive - negative)
            torch.testing.assert_close(split, expected)
            pools = [be.pool_residency() for be in pair]
            assert pools[0]["device_uuid"] != pools[1]["device_uuid"]
            assert all(pool["weights_bytes"] > 0 for pool in pools)
            print(cls.__name__, (split - expected).abs().max().item(), [p["weights_bytes"] for p in pools])
        finally:
            engine.close()
        assert all(be.pool_residency()["weights_bytes"] == 0 for be in pair)
        single = cls(path, backends=pair[:1])
        try:
            serial = single.forward(x, timestep, pos, neg_context=neg, cfg_scale=2.0, **args)
            torch.testing.assert_close(serial, expected)
            assert pair[1].pool_residency()["weights_bytes"] == 0
        finally:
            single.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
