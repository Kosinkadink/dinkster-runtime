"""Compare in-process text and denoising buffers with the torch bridge."""

import os
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def main() -> None:
    models = Path(os.environ.get("DK_MODELS_DIR", "/home/kosin/Dinkster/Models"))
    diffusion = models / "diffusion_models"
    # Restoring all of sys.modules would unload ctypes while the engine still owns its pointers.
    sys.modules["torch"] = sys.modules["numpy"] = None
    try:
        import dinkster_runtime as dr

        backend = dr.DinksterBackend(36)
        encoder = dr.DinksterQwen3VlEncoder(
            backend, models / "text_encoders/research-data3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        )
        tokens = [1, 7, 90, 234, 13, 42, 99]
        hidden = encoder.encode_buffer(tokens)
        # Force operation paging so AWQ input scales cannot rely on a resident block.
        backend.resize_budget(backend.pool_residency()["shared_context_bytes"] + (400 << 20))
        assert encoder.encode_buffer(tokens) == hidden
        backend.resize_budget(36 << 30)
        encoder.close()
        h3 = dr.DinksterH3Engine(backend, diffusion / "research-data3/minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        ltx = dr.DinksterLtx2Engine(backend, diffusion / "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors")
        for process in (h3.refine_text_buffer, ltx.preprocess_text_buffer):
            for invalid in (hidden.cast("B"), hidden[::2], hidden.cast("B").cast("f", (5120, 7))):
                try:
                    process(invalid)
                except ValueError:
                    continue
                raise AssertionError(f"Accepted invalid text features: {invalid.shape}")

        refined = h3.refine_text_buffer(hidden)
        context = array("f", ((i % 113 - 55) / 64 for i in range(7 * 6144)))
        rows = memoryview(context).cast("B").cast("f", (7, 6144))
        video, audio = ltx.preprocess_text_buffer(rows.toreadonly())
        assert refined.shape == (7, 5376)
        assert video.shape == (1024, 4096) and audio.shape == (1024, 2048)

        vx = memoryview(array("f", ((i % 31 - 15) / 16 for i in range(24 * 3 * 8 * 12))))
        vx = vx.cast("B").cast("f", (1, 24, 3, 8, 12))
        ax = memoryview(array("f", ((i % 19 - 9) / 8 for i in range(64 * 15))))
        ax = ax.cast("B").cast("f", (1, 32, 2, 15))
        for v, a, ctx, tags in (
            (vx.cast("B").cast("i", vx.shape), ax, refined, None),
            (vx, ax.cast("B").cast("f", (1, 64, 1, 15)), refined, None),
            (vx, ax, refined[::2], None),
            (vx, ax, refined, [1] * 6),
        ):
            try:
                h3.forward_velocity_buffer(v, a, ctx, 0.75, token_tags=tags)
            except ValueError:
                continue
            raise AssertionError("Accepted invalid denoising input")

        velocities = h3.forward_velocity_buffer(vx, ax.toreadonly(), refined, 0.75)
        changed = memoryview(bytearray(refined)).cast("H", refined.shape)
        changed[3, 33] = 0x4200  # BF16 32.0
        edited = h3.forward_velocity_buffer(vx, ax, changed.toreadonly(), 0.75)
        assert edited[0] != velocities[0]
        silent, no_audio = h3.forward_velocity_buffer(vx, None, refined, 0.75)
        assert no_audio is None
        h3.park_to_host()
        held = backend.host_ram_pool_stats()["held_host_bytes"]
        assert backend.release_host_ram(held) == held > 0
        assert h3.forward_velocity_buffer(vx, ax, refined, 0.75) == velocities
        h3.close()

        unpruned = dr.DinksterH3Engine(backend, diffusion / "research-data3/minimax_h3_fl2va_int8_convrot.safetensors")
        unpruned.prehoist_sigmas([0.75, 0.65])
        original = unpruned.forward_velocity_buffer(vx, ax, refined, 0.75)
        unpruned.park_to_host()
        held = backend.host_ram_pool_stats()["held_host_bytes"]
        unpruned.prehoist_sigmas([0.75])
        assert backend.host_ram_pool_stats()["held_host_bytes"] < held
        evicted = backend.host_ram_pool_stats()["tier2_evicted_bytes"]
        assert backend.release_host_ram(1) > 0
        assert backend.host_ram_pool_stats()["tier2_evicted_bytes"] == evicted
        backend.release_host_ram(held)
        assert backend.host_ram_pool_stats()["held_host_bytes"] == 0
        assert unpruned.forward_velocity_buffer(vx, ax, refined, 0.75) == original
        unpruned.close()

        lv = memoryview(array("f", ((i % 17 - 8) / 8 for i in range(128 * 2 * 8 * 12))))
        lv = lv.cast("B").cast("f", (1, 128, 2, 8, 12))
        la = memoryview(array("f", ((i % 23 - 11) / 16 for i in range(128 * 15))))
        la = la.cast("B").cast("f", (1, 8, 15, 16))
        try:
            ltx.forward_velocity_buffer(lv, la, (video, audio[:-1]), 0.8, 0.6, 24)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted different video and audio context lengths")
        ltx_av = ltx.forward_velocity_buffer(lv, la, (video, audio), 0.8, 0.6, 24)
        ltx_video, no_audio = ltx.forward_velocity_buffer(lv, None, (video, audio), 0.8, 0.6, 24)
        assert no_audio is None
        ltx.park_to_host()
        one_step = backend.host_ram_pool_stats()["held_host_bytes"]
        ltx.prehoist_sigmas([0.8, 0.7, 0.7, 0.5])
        assert backend.host_ram_pool_stats()["held_host_bytes"] > one_step
        ltx.prehoist_sigmas([0.7])
        assert backend.host_ram_pool_stats()["held_host_bytes"] == one_step
        evicted = backend.host_ram_pool_stats()["tier2_evicted_bytes"]
        assert backend.release_host_ram(1) > 0
        assert backend.host_ram_pool_stats()["tier2_evicted_bytes"] == evicted
        backend.release_host_ram(one_step)
        assert backend.host_ram_pool_stats()["held_host_bytes"] == 0
        assert ltx.forward_velocity_buffer(lv, la, (video, audio), 0.8, 0.6, 24) == ltx_av
    finally:
        del sys.modules["torch"], sys.modules["numpy"]

    import torch

    def tensor(view, dtype=torch.float32):
        return torch.frombuffer(view, dtype=dtype).reshape(view.shape)

    combined = torch.cat([tensor(view, torch.bfloat16) for view in (video, audio)], dim=1)
    expected = ltx.forward_velocity(tensor(lv), tensor(la), combined, 0.8, 0.6, 24, {})
    for actual, reference in zip(ltx_av, expected, strict=True):
        assert reference.isfinite().all() and reference.count_nonzero()
        assert torch.equal(tensor(actual), reference)
    expected = ltx.forward_velocity(tensor(lv), None, combined, 0.8, 0.6, 24, {})
    ltx.close()
    assert torch.equal(tensor(ltx_video), expected)

    for ctx, sound, outputs in ((refined, ax, velocities), (changed, ax, edited), (refined, None, [silent])):
        expected = h3.forward_velocity(
            tensor(vx), tensor(sound) if sound is not None else None, tensor(ctx, torch.bfloat16),
            0.75, 0, None, None, None, {},
        )
        for actual, reference in zip(outputs, expected, strict=True):
            assert reference.isfinite().all() and reference.count_nonzero()
            assert torch.equal(tensor(actual), reference)
    h3.close()
    assert torch.equal(tensor(silent), expected[0])

    for process, features, outputs in (
        (h3.refine_text, hidden, [refined]),
        (ltx.preprocess_text, rows, [video, audio]),
    ):
        x = torch.frombuffer(features, dtype=torch.float32).reshape(features.shape)
        expected = torch.cat([torch.frombuffer(y, dtype=torch.bfloat16).reshape(y.shape) for y in outputs], dim=1)
        assert expected.isfinite().all() and expected.count_nonzero()
        batch = process(torch.stack([x, -x]))
        assert batch.shape == (2, *expected.shape)
        assert torch.equal(batch[0], expected) and not torch.equal(batch[0], batch[1])
        batch.zero_()
        assert torch.equal(process(x)[0], expected)


if __name__ == "__main__":
    main()
