"""Check scheduled dispatch on a managed Wan 2.1 1.3B checkpoint and one CUDA device."""

import json
import math
import sys
from pathlib import Path

from dinkster_runtime.patcher import DinksterBackend, managed_grant
from dinkster_runtime.wan import DinksterWanSampler


def main(path: str) -> None:
    backend = DinksterBackend(11)
    prompt = memoryview(bytearray(512 * 4096 * 4)).cast('f', (512, 4096))
    sites = {(step, block, site) for step in range(2) for block in range(30)
             for site in ('self', 'text_cross')}
    with managed_grant(
        [dict(kind='wan.diffusion', path=path)], schedule=(2, 'euler'),
        latent=[1, 16, 1, 64, 64], conditioning=dict(cfg=1, positive=dict(shape=list(prompt.shape))),
    ) as grant:
        grant.assign(backend, 11 << 30)
        engine = DinksterWanSampler(path, backends=(backend,), grant=grant)
        grant.loaded(engine)
        reports = []
        blocks = [0, 5, 29]
        schedule = dict(dense='auto_exact', require=True, intervals=[
            dict(start=500, end=1000, blocks=blocks, method='ck_int8')])
        output = engine.sample(
            prompt, None, channels=16, frames=1, height=64, width=64, seed=54, steps=2,
            cfg=1, shift=3, sampler='euler', grant=grant, attention_schedule=json.dumps(schedule),
            attention_report=reports.append,
        )
        rows = json.loads(reports[0])
        assert len(rows) == len(sites) and all(row['reason'] is None for row in rows), rows[:3]
        assert {(r['step'], r['block'], r['site']) for r in rows} == sites
        assert {(r['step'], r['block'], r['site']) for r in rows if r['actual'] == 'ck_int8'} == {
            (1, block, site) for block in blocks for site in ('self', 'text_cross')}
        assert all(map(math.isfinite, output.cast('B').cast('f')))
        print('Wan: CK on both sites of the three selected blocks, finite latent')

    def run(size, plan):
        with managed_grant(
            [dict(kind='wan.diffusion', path=path)], models=[engine], schedule=(2, 'euler'),
            latent=[1, 16, 1, size, size], conditioning=dict(cfg=1, positive=dict(shape=list(prompt.shape))),
        ) as call:
            call.assign(backend, 11 << 30)
            messages = []
            out = engine.sample(
                prompt, None, channels=16, frames=1, height=size, width=size, seed=54, steps=2,
                cfg=1, shift=3, sampler='euler', grant=call,
                attention_schedule=json.dumps(plan) if plan else None, attention_report=messages.append,
            )
            assert all(map(math.isfinite, out.cast('B').cast('f')))
            return json.loads(messages[0]) if messages else [], bytes(out)

    for method, tuning in [('sol_sparse', dict(tau_milli=1300)), ('spark_sparse', dict(topk_permille=250))]:
        sparse = dict(method=method, start=500, end=1000, min_tokens=1024, dense_blocks=blocks, **tuning)
        rows, _ = run(64, dict(schedule, sparse=sparse))
        assert len(rows) == len(sites)
        assert {(r['step'], r['block'], r['site']) for r in rows} == sites
        for row in rows:
            assert row['reason'] is None
            if row['step'] == 1 and row['block'] in blocks:
                assert row['actual'] == 'ck_int8', row
            elif row['step'] == 1 and row['site'] == 'self':
                assert row['actual'] == method, row
            else:
                assert row['requested'] == 'auto_exact'
        print(f'Wan: {method} on 27 self calls, six CK calls and 87 exact')

    rows, _ = run(64, dict(dense='sage2++'))
    assert len(rows) == len(sites)
    for row in rows:
        if row['site'] == 'self':
            assert row['actual'] == 'sage_int8_fp8' and not row['reason'], row
        else:
            assert row['actual'] != 'sage_int8_fp8' and row['reason'], row
    try:
        run(64, dict(dense='sage2++', require=True))
    except RuntimeError as exc:
        assert 'Required sage_int8_fp8' in str(exc) and 'TextCross' in str(exc), exc
    else:
        raise AssertionError('Require accepted unequal SageAttention2++ query and key lengths')

    _, baseline = run(16, None)
    rows, fallback = run(16, dict(dense='sage2++'))
    assert len(rows) == len(sites) and all(row['reason'] and row['actual'] != 'sage_int8_fp8' for row in rows)
    assert baseline == fallback
    try:
        run(16, dict(dense='sage2++', require=True))
    except RuntimeError as exc:
        assert 'Required sage_int8_fp8' in str(exc), exc
    else:
        raise AssertionError('Require accepted a 64-token sequence')
    assert run(16, None) == ([], baseline)
    print('Wan: Prefer matched baseline; Require rejected; next unscheduled call matched baseline')


def compare(path: str, reference: Path) -> None:
    """Compare the six-step Euler sample against saved ComfyUI sampler latents."""
    import numpy as np

    prompt = np.load(reference / 'prompt.npy')
    backend = DinksterBackend(12)
    shape = (1, 16, 5, 60, 104)
    expected = {(step, block, site) for step in range(6) for block in range(30)
                for site in ('self', 'text_cross')}
    sampler = None
    for method in ('auto_exact', 'ck_int8'):
        for seed in range(42, 46):
            with managed_grant(
                [dict(kind='wan.diffusion', path=path)], models=[sampler] if sampler else [],
                schedule=(6, 'euler'), latent=list(shape),
                conditioning=dict(cfg=1., positive=dict(shape=list(prompt.shape), dtype='F32')),
            ) as grant:
                grant.assign(backend, 12 << 30)
                if sampler is None:
                    sampler = DinksterWanSampler(path, backends=(backend,), grant=grant)
                    grant.loaded(sampler)
                reports = []
                out = np.asarray(sampler.sample(
                    memoryview(prompt), None, channels=16, frames=5, height=60, width=104,
                    seed=seed, steps=6, cfg=1., shift=5., sampler='euler', grant=grant,
                    attention_schedule=json.dumps(dict(dense=method, require=True)),
                    attention_report=reports.append,
                ))
                rows = json.loads(reports[0])
                assert len(rows) == len(expected), len(rows)
                assert {(r['step'], r['block'], r['site']) for r in rows} == expected
                assert all(r['requested'] == method and not r['reason'] for r in rows)
                if method == 'ck_int8':
                    assert all(r['actual'] == method for r in rows)
                stock = np.load(reference / f'stock-{method}-{seed}.npy')
                assert out.shape == stock.shape == shape and np.isfinite(out).all()
                cosine = np.vdot(out, stock) / (np.linalg.norm(out) * np.linalg.norm(stock))
                print(method, seed, len(rows), 'calls, cosine', cosine,
                      'RMSE', np.sqrt(np.mean((out - stock) ** 2)))


if __name__ == '__main__':
    if len(sys.argv) == 3:
        compare(sys.argv[1], Path(sys.argv[2]))
    else:
        main(sys.argv[1])
