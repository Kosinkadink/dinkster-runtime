"""Check scheduled dispatch on a managed Wan 2.1 1.3B checkpoint and one CUDA device."""

import json
import math
import sys

from dinkster_runtime.patcher import DinksterBackend, managed_grant
from dinkster_runtime.wan import DinksterWanSampler


def main(path: str) -> None:
    backend = DinksterBackend(11)
    prompt = memoryview(bytearray(3 * 4096 * 4)).cast('f', (3, 4096))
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
            dict(start=500, end=1000, blocks=blocks, method='sage2++')])
        output = engine.sample(
            prompt, None, channels=16, frames=1, height=64, width=64, seed=54, steps=2,
            cfg=1, shift=3, sampler='euler', grant=grant, attention_schedule=json.dumps(schedule),
            attention_report=reports.append,
        )
        rows = json.loads(reports[0])
        assert len(rows) == 60 and all(row['reason'] is None for row in rows), rows[:3]
        assert [(row['step'], row['block']) for row in rows if row['actual'] == 'sage_int8_fp8'] == [
            (1, block) for block in blocks]
        assert all(map(math.isfinite, output.cast('B').cast('f')))
        print('Wan: 57 exact and 3 SageAttention2++ dispatches, finite latent')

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
        assert len(rows) == 60
        for row in rows:
            assert row['reason'] is None
            if row['step'] == 1:
                assert row['actual'] == ('sage_int8_fp8' if row['block'] in blocks else method), row
            else:
                assert row['requested'] == 'auto_exact'
        print(f'Wan: {method} on 27 blocks, three dense exceptions, 30 exact')

    _, baseline = run(16, None)
    rows, fallback = run(16, dict(dense='sage2++'))
    assert len(rows) == 60 and all(row['reason'] and row['actual'] != 'sage_int8_fp8' for row in rows)
    assert baseline == fallback
    try:
        run(16, dict(dense='sage2++', require=True))
    except RuntimeError as exc:
        assert 'Required sage_int8_fp8' in str(exc), exc
    else:
        raise AssertionError('Require accepted a 64-token sequence')
    assert run(16, None) == ([], baseline)
    print('Wan: Prefer matched baseline; Require rejected; next unscheduled call matched baseline')


if __name__ == '__main__':
    main(sys.argv[1])
