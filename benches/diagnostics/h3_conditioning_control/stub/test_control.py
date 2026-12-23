"""Stub test of the conditioning control. No model, no device.

usage: test_control.py INJECTED_F32 ENCODER_OUTPUT_NPY

INJECTED_F32 is the tensor the control injects and ENCODER_OUTPUT_NPY the native text
encoder's own output of the recorded run; their digests are the two the control module
expects. Neither file is kept in the repository.

The control and the fidelity tap are copied beside a stand-in `native` module and each
case runs in its own process. The happy path injects and samples once; every other case
must be refused before the inner sample_av runs, or, for a second call, before it runs
again.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
inject, native = sys.argv[1], sys.argv[2]
expect = {"happy": (None, 1), "encoder_differs": ("differs from the recorded run", 0), "wrong_file": ("not the expected one", 0),
          "truncated_file": ("not the expected one", 0), "missing_file": ("FileNotFoundError", 0),
          "changed_between": ("not the injected tensor", 0), "no_encoder": ("not replaced exactly once", 0),
          "negative_given": ("beside the text rows", 0), "tags_given": ("beside the text rows", 0),
          "second_sample": ("sampling ran more than once", 1), "second_encode": ("encoder ran more than once", 1)}
results = {}
with tempfile.TemporaryDirectory() as parent:
    pack = os.path.join(parent, "fakepack")
    os.mkdir(pack)
    open(os.path.join(pack, "__init__.py"), "w").close()
    shutil.copyfile(os.path.join(here, "native.py"), os.path.join(pack, "native.py"))
    shutil.copyfile(os.path.join(here, "..", "_lane_conditioning_control.py"), os.path.join(pack, "_lane_conditioning_control.py"))
    shutil.copyfile(os.path.join(here, "..", "..", "h3_fidelity_tap", "_lane_fidelity_tap.py"), os.path.join(pack, "_lane_fidelity_tap.py"))
    env = {**os.environ, "STUB_NATIVE": native, "STUB_PACK_PARENT": parent, "CUDA_VISIBLE_DEVICES": "-1"}
    for case, (reason, calls) in expect.items():
        p = subprocess.run([sys.executable, "-B", os.path.join(here, "case.py"), case, inject], env=env, capture_output=True, text=True)
        assert p.returncode == 0, (case, p.stderr[-600:])
        r = json.loads(p.stdout.strip().splitlines()[-1]); results[case] = r
        assert r["sample_av_calls"] == calls, (case, r)
        assert r["frame_engine_untouched"], case
        if reason is None:
            assert r["refused"] is None and r["returned_is_injected"] and r["sampler_got_injected"], r
            assert r["notes"] == {"control_encoder-0": {"passed": True, "refused": None}, "control_sample_av-0": {"passed": True, "refused": None}}, r
            assert r["tap_saved_encoder_own_sha256"] == "270760a2baff07f9b2c3837f6dc38c6e087bd78f906369c9b09c873cec9fd5fb", r
            assert not [n for n in r["files"] if n.startswith("error")], r
        else:
            assert r["refused"] and reason in r["refused"], (case, r)
            if reason != "FileNotFoundError":
                assert any(v["passed"] is False for v in r["notes"].values()), (case, r)
print("control stub test ok:", len(results), "cases")
