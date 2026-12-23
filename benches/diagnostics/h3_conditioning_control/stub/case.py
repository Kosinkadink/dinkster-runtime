"""One case of the control's stub test, in its own process. usage: case.py CASE INJECT_F32"""
import ctypes, hashlib, json, os, shutil, sys, tempfile
sys.path.insert(0, os.environ["STUB_PACK_PARENT"])
case, inject = sys.argv[1], sys.argv[2]
tmp = tempfile.mkdtemp(prefix="ctl-stub-"); tempfile.tempdir = tmp
os.makedirs(tmp + "/lane-h3-inject")
if case != "missing_file":
    shutil.copy(inject, tmp + "/lane-h3-inject/conditioning.f32")
if case == "wrong_file":
    with open(tmp + "/lane-h3-inject/conditioning.f32", "r+b") as s: s.seek(1000); b = s.read(1); s.seek(1000); s.write(bytes([b[0] ^ 1]))
if case == "truncated_file":
    with open(tmp + "/lane-h3-inject/conditioning.f32", "r+b") as s: s.truncate(5242876)
if case == "encoder_differs": os.environ["STUB_PERTURB_ENCODER"] = "1"
from fakepack import native, _lane_fidelity_tap as tap, _lane_conditioning_control as control
tap.install(); control.install(); tap.install(); control.install()
expected = open(inject, "rb").read()
out = {"case": case, "refused": None, "sample_av_calls": None}
def run():
    clip = native.NativeClip(); t = clip.tokenize("x")
    if case == "no_encoder":
        raw = (ctypes.c_float * (256 * 5120)).from_buffer_copy(expected)
        c = memoryview(raw).cast("B").cast("f", (256, 5120))
    else:
        c = native._engine(None, "encoder").encode_buffer(t)
        out["returned_is_injected"] = c.tobytes() == expected
    if case == "changed_between":
        raw = (ctypes.c_float * (256 * 5120)).from_buffer_copy(c.tobytes()); raw[12345] = raw[12345] + 1.0
        c = memoryview(raw).cast("B").cast("f", (256, 5120))
    neg = c if case == "negative_given" else None
    kw = {"positive_tags": b"\x01" * 256} if case == "tags_given" else {}
    engine = native._engine(None, "diffusion", active=1)
    o = engine.sample_av(c, neg, frames=2, seed=5, sampler="x", **kw)
    if case == "second_sample": native._engine(None, "diffusion").sample_av(c, None, frames=2, seed=5, sampler="x")
    if case == "second_encode": native._engine(None, "encoder").encode_buffer(t)
try:
    run()
except control.ControlRefused as error:
    out["refused"] = str(error)
except FileNotFoundError as error:
    out["refused"] = "FileNotFoundError"
out["sample_av_calls"] = native.CALLS["sample_av"]
out["sampler_got_injected"] = native.CALLS["got"] == expected if native.CALLS["got"] is not None else None
names = sorted(os.listdir(tmp + "/lane-h3-tap")) if os.path.isdir(tmp + "/lane-h3-tap") else []
out["files"] = names
notes = {n[:-5]: json.load(open(f"{tmp}/lane-h3-tap/{n}")) for n in names if n.startswith("control_")}
out["notes"] = {k: {"passed": v.get("passed"), "refused": v.get("refused")} for k, v in notes.items()}
if "conditioning-0.npy" in names:
    import numpy as np
    saved = np.load(tmp + "/lane-h3-tap/conditioning-0.npy")
    out["tap_saved_encoder_own_sha256"] = hashlib.sha256(saved.tobytes()).hexdigest()
out["frame_engine_untouched"] = native._engine(None, "frame").encode_buffer(1) == "frame"
print(json.dumps(out))
shutil.rmtree(tmp)
