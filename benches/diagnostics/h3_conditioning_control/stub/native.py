import ctypes, os
import numpy as np
CALLS = {"sample_av": 0, "got": None}
class Enc:
    def encode_buffer(self, tokens, modality_tags=None):
        data = np.load(os.environ["STUB_NATIVE"]).copy()
        if os.environ.get("STUB_PERTURB_ENCODER"): data[3, 7] = np.nextafter(data[3, 7], np.float32(1e9))
        out = (ctypes.c_float * data.size).from_buffer_copy(data.tobytes())
        return memoryview(out).cast("B").cast("f", data.shape)
class Dif:
    def sample_av(self, pos, neg, **kw):
        CALLS["sample_av"] += 1; CALLS["got"] = pos.tobytes()
        v = (ctypes.c_float * 48)(*range(48)); a = (ctypes.c_float * 12)(*range(12))
        return memoryview(v).cast("B").cast("f", (1, 2, 2, 3, 4)), memoryview(a).cast("B").cast("f", (1, 2, 2, 3))
class Frame:
    def encode_buffer(self, x): return "frame"
KINDS = {"encoder": Enc, "diffusion": Dif, "frame": Frame}
def _engine(asset, purpose, *, active=1, adapters=()):
    return KINDS[purpose]()
class NativeClip:
    def tokenize(self, prompt): return [1, 2, 3]
