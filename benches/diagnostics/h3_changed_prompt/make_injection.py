"""CPU-only: the tensor the control injects. Stock's recorded conditioning (the F32
return of CLIP.encode_from_tokens_scheduled, row 0) rounded to BF16 with round-to-nearest-
even and widened back to F32, written as raw little-endian F32 [rows, 5120].
The rounding is done twice, by integer arithmetic on the bit patterns and by Torch's
bfloat16 cast on the CPU, and the two results must be bit-identical.
usage: make_injection.py STOCK_NPY NATIVE_NPY OUT_F32 OUT_JSON [EXPECTED_JSON]
EXPECTED_JSON is the file the control reads beside the tensor: the native encoder
output's digest, the injected digest and the shape.
"""
import hashlib, json, sys
import numpy as np
stock_path, native_path, out_path, out_json = sys.argv[1:5]
stock = np.load(stock_path)
assert stock.ndim == 3 and stock.shape[0] == 1 and stock.shape[2] == 5120
assert stock.dtype == np.float32 and np.isfinite(stock).all()
stock = np.ascontiguousarray(stock[0])
bits = stock.view(np.uint32).astype(np.uint64)
rounded = (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)
import torch
by_torch = torch.from_numpy(stock).to(torch.bfloat16).to(torch.float32).numpy()
assert rounded.tobytes() == by_torch.tobytes(), "the two BF16 roundings differ"
assert ((rounded.view(np.uint32) & 0xFFFF) == 0).all() and np.isfinite(rounded).all()
native = np.load(native_path)
assert native.shape == stock.shape and native.dtype == np.float32
def rel(a, b): return float(np.linalg.norm(a.astype(np.float64) - b) / np.linalg.norm(b.astype(np.float64)))
with open(out_path, "xb") as stream:
    stream.write(rounded.tobytes())
facts = {
    "shape": list(stock.shape), "dtype": "float32 little-endian, every value BF16-representable",
    "bytes": rounded.nbytes,
    "sha256_injected": hashlib.sha256(rounded.tobytes()).hexdigest(),
    "sha256_stock_recorded_f32": hashlib.sha256(stock.tobytes()).hexdigest(),
    "sha256_native_fid1_encoder_output": hashlib.sha256(np.ascontiguousarray(native).tobytes()).hexdigest(),
    "torch_and_integer_rounding_bit_identical": True,
    "relative_rms_injected_vs_stock_recorded": rel(rounded, stock),
    "relative_rms_injected_vs_native": rel(rounded, native),
    "values_changed_by_rounding_fraction": float((rounded != stock).mean()),
    "torch": torch.__version__, "numpy": np.__version__,
}
json.dump(facts, open(out_json, "x"), indent=1)
if len(sys.argv) > 5:
    json.dump({"encoder_sha256": facts["sha256_native_fid1_encoder_output"],
               "injected_sha256": facts["sha256_injected"], "shape": facts["shape"]},
              open(sys.argv[5], "x"), indent=1)
print(json.dumps(facts, indent=1))
