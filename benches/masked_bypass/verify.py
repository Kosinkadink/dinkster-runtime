from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from q261 import ROOT, Bypass

torch.manual_seed(261)
torch.set_grad_enabled(False)
path = ROOT / "pixel.safetensors"
sd = load_file(path)
height, width = 33, 40
count = height * width
start = 17
x = torch.randn((1, start + count + 7, 3840), device="cuda", dtype=torch.bfloat16)
image = x[:, start : start + count]


def factors(name):
    return [
        sd[f"diffusion_model.layers.0.attention.{name}.lora_{s}.weight"]
        .cuda()
        .bfloat16()
        for s in "AB"
    ]


def reference(name, scale, roll=False):
    a, b = factors(name)
    if roll:
        b = b.roll(1, 0)
    mid = torch.nn.functional.linear(image, a)
    return torch.nn.functional.linear((mid * scale).bfloat16(), b)


def check(y, ref):
    assert (
        not y[:, :start].count_nonzero() and not y[:, start + count :].count_nonzero()
    )
    got = y[:, start : start + count].float()
    error = ((got - ref.float()).norm() / ref.float().norm()).item()
    print(
        "relative L2",
        error,
        "zero row max",
        got[(ref == 0).all(-1)].abs().max().item()
        if (ref == 0).all(-1).any()
        else None,
        flush=True,
    )
    assert error < 0.01 and not got[(ref == 0).all(-1)].count_nonzero()


ones = torch.ones(height, width)
bp = Bypass(None, [path])
bp.configure([ones], [1.0])
bp.rows(start, height, width)
qkv = torch.empty((*x.shape[:2], 11520), device=x.device, dtype=x.dtype).zero_()
check(bp.linear(0, x, qkv), torch.cat([reference("to_" + s, 1.0) for s in "qkv"], -1))
bp.rows(start + 8, height, width)
try:
    bp.linear(1, x, torch.zeros_like(x))
except RuntimeError as e:
    assert "invalid image span" in str(e)
    print("invalid span rejected")
else:
    raise AssertionError("invalid span accepted")
bp.close()
with TemporaryDirectory(dir=ROOT) as tmp:
    # Independent, distinguishable second delta, without another model download.
    key = "diffusion_model.layers.0.attention.to_out.0.lora_B.weight"
    other = tmp + "/other.safetensors"
    save_file({**sd, key: sd[key].roll(1, 0)}, other)
    bp = Bypass(None, [path, other])
    a = (torch.arange(count).reshape(height, width) % 5) / 4
    b = (torch.arange(count).reshape(height, width) % 7) / 8
    for frame, sa, sb in [(2, 0.5, 1.0), (0, 1.0, 0.0), (1, 0.0, 0.25)]:
        bp.configure([a, b], [1.0, -0.5], [[1.0, 0.0, 0.5], [0.0, 0.25, 1.0]], frame)
        bp.rows(start, height, width)
        ref = (
            reference("to_out.0", a.cuda().reshape(-1, 1) * sa).float()
            + reference("to_out.0", b.cuda().reshape(-1, 1) * (-0.5 * sb), True).float()
        )
        check(bp.linear(1, x, torch.zeros_like(x)), ref)
    bp.close()
print(
    "PASS: full QKV, invalid span, independent overlap, frame window 2/0/1, text/padding and 1024-row boundary"
)
