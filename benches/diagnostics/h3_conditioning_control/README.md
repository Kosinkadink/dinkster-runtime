# H3 conditioning control

Diagnostic only. Nothing here is built, imported or shipped by the runtime, and none of it
may be merged into a product branch.

The control answers one question about a native MiniMax H3 run: what does the native
sampler produce when it is given stock ComfyUI's text conditioning instead of the native
text encoder's? It replaces exactly one value, the text encoder's `encode_buffer` return,
with a recorded tensor, and stops the run unless every recorded digest holds. Graph,
seed, models, settings and every other value are as the pack has them.

- `_lane_conditioning_control.py`: the control module, byte for byte as it ran. It reads
  the tensor from `lane-h3-inject/conditioning.f32` in the worker's temporary directory
  and carries the two digests it accepts.
- `managed_catalog.py`: the wrapper's node catalog. Its last lines install the fidelity
  tap of `../h3_fidelity_tap` and then the control.
- `wrapper/` and `wrapper.sha256`: the metadata of the lane's MiniMax pack wrapper and
  the digest of every file in it.
- `build_wrapper.py NODES_CHECKOUT OUT_DIR`: rebuilds that wrapper from a dinkster-nodes
  checkout at `2ed23848762bfe1036632efa9df277b910dcc1af` and fails unless every file
  equals `wrapper.sha256`.
- `make_injection.py`: makes the injected tensor from the stock run's recorded
  conditioning: rounded to BF16 to nearest even and widened to F32, by integer arithmetic
  and by Torch's cast, which must agree bit for bit.
- `stub/`: the control against stand-in classes. Eleven cases; all but the happy path
  must be refused.

## The recorded run

No tensor is kept here. The run this control belongs to is identified by digests:

| value | sha256 |
| --- | --- |
| stock conditioning as recorded, F32 `[1, 256, 5120]`, row 0 | `83c118aad578fc105de2aa5605812dd3ce3bc7aed222404aad872c4f470b873e` |
| injected tensor, raw little-endian F32 `[256, 5120]` | `c16b7d0ddfd2658230bcddc235510f579b964b0ea404f42594c03a2e15995074` |
| native text encoder's own output in that run | `270760a2baff07f9b2c3837f6dc38c6e087bd78f906369c9b09c873cec9fd5fb` |
| output MP4 of the controlled run | `8f1bcf14a8094b411ae5f060fca8185fd447724209fe7f1f63a529269d192ea0` |

Pins of that run: dinkster-runtime `7bdc31fc80d15b55d043a5dd4395cbde899fd86c`,
dinkster-nodes `2ed23848762bfe1036632efa9df277b910dcc1af`, engine
`263054283c72abfca8e93b1cc308f67498e9a9e8`, stock ComfyUI
`3c786618c44d24ee483cc5a5ca9f943e10a8ee3a` for the recorded conditioning.

## To repeat it

1. Record the stock conditioning with the stock tap of `../h3_fidelity_tap`.
2. `make_injection.py STOCK_NPY NATIVE_NPY OUT_F32 OUT_JSON`, and check the digests
   against the table.
3. `build_wrapper.py NODES_CHECKOUT OUT_DIR`, and install OUT_DIR as the MiniMax pack.
4. Put the tensor at `lane-h3-inject/conditioning.f32` in the worker's temporary
   directory and run the same job once.

A controlled run counts only when both of the control's notes say `passed`.
