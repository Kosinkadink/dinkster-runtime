// Elementwise kernels: casts, residual adds and activations. Grid-stride over `n` elements.

struct PwParams {
    ulong n;
};

#define DK_CAST_KERNEL(NAME, TIN, TOUT, CONV)                                                \
    kernel void NAME(device const TIN* src [[buffer(0)]],                                   \
                     device TOUT* dst [[buffer(1)]],                                        \
                     constant PwParams& p [[buffer(2)]],                                    \
                     uint gid [[thread_position_in_grid]],                                  \
                     uint gsz [[threads_per_grid]]) {                                       \
        for (ulong i = gid; i < p.n; i += gsz) {                                            \
            dst[i] = CONV(src[i]);                                                          \
        }                                                                                   \
    }

inline ushort f16_to_bf16(ushort h) { return f_to_bf16(f16_to_f(h)); }

DK_CAST_KERNEL(dk_cast_f32_to_bf16, float, ushort, f_to_bf16)
DK_CAST_KERNEL(dk_cast_bf16_to_f32, ushort, float, bf16_to_f)
DK_CAST_KERNEL(dk_cast_f32_to_f16, float, ushort, f_to_f16)
DK_CAST_KERNEL(dk_cast_f16_to_f32, ushort, float, f16_to_f)
DK_CAST_KERNEL(dk_cast_f16_to_bf16, ushort, ushort, f16_to_bf16)
