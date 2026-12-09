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

struct Copy2dParams {
    long src_b_stride;
    long src_s_stride;
    long dst_b_stride;
    long dst_s_stride;
    ulong total;
    int s_count;
    int cols;
};

// dst[b, s, :cols] = src[b, s, :cols] for row-strided [b, s] grids of BF16 rows.
kernel void dk_copy_2d_strided_bf16(device const ushort* src [[buffer(0)]],
                                    device ushort* dst [[buffer(1)]],
                                    constant Copy2dParams& p [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long c = long(i % ulong(p.cols));
        const long row = long(i / ulong(p.cols));
        const long b = row / p.s_count;
        const long s = row - b * p.s_count;
        dst[b * p.dst_b_stride + s * p.dst_s_stride + c] = src[b * p.src_b_stride + s * p.src_s_stride + c];
    }
}
