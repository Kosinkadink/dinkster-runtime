// Shared High-Throughput Tensor Core & Fused Epilogue Primitives (`implicit_conv.cu`):
// 1. Double-buffered `cp.async` Tensor Core `mma.m16n8k16.row.col.f32.bf16.bf16.f32`
//    Implicit-GEMM `NHWC` 2D Convolution & Causal `NTHWC` 3D Convolution (zero `im2col` HBM traffic,
//    zero inner-loop divisions, fused `+ bias_f32` + `+ resid_scale * resid_bf16`).
// 2. 4-warp (`128`-thread) Fused In-Place `Q + K` Per-Head RMSNorm + `2x2` Interleaved RoPE
//    (eliminating `q_rot_buf`/`k_rot_buf` HBM round-trips in `NextDiT` & `Flux` SingleStream).
// 3. 4-warp (`128`-thread) Fused Dual-Stream (`txt + img -> joint_q, joint_k, joint_v`) Per-Head
//    `QK` RMSNorm + `2x2` RoPE + Vectorized `V` Scatter (`1` kernel launch instead of `6` in `Flux`/`Chroma`).
// 4. Vectorized `uint4` (`8 x bf16`) Fused `LayerNorm + BFSC->BSFC + Temporal PE` and
//    Fused `BSFC->BFSC + Residual Add` for `AnimateDiff`.

#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum_ic(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ void cp_async_cg_pred16_ic(
    void* smem_ptr,
    const void* glob_ptr,
    const void* fallback_aligned_ptr,
    bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const void* safe_src = pred ? glob_ptr : fallback_aligned_ptr;
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_u32), "l"(safe_src), "r"(src_bytes)
    );
#else
    (void)fallback_aligned_ptr;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    if (pred) {
        z = *reinterpret_cast<const uint4*>(glob_ptr);
    }
    *reinterpret_cast<uint4*>(smem_ptr) = z;
#endif
}

__device__ __forceinline__ void cp_async_commit_ic() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_ic() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// ============================================================================
// 1. Tensor Core Implicit-GEMM 2D (`NHWC`) & Causal 3D (`NTHWC`) Convolution
// ============================================================================

template <int BM, int BN, int BK, int THREADS, bool IS_2D>
__global__ void __launch_bounds__(THREADS) implicit_gemm_conv_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,      // [B, T_x, H_in, W_in, C_in]
    int t_x,
    const __nv_bfloat16* __restrict__ cache_bf16,  // [B, T_cache, H_in, W_in, C_in] or null
    int t_cache,
    int t_pad_zeros,
    const __nv_bfloat16* __restrict__ w_bf16,      // [C_out, kt * kh * kw * C_in]
    const float* __restrict__ bias_f32,            // [C_out] or null
    const __nv_bfloat16* __restrict__ resid_bf16,  // [M_total, C_out] or null (may alias out_bf16)
    float resid_scale,
    __nv_bfloat16* __restrict__ out_bf16,          // [M_total, C_out]
    int64_t m_total,
    int h_in,
    int w_in,
    int c_in,
    int c_out,
    int t_out,
    int h_out,
    int w_out,
    int kt,
    int kh,
    int kw,
    int st,
    int sh,
    int sw,
    int pad_h_top,
    int pad_w_left,
    int up_shift,   // 1 when `h_in x w_in` is the nearest 2x upsampling of the stored rows and columns, else 0
    int64_t m_lo,   // the launch computes outputs `m_lo` to `m_total` of the problem, in the blocks
                    // that hold them when it computes them all, and writes them from `out_bf16[0]` on
    int64_t x_skip  // elements of the problem's input that lie before `x_bf16[0]` (2D only)
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SMEM_STRIDE = BK + 8;
    constexpr int VEC_PER_ROW = BK / 8;                   // 4 for BK=32, 2 for BK=16
    constexpr int ROWS_PER_WAVE = THREADS / VEC_PER_ROW;  // 64 for T=256/BK=32, 32 for T=128/BK=32
    constexpr int A_LOADS = BM / ROWS_PER_WAVE;           // 1, 2, or 4
    constexpr int B_LOADS = BN / ROWS_PER_WAVE;           // 1 or 2
    constexpr int N_WARPS = BN / 32;                      // 2 for BN=64, 4 for BN=128
    constexpr int M_WARPS = (THREADS / 32) / N_WARPS;     // 2
    constexpr int WARP_M_SPAN = BM / M_WARPS;             // 32 for BM=64, 64 for BM=128
    constexpr int M_TILES = WARP_M_SPAN / 16;             // 2 for BM=64, 4 for BM=128
    constexpr int N_TILES = 4;                            // 32 / 8 = 4
    constexpr int K_SUBS = BK / 16;                       // 2 for BK=32, 1 for BK=16

    __shared__ __align__(16) __nv_bfloat16 smem_A[2][BM][SMEM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smem_B[2][BN][SMEM_STRIDE];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / N_WARPS) * WARP_M_SPAN;
    const int warp_n = (warp_id % N_WARPS) * 32;

    const int64_t m_cta = (m_lo / BM + static_cast<int64_t>(blockIdx.y)) * BM;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.x) * BN;

    const int row_in_wave = tid / VEC_PER_ROW;
    const int vec_col = (tid % VEC_PER_ROW) * 8;

    // Precompute output coordinates for this thread's A-loader rows ONCE!
    int a_b[A_LOADS];
    int a_ot[A_LOADS];
    int a_ih_base[A_LOADS];
    int a_iw_base[A_LOADS];
    bool a_m_valid[A_LOADS];

    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) {
        int ar = row_in_wave + i * ROWS_PER_WAVE;
        int64_t gm = m_cta + ar;
        if (gm >= m_lo && gm < m_total) {
            a_m_valid[i] = true;
            int ow = static_cast<int>(gm % w_out);
            int64_t r1 = gm / w_out;
            int oh = static_cast<int>(r1 % h_out);
            int64_t r2 = r1 / h_out;
            if constexpr (IS_2D) {
                a_ot[i] = 0;
                a_b[i] = static_cast<int>(r2);
            } else {
                a_ot[i] = static_cast<int>(r2 % t_out);
                a_b[i] = static_cast<int>(r2 / t_out);
            }
            a_ih_base[i] = oh * sh - pad_h_top;
            a_iw_base[i] = ow * sw - pad_w_left;
        } else {
            a_m_valid[i] = false;
            a_b[i] = 0;
            a_ot[i] = 0;
            a_ih_base[i] = -100000;
            a_iw_base[i] = -100000;
        }
    }

    const int k_vol = (IS_2D ? 1 : kt) * kh * kw;
    const int64_t k_total = static_cast<int64_t>(k_vol) * c_in;
    const __nv_bfloat16* b_row_ptr[B_LOADS];
    bool b_n_valid[B_LOADS];
    #pragma unroll
    for (int j = 0; j < B_LOADS; ++j) {
        int br = row_in_wave + j * ROWS_PER_WAVE;
        int64_t gn = n_cta + br;
        b_n_valid[j] = (gn < c_out);
        b_row_ptr[j] = b_n_valid[j] ? (w_bf16 + gn * k_total) : w_bf16;
    }

    const int w_stored = w_in >> up_shift;
    const int64_t hw_c = static_cast<int64_t>(h_in >> up_shift) * w_stored * c_in;
    const void* fallback_ptr = reinterpret_cast<const void*>(x_bf16);

    const __nv_bfloat16* tap_a_ptr[A_LOADS];
    bool tap_a_valid[A_LOADS];

    auto update_tap_pointers = [&](int kti, int khi, int kwi) {
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            if (!a_m_valid[i]) {
                tap_a_valid[i] = false;
                tap_a_ptr[i] = x_bf16;
                continue;
            }
            int ih = a_ih_base[i] + khi;
            int iw = a_iw_base[i] + kwi;
            if (static_cast<unsigned>(ih) >= static_cast<unsigned>(h_in) ||
                static_cast<unsigned>(iw) >= static_cast<unsigned>(w_in)) {
                tap_a_valid[i] = false;
                tap_a_ptr[i] = x_bf16;
                continue;
            }
            int64_t spatial_off = (static_cast<int64_t>(ih >> up_shift) * w_stored + (iw >> up_shift)) * c_in;
            if constexpr (IS_2D) {
                tap_a_valid[i] = true;
                tap_a_ptr[i] = x_bf16 + (static_cast<int64_t>(a_b[i]) * hw_c + spatial_off - x_skip);
            } else {
                int it_virt = a_ot[i] * st + kti;
                if (it_virt < t_pad_zeros) {
                    tap_a_valid[i] = false;
                    tap_a_ptr[i] = x_bf16;
                } else {
                    int it_after = it_virt - t_pad_zeros;
                    if (it_after < t_cache && cache_bf16 != nullptr) {
                        tap_a_valid[i] = true;
                        tap_a_ptr[i] = cache_bf16 + (static_cast<int64_t>(a_b[i]) * t_cache + it_after) * hw_c + spatial_off;
                    } else {
                        int it_x = it_after - t_cache;
                        if (static_cast<unsigned>(it_x) < static_cast<unsigned>(t_x)) {
                            tap_a_valid[i] = true;
                            tap_a_ptr[i] = x_bf16 + (static_cast<int64_t>(a_b[i]) * t_x + it_x) * hw_c + spatial_off;
                        } else {
                            tap_a_valid[i] = false;
                            tap_a_ptr[i] = x_bf16;
                        }
                    }
                }
            }
        }
    };

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    // Temporal taps before `kt_lo` read only the zero frames ahead of the input at every
    // output frame and add nothing, so the sum starts at `kt_lo`.
    const int kt_lo = IS_2D ? 0 : max(0, min(kt - 1, t_pad_zeros - (t_out - 1) * st));
    const int tap_lo = kt_lo * kh * kw;
    const int c_steps = c_in / BK;
    const int total_steps = (k_vol - tap_lo) * c_steps;
    int cur_kti = kt_lo, cur_khi = 0, cur_kwi = 0;
    int cur_tap = tap_lo;
    int cur_ci = 0;

    update_tap_pointers(kt_lo, 0, 0);

    auto issue_stage_loads = [&](int stage, int tap_idx, int ci_off) {
        int64_t w_col_off = static_cast<int64_t>(tap_idx) * c_in + ci_off + vec_col;
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            int ar = row_in_wave + i * ROWS_PER_WAVE;
            cp_async_cg_pred16_ic(
                &smem_A[stage][ar][vec_col],
                tap_a_ptr[i] + ci_off + vec_col,
                fallback_ptr,
                tap_a_valid[i]
            );
        }
        #pragma unroll
        for (int j = 0; j < B_LOADS; ++j) {
            int br = row_in_wave + j * ROWS_PER_WAVE;
            cp_async_cg_pred16_ic(
                &smem_B[stage][br][vec_col],
                b_row_ptr[j] + w_col_off,
                fallback_ptr,
                b_n_valid[j]
            );
        }
        cp_async_commit_ic();
    };

    // Prefetch step 0 into stage 0
    issue_stage_loads(0, tap_lo, 0);

    const int t0 = lane & 3;
    const int t1 = lane >> 2;

    for (int step = 0; step < total_steps; ++step) {
        const int cur_stage = step & 1;
        const int next_stage = cur_stage ^ 1;

        if (step + 1 < total_steps) {
            cur_ci += BK;
            if (cur_ci == c_in) {
                cur_ci = 0;
                ++cur_tap;
                ++cur_kwi;
                if (cur_kwi == kw) {
                    cur_kwi = 0;
                    ++cur_khi;
                    if (!IS_2D && cur_khi == kh) {
                        cur_khi = 0;
                        ++cur_kti;
                    }
                }
                update_tap_pointers(cur_kti, cur_khi, cur_kwi);
            }
            issue_stage_loads(next_stage, cur_tap, cur_ci);
            cp_async_wait_ic<1>();
        } else {
            cp_async_wait_ic<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < K_SUBS; ++sub) {
            const int kb_off = sub * 16;
            uint32_t a_frag[M_TILES][4];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int ar = warp_m + mi * 16;
                const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][ar + t1][kb_off]);
                const uint32_t* r1 = reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][ar + 8 + t1][kb_off]);
                a_frag[mi][0] = r0[t0];
                a_frag[mi][1] = r1[t0];
                a_frag[mi][2] = r0[4 + t0];
                a_frag[mi][3] = r1[4 + t0];
            }
            uint32_t b_frag[N_TILES][2];
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int br = warp_n + ni * 8;
                const uint32_t* rb = reinterpret_cast<const uint32_t*>(&smem_B[cur_stage][br + t1][kb_off]);
                b_frag[ni][0] = rb[t0];
                b_frag[ni][1] = rb[4 + t0];
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b_frag[ni][0]), "r"(b_frag[ni][1])
                    );
                }
            }
        }
        __syncthreads();
    }

    // Fused bias + scaled residual epilogue. An even c_out stores two outputs at a time; an
    // odd one starts every other output row on an odd element, where a two-element store
    // would be misaligned, so it stores them one at a time.
    const bool pairs = (c_out & 1) == 0;
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    const bool has_resid = (resid_bf16 != nullptr && resid_scale != 0.0f);

    float bias_pair[N_TILES][2];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int64_t gn0 = n_cta + warp_n + ni * 8 + c0;
        bias_pair[ni][0] = (bias_f32 != nullptr && gn0 < c_out) ? bias_f32[gn0] : 0.0f;
        bias_pair[ni][1] = (bias_f32 != nullptr && (gn0 + 1) < c_out) ? bias_f32[gn0 + 1] : 0.0f;
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int64_t gm0 = m_cta + warp_m + mi * 16 + r0;
        int64_t gm1 = m_cta + warp_m + mi * 16 + r1;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int64_t gn0 = n_cta + warp_n + ni * 8 + c0;
            if (pairs && gn0 + 1 < c_out) {
                if (gm0 >= m_lo && gm0 < m_total) {
                    int64_t off0 = (gm0 - m_lo) * c_out + gn0;
                    float v0 = acc[mi][ni][0] + bias_pair[ni][0];
                    float v1 = acc[mi][ni][1] + bias_pair[ni][1];
                    if (has_resid) {
                        __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(resid_bf16 + off0);
                        v0 += resid_scale * __bfloat162float(rv.x);
                        v1 += resid_scale * __bfloat162float(rv.y);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + off0) =
                        __floats2bfloat162_rn(v0, v1);
                }
                if (gm1 >= m_lo && gm1 < m_total) {
                    int64_t off1 = (gm1 - m_lo) * c_out + gn0;
                    float v2 = acc[mi][ni][2] + bias_pair[ni][0];
                    float v3 = acc[mi][ni][3] + bias_pair[ni][1];
                    if (has_resid) {
                        __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(resid_bf16 + off1);
                        v2 += resid_scale * __bfloat162float(rv.x);
                        v3 += resid_scale * __bfloat162float(rv.y);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + off1) =
                        __floats2bfloat162_rn(v2, v3);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if (gn0 + e >= c_out) continue;
                    if (gm0 >= m_lo && gm0 < m_total) {
                        int64_t off0 = (gm0 - m_lo) * c_out + gn0 + e;
                        float v0 = acc[mi][ni][e] + bias_pair[ni][e];
                        if (has_resid) v0 += resid_scale * __bfloat162float(resid_bf16[off0]);
                        out_bf16[off0] = __float2bfloat16(v0);
                    }
                    if (gm1 >= m_lo && gm1 < m_total) {
                        int64_t off1 = (gm1 - m_lo) * c_out + gn0 + e;
                        float v2 = acc[mi][ni][2 + e] + bias_pair[ni][e];
                        if (has_resid) v2 += resid_scale * __bfloat162float(resid_bf16[off1]);
                        out_bf16[off1] = __float2bfloat16(v2);
                    }
                }
            }
        }
    }
#endif
}

// ============================================================================
// 2. 4-Warp Fused In-Place `Q + K` Per-Head RMSNorm + `2x2` Interleaved RoPE
// ============================================================================

__global__ void __launch_bounds__(128) fused_qk_rms_rope_2x2_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ qkv,         // [b_count, s_count, qkv_s_stride]
    int64_t qkv_b_stride,
    int64_t qkv_s_stride,
    int k_elem_offset,                       // usually n_q_heads * head_dim
    __nv_bfloat16* __restrict__ k_compact_out, // optional [b_count, s_count, n_kv_heads * head_dim]
    const __nv_bfloat16* __restrict__ q_rms_w,
    const __nv_bfloat16* __restrict__ k_rms_w,
    const float* __restrict__ freqs_2x2,     // [freqs_b, s_count, rot_pairs, 4]
    int freqs_b,
    int rot_pairs,
    int s_count,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int h_idx = static_cast<int>(blockIdx.y) * 4 + warp_in_cta;
    const int total_qk_heads = n_q_heads + n_kv_heads;
    if (h_idx >= total_qk_heads) return;

    const int b = row / s_count;
    const int s = row - b * s_count;
    const bool is_k = (h_idx >= n_q_heads);
    const int local_h = is_k ? (h_idx - n_q_heads) : h_idx;
    const int elem_off = (is_k ? k_elem_offset : 0) + local_h * head_dim;
    const __nv_bfloat16* rms_w = is_k ? k_rms_w : q_rms_w;

    __nv_bfloat16* head_ptr = qkv + static_cast<int64_t>(b) * qkv_b_stride +
                              static_cast<int64_t>(s) * qkv_s_stride + elem_off;
    __nv_bfloat16* dst_ptr = (is_k && k_compact_out != nullptr)
        ? (k_compact_out + (static_cast<int64_t>(row) * n_kv_heads + local_h) * head_dim)
        : head_ptr;

    const int pairs = head_dim >> 1;
    const __nv_bfloat162* head_p2 = reinterpret_cast<const __nv_bfloat162*>(head_ptr);
    const __nv_bfloat162* w_p2 = reinterpret_cast<const __nv_bfloat162*>(rms_w);
    __nv_bfloat162* out_p2 = reinterpret_cast<__nv_bfloat162*>(dst_ptr);

    float sum_sq = 0.0f;
    for (int p = lane; p < pairs; p += 32) {
        __nv_bfloat162 v2 = head_p2[p];
        float x0 = __bfloat162float(v2.x);
        float x1 = __bfloat162float(v2.y);
        sum_sq += x0 * x0 + x1 * x1;
    }
    sum_sq = warp_reduce_sum_ic(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    const int fb = (freqs_b <= 1) ? 0 : (b % freqs_b);
    const float4* f_row = (freqs_2x2 != nullptr)
        ? (reinterpret_cast<const float4*>(freqs_2x2) + (static_cast<int64_t>(fb) * s_count + s) * rot_pairs)
        : nullptr;

    for (int p = lane; p < pairs; p += 32) {
        __nv_bfloat162 v2 = head_p2[p];
        float x0 = __bfloat162float(v2.x) * inv_rms;
        float x1 = __bfloat162float(v2.y) * inv_rms;
        if (w_p2 != nullptr) {
            __nv_bfloat162 w2 = w_p2[p];
            x0 *= __bfloat162float(w2.x);
            x1 *= __bfloat162float(w2.y);
        }
        float y0 = x0;
        float y1 = x1;
        if (f_row != nullptr && p < rot_pairs) {
            float4 f = f_row[p];
            y0 = f.x * x0 + f.y * x1;
            y1 = f.z * x0 + f.w * x1;
        }
        out_p2[p] = __floats2bfloat162_rn(y0, y1);
    }
}

// ============================================================================
// 3. 4-Warp Fused Dual-Stream (`txt + img -> joint_q, joint_k, joint_v`) Pack
// ============================================================================

__global__ void __launch_bounds__(128) fused_dual_qkv_qk_rms_rope_joint_pack_bf16_kernel(
    const __nv_bfloat16* __restrict__ txt_qkv,   // [B, S_txt, 3*D]
    int64_t txt_b_stride,
    int64_t txt_s_stride,
    const __nv_bfloat16* __restrict__ txt_q_w,
    const __nv_bfloat16* __restrict__ txt_k_w,
    const float* __restrict__ pe_txt,
    const __nv_bfloat16* __restrict__ img_qkv,   // [B, S_img, 3*D]
    int64_t img_b_stride,
    int64_t img_s_stride,
    const __nv_bfloat16* __restrict__ img_q_w,
    const __nv_bfloat16* __restrict__ img_k_w,
    const float* __restrict__ pe_img,
    int freqs_b,
    int rot_pairs,
    __nv_bfloat16* __restrict__ joint_q,         // [B, S_txt + S_img, D]
    __nv_bfloat16* __restrict__ joint_k,         // [B, S_txt + S_img, D]
    __nv_bfloat16* __restrict__ joint_v,         // [B, S_txt + S_img, D]
    int64_t joint_b_stride,
    int s_txt,
    int s_img,
    int num_heads,
    int head_dim,
    float eps
) {
    const int s_tot = s_txt + s_img;
    const int row = static_cast<int>(blockIdx.x); // 0 .. B * s_tot - 1
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int comp_h = static_cast<int>(blockIdx.y) * 4 + warp_in_cta;
    const int total_comp_heads = 3 * num_heads; // [0..H): Q, [H..2H): K, [2H..3H): V
    if (comp_h >= total_comp_heads) return;

    const int b = row / s_tot;
    const int s_joint = row - b * s_tot;
    const bool is_img = (s_joint >= s_txt);
    const int s_local = is_img ? (s_joint - s_txt) : s_joint;
    const int s_stream_len = is_img ? s_img : s_txt;
    const int d = num_heads * head_dim;

    const __nv_bfloat16* src_row = is_img
        ? (img_qkv + static_cast<int64_t>(b) * img_b_stride + static_cast<int64_t>(s_local) * img_s_stride)
        : (txt_qkv + static_cast<int64_t>(b) * txt_b_stride + static_cast<int64_t>(s_local) * txt_s_stride);

    const int comp = comp_h / num_heads; // 0=Q, 1=K, 2=V
    const int h = comp_h - comp * num_heads;
    const int64_t dst_off = static_cast<int64_t>(b) * joint_b_stride + static_cast<int64_t>(s_joint) * d + h * head_dim;

    if (comp == 2) {
        // Vectorized V copy (`2*d + h*head_dim -> joint_v`)
        const __nv_bfloat162* v_in = reinterpret_cast<const __nv_bfloat162*>(src_row + 2 * d + h * head_dim);
        __nv_bfloat162* v_out = reinterpret_cast<__nv_bfloat162*>(joint_v + dst_off);
        const int pairs = head_dim >> 1;
        for (int p = lane; p < pairs; p += 32) {
            v_out[p] = v_in[p];
        }
        return;
    }

    const __nv_bfloat16* head_in = src_row + comp * d + h * head_dim;
    const __nv_bfloat16* rms_w = (comp == 0)
        ? (is_img ? img_q_w : txt_q_w)
        : (is_img ? img_k_w : txt_k_w);
    __nv_bfloat16* head_out = ((comp == 0) ? joint_q : joint_k) + dst_off;

    const int pairs = head_dim >> 1;
    const __nv_bfloat162* in_p2 = reinterpret_cast<const __nv_bfloat162*>(head_in);
    const __nv_bfloat162* w_p2 = reinterpret_cast<const __nv_bfloat162*>(rms_w);
    __nv_bfloat162* out_p2 = reinterpret_cast<__nv_bfloat162*>(head_out);

    float sum_sq = 0.0f;
    for (int p = lane; p < pairs; p += 32) {
        __nv_bfloat162 v2 = in_p2[p];
        float x0 = __bfloat162float(v2.x);
        float x1 = __bfloat162float(v2.y);
        sum_sq += x0 * x0 + x1 * x1;
    }
    sum_sq = warp_reduce_sum_ic(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    const float* pe_base = is_img ? pe_img : pe_txt;
    const int fb = (freqs_b <= 1) ? 0 : (b % freqs_b);
    const float4* f_row = (pe_base != nullptr)
        ? (reinterpret_cast<const float4*>(pe_base) + (static_cast<int64_t>(fb) * s_stream_len + s_local) * rot_pairs)
        : nullptr;

    for (int p = lane; p < pairs; p += 32) {
        __nv_bfloat162 v2 = in_p2[p];
        float x0 = __bfloat162float(v2.x) * inv_rms;
        float x1 = __bfloat162float(v2.y) * inv_rms;
        if (w_p2 != nullptr) {
            __nv_bfloat162 w2 = w_p2[p];
            x0 *= __bfloat162float(w2.x);
            x1 *= __bfloat162float(w2.y);
        }
        float y0 = x0;
        float y1 = x1;
        if (f_row != nullptr && p < rot_pairs) {
            float4 f = f_row[p];
            y0 = f.x * x0 + f.y * x1;
            y1 = f.z * x0 + f.w * x1;
        }
        out_p2[p] = __floats2bfloat162_rn(y0, y1);
    }
}

// ============================================================================
// 4. Fused Vectorized AnimateDiff `LayerNorm + BFSC->BSFC + PE` & `BSFC->BFSC + Add`
// ============================================================================

__global__ void __launch_bounds__(128) ad_ln_bfsc_to_bsfc_pe_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bfsc,  // [b_cond * f * s, c]
    const __nv_bfloat16* __restrict__ ln_w_bf16, // [c]
    const __nv_bfloat16* __restrict__ ln_b_bf16, // [c] or null
    const float* __restrict__ pe_f32,            // [pe_len, c] or null
    __nv_bfloat16* __restrict__ dst_bsfc,        // [b_cond * s * f, c]
    int f,
    int s,
    int c,
    int pe_len,
    float eps
) {
    __shared__ float s_sum[4];
    __shared__ float s_sq[4];

    const int64_t row_bfsc = static_cast<int64_t>(blockIdx.x); // ((b * f + fr) * s + sp)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int sp = static_cast<int>(row_bfsc % s);
    const int64_t bf = row_bfsc / s;
    const int fr = static_cast<int>(bf % f);
    const int b = static_cast<int>(bf / f);
    const int64_t row_bsfc = (static_cast<int64_t>(b) * s + sp) * f + fr;

    const __nv_bfloat16* in_row = src_bfsc + row_bfsc * c;
    __nv_bfloat16* out_row = dst_bsfc + row_bsfc * c;
    const float* pe_row = (pe_f32 != nullptr && fr < pe_len) ? (pe_f32 + static_cast<int64_t>(fr) * c) : nullptr;

    float local_sum = 0.0f;
    float local_sq = 0.0f;

    if ((c & 7) == 0) {
        const int c8 = c >> 3;
        const uint4* in_v8 = reinterpret_cast<const uint4*>(in_row);
        for (int i = tid; i < c8; i += 128) {
            uint4 u = in_v8[i];
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = __bfloat162float(p[k]);
                local_sum += v;
                local_sq += v * v;
            }
        }
    } else {
        for (int i = tid; i < c; i += 128) {
            float v = __bfloat162float(in_row[i]);
            local_sum += v;
            local_sq += v * v;
        }
    }

    local_sum = warp_reduce_sum_ic(local_sum);
    local_sq = warp_reduce_sum_ic(local_sq);
    if (lane == 0) {
        s_sum[warp_id] = local_sum;
        s_sq[warp_id] = local_sq;
    }
    __syncthreads();

    float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<float>(c);
    float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / static_cast<float>(c) - mean * mean;
    float inv_std = rsqrtf(fmaxf(var, 0.0f) + eps);

    if ((c & 7) == 0) {
        const int c8 = c >> 3;
        const uint4* in_v8 = reinterpret_cast<const uint4*>(in_row);
        const uint4* w_v8 = reinterpret_cast<const uint4*>(ln_w_bf16);
        const uint4* b_v8 = (ln_b_bf16 != nullptr) ? reinterpret_cast<const uint4*>(ln_b_bf16) : nullptr;
        uint4* out_v8 = reinterpret_cast<uint4*>(out_row);

        for (int i = tid; i < c8; i += 128) {
            uint4 ux = in_v8[i];
            uint4 uw = w_v8[i];
            uint4 ub = (b_v8 != nullptr) ? b_v8[i] : make_uint4(0u, 0u, 0u, 0u);
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&ub);
            uint4 uout;
            __nv_bfloat16* pout = reinterpret_cast<__nv_bfloat16*>(&uout);
            const int base_ch = i << 3;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float y = (__bfloat162float(px[k]) - mean) * inv_std * __bfloat162float(pw[k]);
                if (b_v8 != nullptr) y += __bfloat162float(pb[k]);
                if (pe_row != nullptr) y += pe_row[base_ch + k];
                pout[k] = __float2bfloat16(y);
            }
            out_v8[i] = uout;
        }
    } else {
        for (int i = tid; i < c; i += 128) {
            float y = (__bfloat162float(in_row[i]) - mean) * inv_std * __bfloat162float(ln_w_bf16[i]);
            if (ln_b_bf16 != nullptr) y += __bfloat162float(ln_b_bf16[i]);
            if (pe_row != nullptr) y += pe_row[i];
            out_row[i] = __float2bfloat16(y);
        }
    }
}

__global__ void __launch_bounds__(128) ad_bsfc_to_bfsc_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bsfc,  // [b_cond * s * f, c]
    __nv_bfloat16* __restrict__ dst_bfsc,        // [b_cond * f * s, c] (in-place +=)
    int64_t total_rows,
    int f,
    int s,
    int c
) {
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t row_bfsc = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    if (row_bfsc >= total_rows) return;

    const int sp = static_cast<int>(row_bfsc % s);
    const int64_t bf = row_bfsc / s;
    const int fr = static_cast<int>(bf % f);
    const int b = static_cast<int>(bf / f);
    const int64_t row_bsfc = (static_cast<int64_t>(b) * s + sp) * f + fr;

    const __nv_bfloat16* in_row = src_bsfc + row_bsfc * c;
    __nv_bfloat16* out_row = dst_bfsc + row_bfsc * c;

    if ((c & 7) == 0) {
        const int c8 = c >> 3;
        const uint4* in_v8 = reinterpret_cast<const uint4*>(in_row);
        uint4* out_v8 = reinterpret_cast<uint4*>(out_row);
        for (int i = lane; i < c8; i += 32) {
            uint4 uin = in_v8[i];
            uint4 ucur = out_v8[i];
            const __nv_bfloat16* pin = reinterpret_cast<const __nv_bfloat16*>(&uin);
            const __nv_bfloat16* pcur = reinterpret_cast<const __nv_bfloat16*>(&ucur);
            uint4 uout;
            __nv_bfloat16* pout = reinterpret_cast<__nv_bfloat16*>(&uout);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                pout[k] = __float2bfloat16(__bfloat162float(pcur[k]) + __bfloat162float(pin[k]));
            }
            out_v8[i] = uout;
        }
    } else {
        for (int i = lane; i < c; i += 32) {
            out_row[i] = __float2bfloat16(__bfloat162float(out_row[i]) + __bfloat162float(in_row[i]));
        }
    }
}

} // namespace

extern "C" {

// Decides whether the implicit kernel takes this convolution, and runs it when `launch` is
// set. With `up_shift` 1 the stored input has half of `h_in` and `w_in` and is read as its
// nearest 2x upsampling, with the same block layout and arithmetic as for a stored input of
// `h_in x w_in`.
static bool implicit_gemm_conv_dispatch(
    const void* x_bf16,
    int b_count,
    int t_x,
    const void* cache_bf16,
    int t_cache,
    int t_pad_zeros,
    const void* w_bf16,
    const float* bias_f32,
    const void* resid_bf16,
    float resid_scale,
    void* out_bf16,
    int h_in,
    int w_in,
    int c_in,
    int c_out,
    int t_out,
    int h_out,
    int w_out,
    int kt,
    int kh,
    int kw,
    int st,
    int sh,
    int sw,
    int pad_h_top,
    int pad_w_left,
    void* stream,
    int up_shift,
    bool launch,
    int64_t m_lo = 0,
    int64_t m_hi = -1,
    int64_t x_skip = 0
) {
    if (b_count <= 0 || t_out <= 0 || h_out <= 0 || w_out <= 0 || c_in <= 0 || c_out <= 0) return false;
    // The causal 3D convolution takes an odd c_out, as a video decoder's last convolution
    // has; the 2D ones leave it to their callers' other route.
    const bool is_2d = (t_x == 1 && t_out == 1 && t_cache == 0 && t_pad_zeros == 0 && kt == 1 && st == 1);
    if ((c_in % 16) != 0 || (is_2d && (c_out % 2) != 0)) return false;
    if ((reinterpret_cast<uintptr_t>(x_bf16) & 15) != 0 || (reinterpret_cast<uintptr_t>(w_bf16) & 15) != 0) return false;
    if (cache_bf16 != nullptr && t_cache > 0 && (reinterpret_cast<uintptr_t>(cache_bf16) & 15) != 0) return false;

    static int dev_sm_major[16] = {0};
    static int dev_num_sms[16] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && dev_sm_major[dev] == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            dev_sm_major[dev] = prop.major;
            dev_num_sms[dev] = prop.multiProcessorCount;
        }
    }
    if (dev >= 0 && dev < 16 && dev_sm_major[dev] > 0 && dev_sm_major[dev] < 8) return false;
    const int num_sms = (dev >= 0 && dev < 16 && dev_num_sms[dev] > 0) ? dev_num_sms[dev] : 128;

    const int64_t m_total = static_cast<int64_t>(b_count) * t_out * h_out * w_out;
    const int k_vol = kt * kh * kw;
    const int64_t im2col_bytes = m_total * static_cast<int64_t>(k_vol) * c_in * 2;
    const bool use_bn128 = ((c_in % 32) == 0 && c_out >= 128 && m_total >= 4096);
    const int bn_eff = use_bn128 ? 128 : 64;
    const unsigned int grid_x = static_cast<unsigned int>((c_out + bn_eff - 1) / bn_eff);
    const bool use_bm128 = (m_total >= 2048);
    const int bm_eff = ((c_in % 32) == 0 && use_bm128) ? 128 : 64;
    const int64_t total_ctas = static_cast<int64_t>(grid_x) * ((m_total + bm_eff - 1) / bm_eff);

    // Bandwidth- vs compute-aware dispatch:
    // - 3D `3x3x3` (`k_vol >= 27`) and multi-frame `NTHWC` `1x3x3` Resample convolutions expand
    //   activations 9x-27x in `im2col`; whenever the implicit-GEMM grid saturates the GPU
    //   (`total_ctas >= 2 * num_sms`) or `im2col` spills past 24 MiB of L2, zero-`im2col`
    //   implicit-GEMM wins cleanly with zero workspace traffic.
    // - Large-batch 2D `3x3` (`k_vol >= 9`, e.g. AnimateDiff N=32 video frames where `im2col` spills 188-755 MiB
    //   past L2 and forces multi-tile HBM chunking) also takes zero-`im2col` implicit-GEMM when `im2col_bytes > 64 MiB`
    //   and `total_ctas >= 4 * num_sms`, while single-image 2D convs (`im2col <= 64 MiB` L2-resident) use `cuBLASLt`.
    const bool take_3d = (k_vol >= 27 || (!is_2d && k_vol >= 9))
        && (total_ctas >= static_cast<int64_t>(2 * num_sms) || im2col_bytes > (24LL << 20));
    const bool take_2d = (is_2d && k_vol >= 9 && k_vol < 27)
        && (im2col_bytes > (64LL << 20) && total_ctas >= static_cast<int64_t>(4 * num_sms));
    if (!take_3d && !take_2d) {
        return false;
    }
    if (!launch) return true;

    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    // Everything above is decided by the whole problem. A launch for part of its outputs
    // runs the blocks of the whole problem that hold them.
    if (m_hi < 0) m_hi = m_total;
    auto grid_y = [&](int bm) {
        return static_cast<unsigned int>((m_hi + bm - 1) / bm - m_lo / bm);
    };

    if ((c_in % 32) == 0) {
        if (is_2d) {
            if (use_bn128) {
                dim3 grid(grid_x, grid_y(128));
                implicit_gemm_conv_tc_bf16_kernel<128, 128, 32, 256, true><<<grid, 256, 0, cu_s>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16), 1, nullptr, 0, 0,
                    reinterpret_cast<const __nv_bfloat16*>(w_bf16), bias_f32,
                    reinterpret_cast<const __nv_bfloat16*>(resid_bf16), resid_scale,
                    reinterpret_cast<__nv_bfloat16*>(out_bf16), m_hi,
                    h_in, w_in, c_in, c_out, 1, h_out, w_out, 1, kh, kw, 1, sh, sw, pad_h_top, pad_w_left, up_shift, m_lo, x_skip
                );
            } else if (use_bm128) {
                dim3 grid(grid_x, grid_y(128));
                implicit_gemm_conv_tc_bf16_kernel<128, 64, 32, 128, true><<<grid, 128, 0, cu_s>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16), 1, nullptr, 0, 0,
                    reinterpret_cast<const __nv_bfloat16*>(w_bf16), bias_f32,
                    reinterpret_cast<const __nv_bfloat16*>(resid_bf16), resid_scale,
                    reinterpret_cast<__nv_bfloat16*>(out_bf16), m_hi,
                    h_in, w_in, c_in, c_out, 1, h_out, w_out, 1, kh, kw, 1, sh, sw, pad_h_top, pad_w_left, up_shift, m_lo, x_skip
                );
            } else {
                dim3 grid(grid_x, grid_y(64));
                implicit_gemm_conv_tc_bf16_kernel<64, 64, 32, 128, true><<<grid, 128, 0, cu_s>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16), 1, nullptr, 0, 0,
                    reinterpret_cast<const __nv_bfloat16*>(w_bf16), bias_f32,
                    reinterpret_cast<const __nv_bfloat16*>(resid_bf16), resid_scale,
                    reinterpret_cast<__nv_bfloat16*>(out_bf16), m_hi,
                    h_in, w_in, c_in, c_out, 1, h_out, w_out, 1, kh, kw, 1, sh, sw, pad_h_top, pad_w_left, up_shift, m_lo, x_skip
                );
            }
        } else {
            if (use_bn128) {
                dim3 grid(grid_x, grid_y(128));
                implicit_gemm_conv_tc_bf16_kernel<128, 128, 32, 256, false><<<grid, 256, 0, cu_s>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16), t_x,
                    reinterpret_cast<const __nv_bfloat16*>(cache_bf16), t_cache, t_pad_zeros,
                    reinterpret_cast<const __nv_bfloat16*>(w_bf16), bias_f32,
                    reinterpret_cast<const __nv_bfloat16*>(resid_bf16), resid_scale,
                    reinterpret_cast<__nv_bfloat16*>(out_bf16), m_hi,
                    h_in, w_in, c_in, c_out, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, up_shift, m_lo, x_skip
                );
            } else if (use_bm128) {
                dim3 grid(grid_x, grid_y(128));
                implicit_gemm_conv_tc_bf16_kernel<128, 64, 32, 128, false><<<grid, 128, 0, cu_s>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16), t_x,
                    reinterpret_cast<const __nv_bfloat16*>(cache_bf16), t_cache, t_pad_zeros,
                    reinterpret_cast<const __nv_bfloat16*>(w_bf16), bias_f32,
                    reinterpret_cast<const __nv_bfloat16*>(resid_bf16), resid_scale,
                    reinterpret_cast<__nv_bfloat16*>(out_bf16), m_hi,
                    h_in, w_in, c_in, c_out, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, up_shift, m_lo, x_skip
                );
            } else {
                dim3 grid(grid_x, grid_y(64));
                implicit_gemm_conv_tc_bf16_kernel<64, 64, 32, 128, false><<<grid, 128, 0, cu_s>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16), t_x,
                    reinterpret_cast<const __nv_bfloat16*>(cache_bf16), t_cache, t_pad_zeros,
                    reinterpret_cast<const __nv_bfloat16*>(w_bf16), bias_f32,
                    reinterpret_cast<const __nv_bfloat16*>(resid_bf16), resid_scale,
                    reinterpret_cast<__nv_bfloat16*>(out_bf16), m_hi,
                    h_in, w_in, c_in, c_out, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, up_shift, m_lo, x_skip
                );
            }
        }
        return true;
    }

    // BK = 16 path (`c_in % 16 == 0`, e.g. Wan 2.1 z_dim=16 or Wan 2.2 z_dim=48)
    if (is_2d) {
        dim3 grid(grid_x, grid_y(64));
        implicit_gemm_conv_tc_bf16_kernel<64, 64, 16, 128, true><<<grid, 128, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), 1, nullptr, 0, 0,
            reinterpret_cast<const __nv_bfloat16*>(w_bf16), bias_f32,
            reinterpret_cast<const __nv_bfloat16*>(resid_bf16), resid_scale,
            reinterpret_cast<__nv_bfloat16*>(out_bf16), m_hi,
            h_in, w_in, c_in, c_out, 1, h_out, w_out, 1, kh, kw, 1, sh, sw, pad_h_top, pad_w_left, up_shift, m_lo, x_skip
        );
    } else {
        dim3 grid(grid_x, grid_y(64));
        implicit_gemm_conv_tc_bf16_kernel<64, 64, 16, 128, false><<<grid, 128, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), t_x,
            reinterpret_cast<const __nv_bfloat16*>(cache_bf16), t_cache, t_pad_zeros,
            reinterpret_cast<const __nv_bfloat16*>(w_bf16), bias_f32,
            reinterpret_cast<const __nv_bfloat16*>(resid_bf16), resid_scale,
            reinterpret_cast<__nv_bfloat16*>(out_bf16), m_hi,
            h_in, w_in, c_in, c_out, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, up_shift, m_lo, x_skip
        );
    }
    return true;
}

bool dk_implicit_gemm_conv3d_causal_bf16(
    const void* x_bf16,
    int b_count,
    int t_x,
    const void* cache_bf16,
    int t_cache,
    int t_pad_zeros,
    const void* w_bf16,
    const float* bias_f32,
    const void* resid_bf16,
    float resid_scale,
    void* out_bf16,
    int h_in,
    int w_in,
    int c_in,
    int c_out,
    int t_out,
    int h_out,
    int w_out,
    int kt,
    int kh,
    int kw,
    int st,
    int sh,
    int sw,
    int pad_h_top,
    int pad_w_left,
    void* stream
) {
    return implicit_gemm_conv_dispatch(
        x_bf16, b_count, t_x, cache_bf16, t_cache, t_pad_zeros,
        w_bf16, bias_f32, resid_bf16, resid_scale, out_bf16,
        h_in, w_in, c_in, c_out, t_out, h_out, w_out,
        kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, stream, 0, true
    );
}

// Whether `dk_implicit_gemm_conv2d_nhwc_bf16` takes a stride 1 convolution of this shape
// when its buffers are aligned to 16 bytes.
bool dk_implicit_gemm_conv2d_takes_nhwc_bf16(
    int n,
    int h_out,
    int w_out,
    int c_in,
    int c_out,
    int kh,
    int kw
) {
    return implicit_gemm_conv_dispatch(
        nullptr, n, 1, nullptr, 0, 0,
        nullptr, nullptr, nullptr, 0.0f, nullptr,
        h_out, w_out, c_in, c_out, 1, h_out, w_out,
        1, kh, kw, 1, 1, 1, 0, 0, nullptr, 0, false
    );
}

// The stride 1 convolution of the nearest 2x upsampling of `x_bf16` (`[n, h_out / 2,
// w_out / 2, c_in]`), without storing the upsampling. Takes what
// `dk_implicit_gemm_conv2d_nhwc_bf16` takes for the stored upsampling, and writes the same
// values.
bool dk_implicit_gemm_conv2d_up2x_nhwc_bf16(
    const void* x_bf16,
    const void* w_bf16,
    const float* bias_f32,
    const void* resid_bf16,
    float resid_scale,
    void* out_bf16,
    int n,
    int c_in,
    int c_out,
    int h_out,
    int w_out,
    int kh,
    int kw,
    int pad_top,
    int pad_left,
    void* stream
) {
    if ((h_out & 1) != 0 || (w_out & 1) != 0) return false;
    return implicit_gemm_conv_dispatch(
        x_bf16, n, 1, nullptr, 0, 0,
        w_bf16, bias_f32, resid_bf16, resid_scale, out_bf16,
        h_out, w_out, c_in, c_out, 1, h_out, w_out,
        1, kh, kw, 1, 1, 1, pad_top, pad_left, stream, 1, true
    );
}

// Rows `row_begin` to `row_begin + row_count` of image `image` of the stride 1 convolution
// that `dk_implicit_gemm_conv2d_nhwc_bf16` computes for `n` images of `h_out x w_out`, or
// with `up2x` that `dk_implicit_gemm_conv2d_up2x_nhwc_bf16` computes. The kernel, its block
// layout and each output's place in its block are those of the whole convolution, so the
// rows hold the values it writes there. `x_rows_bf16` holds the image's stored input rows
// from `x_row_begin` on, as far as the rows computed read them; `out_rows_bf16` and
// `resid_rows_bf16` hold the rows computed. Returns false, having written nothing, when the
// whole convolution is not taken.
bool dk_implicit_gemm_conv2d_rows_nhwc_bf16(
    const void* x_rows_bf16,
    const void* w_bf16,
    const float* bias_f32,
    const void* resid_rows_bf16,
    float resid_scale,
    void* out_rows_bf16,
    int n,
    int c_in,
    int c_out,
    int h_out,
    int w_out,
    int kh,
    int kw,
    int pad_top,
    int pad_left,
    int up2x,
    int image,
    int row_begin,
    int row_count,
    int x_row_begin,
    void* stream
) {
    if (up2x != 0 && ((h_out & 1) != 0 || (w_out & 1) != 0)) return false;
    if (image < 0 || image >= n || row_begin < 0 || row_count <= 0 || row_begin + row_count > h_out || x_row_begin < 0) return false;
    const int up_shift = up2x != 0 ? 1 : 0;
    const int64_t hw_out = static_cast<int64_t>(h_out) * w_out;
    const int64_t m_lo = image * hw_out + static_cast<int64_t>(row_begin) * w_out;
    const int64_t m_hi = m_lo + static_cast<int64_t>(row_count) * w_out;
    const int64_t stored_w = w_out >> up_shift;
    const int64_t stored_hw_c = static_cast<int64_t>(h_out >> up_shift) * stored_w * c_in;
    const int64_t x_skip = image * stored_hw_c + static_cast<int64_t>(x_row_begin) * stored_w * c_in;
    return implicit_gemm_conv_dispatch(
        x_rows_bf16, n, 1, nullptr, 0, 0,
        w_bf16, bias_f32, resid_rows_bf16, resid_scale, out_rows_bf16,
        h_out, w_out, c_in, c_out, 1, h_out, w_out,
        1, kh, kw, 1, 1, 1, pad_top, pad_left, stream, up_shift, true,
        m_lo, m_hi, x_skip
    );
}

bool dk_implicit_gemm_conv2d_nhwc_bf16(
    const void* x_bf16,
    const void* w_bf16,
    const float* bias_f32,
    const void* resid_bf16,
    float resid_scale,
    void* out_bf16,
    int n,
    int h_in,
    int w_in,
    int c_in,
    int c_out,
    int h_out,
    int w_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_top,
    int pad_left,
    void* stream
) {
    return dk_implicit_gemm_conv3d_causal_bf16(
        x_bf16, n, 1, nullptr, 0, 0,
        w_bf16, bias_f32, resid_bf16, resid_scale, out_bf16,
        h_in, w_in, c_in, c_out, 1, h_out, w_out,
        1, kh, kw, 1, stride_h, stride_w, pad_top, pad_left, stream
    );
}

void dk_fused_qk_rms_rope_2x2_inplace_bf16(
    void* qkv_bf16,
    int64_t qkv_b_stride,
    int64_t qkv_s_stride,
    int k_elem_offset,
    void* k_compact_out_bf16,
    const void* q_rms_w_bf16,
    const void* k_rms_w_bf16,
    const float* freqs_2x2,
    int freqs_b,
    int rot_pairs,
    int b_count,
    int s_count,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float eps,
    void* stream
) {
    const int rows = b_count * s_count;
    const int total_qk = n_q_heads + n_kv_heads;
    if (rows <= 0 || total_qk <= 0 || head_dim <= 0) return;
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>((total_qk + 3) / 4));
    fused_qk_rms_rope_2x2_inplace_bf16_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(qkv_bf16),
        qkv_b_stride,
        qkv_s_stride,
        k_elem_offset,
        reinterpret_cast<__nv_bfloat16*>(k_compact_out_bf16),
        reinterpret_cast<const __nv_bfloat16*>(q_rms_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_rms_w_bf16),
        freqs_2x2,
        freqs_b,
        rot_pairs,
        s_count,
        n_q_heads,
        n_kv_heads,
        head_dim,
        eps
    );
}

void dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
    const void* txt_qkv_bf16,
    int64_t txt_b_stride,
    int64_t txt_s_stride,
    const void* txt_q_w_bf16,
    const void* txt_k_w_bf16,
    const float* pe_txt,
    const void* img_qkv_bf16,
    int64_t img_b_stride,
    int64_t img_s_stride,
    const void* img_q_w_bf16,
    const void* img_k_w_bf16,
    const float* pe_img,
    int freqs_b,
    int rot_pairs,
    void* joint_q_bf16,
    void* joint_k_bf16,
    void* joint_v_bf16,
    int64_t joint_b_stride,
    int b_count,
    int s_txt,
    int s_img,
    int num_heads,
    int head_dim,
    float eps,
    void* stream
) {
    const int rows = b_count * (s_txt + s_img);
    const int total_comp_heads = 3 * num_heads;
    if (rows <= 0 || num_heads <= 0 || head_dim <= 0) return;
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>((total_comp_heads + 3) / 4));
    fused_dual_qkv_qk_rms_rope_joint_pack_bf16_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(txt_qkv_bf16),
        txt_b_stride,
        txt_s_stride,
        reinterpret_cast<const __nv_bfloat16*>(txt_q_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(txt_k_w_bf16),
        pe_txt,
        reinterpret_cast<const __nv_bfloat16*>(img_qkv_bf16),
        img_b_stride,
        img_s_stride,
        reinterpret_cast<const __nv_bfloat16*>(img_q_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(img_k_w_bf16),
        pe_img,
        freqs_b,
        rot_pairs,
        reinterpret_cast<__nv_bfloat16*>(joint_q_bf16),
        reinterpret_cast<__nv_bfloat16*>(joint_k_bf16),
        reinterpret_cast<__nv_bfloat16*>(joint_v_bf16),
        joint_b_stride,
        s_txt,
        s_img,
        num_heads,
        head_dim,
        eps
    );
}

void dk_ad_ln_bfsc_to_bsfc_pe_bf16(
    const void* src_bfsc_bf16,
    const void* ln_w_bf16,
    const void* ln_b_bf16,
    const float* pe_f32,
    void* dst_bsfc_bf16,
    int b_cond,
    int f,
    int s,
    int c,
    int pe_len,
    float eps,
    void* stream
) {
    const int64_t total_rows = static_cast<int64_t>(b_cond) * f * s;
    if (total_rows <= 0 || c <= 0) return;
    ad_ln_bfsc_to_bsfc_pe_bf16_kernel<<<static_cast<unsigned int>(total_rows), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bfsc_bf16),
        reinterpret_cast<const __nv_bfloat16*>(ln_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(ln_b_bf16),
        pe_f32,
        reinterpret_cast<__nv_bfloat16*>(dst_bsfc_bf16),
        f,
        s,
        c,
        pe_len,
        eps
    );
}

void dk_ad_bsfc_to_bfsc_add_bf16(
    const void* src_bsfc_bf16,
    void* dst_bfsc_bf16,
    int b_cond,
    int f,
    int s,
    int c,
    void* stream
) {
    const int64_t total_rows = static_cast<int64_t>(b_cond) * f * s;
    if (total_rows <= 0 || c <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((total_rows + 3) / 4);
    ad_bsfc_to_bfsc_add_bf16_kernel<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bsfc_bf16),
        reinterpret_cast<__nv_bfloat16*>(dst_bfsc_bf16),
        total_rows,
        f,
        s,
        c
    );
}

} // extern "C"

namespace {

__global__ void __launch_bounds__(256) rms_tanh_resid_rms_modulate_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ res_rms_w,
    const __nv_bfloat16* __restrict__ gate_bf16,
    int64_t gate_b_stride,
    const __nv_bfloat16* __restrict__ mod_rms_w,
    const __nv_bfloat16* __restrict__ scale_bf16,
    int64_t scale_b_stride,
    __nv_bfloat16* __restrict__ mod_out,
    int s_count,
    int dim,
    float eps
) {
    __shared__ float s_warp[8];
    __shared__ uint4 smem_x[1024]; // up to dim = 8192 bf16

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int b = row / s_count;

    __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * dim;
    const __nv_bfloat16* br_row = branch + static_cast<int64_t>(row) * dim;
    __nv_bfloat16* out_row = mod_out + static_cast<int64_t>(row) * dim;
    const __nv_bfloat16* g_row = gate_bf16 ? (gate_bf16 + static_cast<int64_t>(b) * gate_b_stride) : nullptr;
    const __nv_bfloat16* sc_row = scale_bf16 ? (scale_bf16 + static_cast<int64_t>(b) * scale_b_stride) : nullptr;

    auto block_sum = [&](float val) -> float {
        val = warp_reduce_sum_ic(val);
        if (lane == 0) s_warp[wid] = val;
        __syncthreads();
        float tot = (tid < 8) ? s_warp[tid] : 0.0f;
        if (wid == 0) {
            tot = warp_reduce_sum_ic(tot);
            if (lane == 0) s_warp[0] = tot;
        }
        __syncthreads();
        float res = s_warp[0];
        __syncthreads();
        return res;
    };

    const bool vec_ok = (dim <= 8192) && ((dim & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(x_row)
         | reinterpret_cast<uintptr_t>(br_row)
         | reinterpret_cast<uintptr_t>(out_row)
         | reinterpret_cast<uintptr_t>(res_rms_w)
         | reinterpret_cast<uintptr_t>(mod_rms_w)
         | reinterpret_cast<uintptr_t>(g_row)
         | reinterpret_cast<uintptr_t>(sc_row)) & 15u) == 0u);

    if (vec_ok) {
        const int dim_v8 = dim >> 3;
        uint4* xv = reinterpret_cast<uint4*>(x_row);
        const uint4* bv = reinterpret_cast<const uint4*>(br_row);
        const uint4* wr_v = res_rms_w ? reinterpret_cast<const uint4*>(res_rms_w) : nullptr;
        const uint4* gv = g_row ? reinterpret_cast<const uint4*>(g_row) : nullptr;
        const uint4* wm_v = mod_rms_w ? reinterpret_cast<const uint4*>(mod_rms_w) : nullptr;
        const uint4* sv = sc_row ? reinterpret_cast<const uint4*>(sc_row) : nullptr;
        uint4* ov = reinterpret_cast<uint4*>(out_row);

        float sq_br = 0.0f;
        for (int i = tid; i < dim_v8; i += 256) {
            uint4 ub = bv[i];
            smem_x[i] = ub;
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&ub);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = __bfloat162float(pb[k]);
                sq_br += v * v;
            }
        }
        const float inv_rms_br = rsqrtf(block_sum(sq_br) / static_cast<float>(dim) + eps);

        float sq_x = 0.0f;
        for (int i = tid; i < dim_v8; i += 256) {
            uint4 ux = xv[i];
            uint4 ub = smem_x[i];
            uint4 uw = wr_v ? wr_v[i] : make_uint4(0u, 0u, 0u, 0u);
            uint4 ug = gv ? gv[i] : make_uint4(0u, 0u, 0u, 0u);
            __nv_bfloat16* px = reinterpret_cast<__nv_bfloat16*>(&ux);
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&ub);
            const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            const __nv_bfloat16* pg = reinterpret_cast<const __nv_bfloat16*>(&ug);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float w = wr_v ? __bfloat162float(pw[k]) : 1.0f;
                float normed = __bfloat162float(pb[k]) * inv_rms_br * w;
                float g = gv ? tanhf(__bfloat162float(pg[k])) : 1.0f;
                __nv_bfloat16 xn = __float2bfloat16(__bfloat162float(px[k]) + g * normed);
                px[k] = xn;
                float xf = __bfloat162float(xn);
                sq_x += xf * xf;
            }
            xv[i] = ux;
            smem_x[i] = ux;
        }
        const float inv_rms_x = rsqrtf(block_sum(sq_x) / static_cast<float>(dim) + eps);

        for (int i = tid; i < dim_v8; i += 256) {
            uint4 ux = smem_x[i];
            uint4 uw = wm_v ? wm_v[i] : make_uint4(0u, 0u, 0u, 0u);
            uint4 us = sv ? sv[i] : make_uint4(0u, 0u, 0u, 0u);
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            const __nv_bfloat16* ps = reinterpret_cast<const __nv_bfloat16*>(&us);
            uint4 uo;
            __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float w = wm_v ? __bfloat162float(pw[k]) : 1.0f;
                float normed = __bfloat162float(px[k]) * inv_rms_x * w;
                float mod = sv ? (1.0f + __bfloat162float(ps[k])) : 1.0f;
                po[k] = __float2bfloat16(normed * mod);
            }
            ov[i] = uo;
        }
        return;
    }

    float sq_br = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        float v = __bfloat162float(br_row[d]);
        sq_br += v * v;
    }
    const float inv_rms_br = rsqrtf(block_sum(sq_br) / static_cast<float>(dim) + eps);

    float sq_x = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        float w = res_rms_w ? __bfloat162float(res_rms_w[d]) : 1.0f;
        float normed = __bfloat162float(br_row[d]) * inv_rms_br * w;
        float g = g_row ? tanhf(__bfloat162float(g_row[d])) : 1.0f;
        __nv_bfloat16 xn = __float2bfloat16(__bfloat162float(x_row[d]) + g * normed);
        x_row[d] = xn;
        float xf = __bfloat162float(xn);
        sq_x += xf * xf;
    }
    const float inv_rms_x = rsqrtf(block_sum(sq_x) / static_cast<float>(dim) + eps);

    for (int d = tid; d < dim; d += 256) {
        float w = mod_rms_w ? __bfloat162float(mod_rms_w[d]) : 1.0f;
        float normed = __bfloat162float(x_row[d]) * inv_rms_x * w;
        float mod = sc_row ? (1.0f + __bfloat162float(sc_row[d])) : 1.0f;
        out_row[d] = __float2bfloat16(normed * mod);
    }
}

} // namespace

extern "C" void dk_rms_tanh_resid_rms_modulate_bf16(
    void* x_bf16,
    const void* branch_bf16,
    const void* res_rms_w_bf16,
    const void* gate_bf16,
    int64_t gate_b_stride,
    const void* mod_rms_w_bf16,
    const void* scale_bf16,
    int64_t scale_b_stride,
    void* mod_out_bf16,
    int b_count,
    int s_count,
    int dim,
    float eps,
    void* stream
) {
    const int rows = b_count * s_count;
    if (rows <= 0 || dim <= 0) return;
    rms_tanh_resid_rms_modulate_bf16_kernel<<<static_cast<unsigned int>(rows), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(branch_bf16),
        reinterpret_cast<const __nv_bfloat16*>(res_rms_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        gate_b_stride,
        reinterpret_cast<const __nv_bfloat16*>(mod_rms_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(scale_bf16),
        scale_b_stride,
        reinterpret_cast<__nv_bfloat16*>(mod_out_bf16),
        s_count,
        dim,
        eps
    );
}
