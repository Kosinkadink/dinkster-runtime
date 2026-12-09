// SPDX-License-Identifier: Apache-2.0
// Native Blackwell (sm_120a) TMA + Warp-Specialized Microscaling NVFP4 Attention
// (SageAttention3) CuTe/CUTLASS collectives.
// Adapted from SageAttention3 (Copyright 2025 SageAttention team, Apache-2.0)
// and NVIDIA CUTLASS (BSD-3-Clause), extended for zero-PyTorch C-ABI execution,
// GQA (hq % hkv == 0), zero-LSE inference elision, dynamic SM count scheduling,
// and direct unpadded strided TMA output stores.

#pragma once

#if defined(DK_HAVE_SM120A_FP4) && defined(COMFY_HAVE_CUTLASS)

#include <cmath>
#include <cstdint>
#include <algorithm>

#include "cute/tensor.hpp"
#include "cute/algorithm/copy.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/arch/mma_sm120.hpp"
#include "cute/atom/mma_traits_sm120.hpp"
#include "cute/atom/mma_traits_sm100.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/fast_math.h"
#include "cutlass/float8.h"
#include "cutlass/float_subbyte.h"
#include "cutlass/layout/layout.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/reg_reconfig.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/pipeline/sm90_pipeline.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/cluster_launch.hpp"

namespace cute::SM120::BLOCKSCALED {

// 16x32x64 TN E2M1 x E2M1 block-scaled MMA atom with UE4M3 micro-scales (SFVecSize=16).
struct DK_SM120_16x32x64_TN_VS_NVFP4 {
    using DRegisters = float[16];
    using ARegisters = uint32_t[4];
    using BRegisters = uint32_t[8];
    using CRegisters = float[16];

    static constexpr int SFBits = 32;
    using RegTypeSF = cute::uint_bit_t<SFBits>;
    using SFARegisters = RegTypeSF[1];
    using SFBRegisters = RegTypeSF[1];

    CUTE_HOST_DEVICE static void fma(
        float& d0, float& d1, float& d2, float& d3,
        float& d4, float& d5, float& d6, float& d7,
        float& d8, float& d9, float& d10, float& d11,
        float& d12, float& d13, float& d14, float& d15,
        uint32_t const& a0, uint32_t const& a1, uint32_t const& a2, uint32_t const& a3,
        uint32_t const& b0, uint32_t const& b1, uint32_t const& b2, uint32_t const& b3,
        uint32_t const& b4, uint32_t const& b5, uint32_t const& b6, uint32_t const& b7,
        float const& c0, float const& c1, float const& c2, float const& c3,
        float const& c4, float const& c5, float const& c6, float const& c7,
        float const& c8, float const& c9, float const& c10, float const& c11,
        float const& c12, float const& c13, float const& c14, float const& c15,
        RegTypeSF const& sfa0,
        RegTypeSF const& sfb0
    ) {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)))
        static constexpr uint16_t tidA = 0;
        static constexpr uint16_t bidA = 0;
        static constexpr uint16_t bidB = 0;
        static constexpr uint16_t tidB0 = 0;
        static constexpr uint16_t tidB1 = 1;
        static constexpr uint16_t tidB2 = 2;
        static constexpr uint16_t tidB3 = 3;

        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
            : "=f"(d0), "=f"(d1), "=f"(d8), "=f"(d9)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(c0), "f"(c1), "f"(c8), "f"(c9),
              "r"(uint32_t(sfa0)), "h"(bidA), "h"(tidA),
              "r"(uint32_t(sfb0)), "h"(bidB), "h"(tidB0));

        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
            : "=f"(d2), "=f"(d3), "=f"(d10), "=f"(d11)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3),
              "f"(c2), "f"(c3), "f"(c10), "f"(c11),
              "r"(uint32_t(sfa0)), "h"(bidA), "h"(tidA),
              "r"(uint32_t(sfb0)), "h"(bidB), "h"(tidB1));

        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
            : "=f"(d4), "=f"(d5), "=f"(d12), "=f"(d13)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b4), "r"(b5),
              "f"(c4), "f"(c5), "f"(c12), "f"(c13),
              "r"(uint32_t(sfa0)), "h"(bidA), "h"(tidA),
              "r"(uint32_t(sfb0)), "h"(bidB), "h"(tidB2));

        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
            "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
            : "=f"(d6), "=f"(d7), "=f"(d14), "=f"(d15)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b6), "r"(b7),
              "f"(c6), "f"(c7), "f"(c14), "f"(c15),
              "r"(uint32_t(sfa0)), "h"(bidA), "h"(tidA),
              "r"(uint32_t(sfb0)), "h"(bidB), "h"(tidB3));
#else
        (void)d0; (void)d1; (void)d2; (void)d3; (void)d4; (void)d5; (void)d6; (void)d7;
        (void)d8; (void)d9; (void)d10; (void)d11; (void)d12; (void)d13; (void)d14; (void)d15;
        (void)a0; (void)a1; (void)a2; (void)a3;
        (void)b0; (void)b1; (void)b2; (void)b3; (void)b4; (void)b5; (void)b6; (void)b7;
        (void)c0; (void)c1; (void)c2; (void)c3; (void)c4; (void)c5; (void)c6; (void)c7;
        (void)c8; (void)c9; (void)c10; (void)c11; (void)c12; (void)c13; (void)c14; (void)c15;
        (void)sfa0; (void)sfb0;
        CUTE_INVALID_CONTROL_PATH("DK_SM120_16x32x64_TN_VS_NVFP4 requires sm_120a");
#endif
    }
};

} // namespace cute::SM120::BLOCKSCALED

namespace cute {

template <>
struct MMA_Traits<SM120::BLOCKSCALED::DK_SM120_16x32x64_TN_VS_NVFP4> {
    using ValTypeA = uint4_t;
    using ValTypeB = uint4_t;
    using ValTypeD = float;
    using ValTypeC = float;
    using ValTypeSF = cutlass::float_ue4m3_t;
    static constexpr int SFVecSize = 16;

    using Shape_MNK = Shape<_16, _32, _64>;
    using ThrID = Layout<_32>;

    using ALayout = Layout<Shape<Shape<_4, _8>, Shape<_8, _2, _2>>,
                           Stride<Stride<_128, _1>, Stride<_16, _8, _512>>>;
    using BLayout = Layout<Shape<Shape<_4, _8>, Shape<_8, _2, _4>>,
                           Stride<Stride<_256, _1>, Stride<_32, _1024, _8>>>;
    using SFALayout = Layout<Shape<Shape<_2, _2, _8>, _64>,
                             Stride<Stride<_8, _0, _1>, _16>>;
    using SFBLayout = Layout<Shape<Shape<_4, _8>, _64>,
                             Stride<Stride<_8, _1>, _32>>;
    using CLayout = Layout<Shape<Shape<_4, _8>, Shape<Shape<_2, _4>, _2>>,
                           Stride<Stride<_32, _1>, Stride<Stride<_16, _128>, _8>>>;
};

} // namespace cute

namespace dk_sage3 {

using namespace cute;

__forceinline__ __device__ float ptx_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

CUTLASS_DEVICE void packed_float_to_ue4m3(
    float const& f0, float const& f1, float const& f2, float const& f3, uint32_t& out
) {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)))
    asm volatile(
        "{\n"
        ".reg .b16 lo;\n"
        ".reg .b16 hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n"
        "}"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
#else
    (void)f0; (void)f1; (void)f2; (void)f3;
    out = 0;
#endif
}

CUTLASS_DEVICE void packed_float_to_e2m1(
    float const& f0, float const& f1, float const& f2, float const& f3,
    float const& f4, float const& f5, float const& f6, float const& f7,
    uint32_t& out
) {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)))
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3),
          "f"(f4), "f"(f5), "f"(f6), "f"(f7));
#else
    (void)f0; (void)f1; (void)f2; (void)f3; (void)f4; (void)f5; (void)f6; (void)f7;
    out = 0;
#endif
}

template <class Layout>
CUTLASS_DEVICE constexpr auto convert_to_reduction_layout(Layout mma_layout) {
    return make_layout(
        make_layout(get<0, 1>(mma_layout), get<1>(mma_layout)),
        make_layout(get<0, 0>(mma_layout), get<2>(mma_layout))
    );
}

template <class Layout>
CUTLASS_DEVICE constexpr auto convert_to_conversion_layout(Layout mma_layout) {
    auto mma_n_division = zipped_divide(layout<2>(mma_layout), make_tile(_2{}));
    return make_layout(
        make_layout(layout<0, 0>(mma_layout), make_layout(layout<0, 1>(mma_layout), layout<0>(mma_n_division))),
        layout<1>(mma_layout),
        layout<1>(mma_n_division)
    );
}

template <bool Is_even_MN = true, bool Is_even_K = true, bool Clear_OOB_MN = false, bool Clear_OOB_K = true,
          typename TiledCopy, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
CUTLASS_DEVICE void predicated_copy(
    TiledCopy tiled_copy,
    Tensor<Engine0, Layout0> const& S,
    Tensor<Engine1, Layout1>& D,
    Tensor<Engine2, Layout2> const& identity_MN,
    Tensor<Engine3, Layout3> const& predicate_K,
    const int max_MN = 0
) {
    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        if (Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(S); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    cute::copy(tiled_copy, S(_, m, k), D(_, m, k));
                } else if (Clear_OOB_K) {
                    cute::clear(D(_, m, k));
                }
            }
        } else if (Clear_OOB_MN) {
            cute::clear(D(_, m, _));
        }
    }
}

template <int SequenceDepth, int SequenceLength>
struct OrderedSeqBarrierStorage {
    using Barrier = cutlass::arch::ClusterBarrier;
    Barrier barrier_[SequenceDepth][SequenceLength];
};

template <int SequenceDepth_, int SequenceLength_>
class OrderedSequenceBarrierVarGroupSize {
public:
    static constexpr int SequenceDepth = SequenceDepth_;
    static constexpr int SequenceLength = SequenceLength_;
    using Barrier = cutlass::arch::ClusterBarrier;
    using SharedStorage = OrderedSeqBarrierStorage<SequenceDepth, SequenceLength>;

    struct Params {
        uint32_t group_id;
        uint32_t* group_size_list;
    };

private:
    Params params_;
    Barrier* barrier_ptr_;
    cutlass::PipelineState<SequenceDepth> stage_;

public:
    CUTLASS_DEVICE OrderedSequenceBarrierVarGroupSize(SharedStorage& storage, Params const& params)
        : params_(params),
          barrier_ptr_(&storage.barrier_[0][0]),
          stage_({0, params.group_id == 0, 0}) {
        int warp_idx = cutlass::canonical_warp_idx_sync();
        int lane_predicate = cute::elect_one_sync();
        if (warp_idx == 0 && lane_predicate) {
            for (int d = 0; d < SequenceDepth; ++d) {
                for (int l = 0; l < SequenceLength; ++l) {
                    barrier_ptr_[d * SequenceLength + l].init(*(params.group_size_list + l));
                }
            }
        }
        cutlass::arch::fence_barrier_init();
    }

    CUTLASS_DEVICE void wait() {
        barrier_ptr_[stage_.index() * SequenceLength + params_.group_id].wait(stage_.phase());
    }

    CUTLASS_DEVICE void arrive() {
        int sig_id = (params_.group_id + 1) % SequenceLength;
        barrier_ptr_[stage_.index() * SequenceLength + sig_id].arrive();
        ++stage_;
    }
};

template <int SFVecSize_>
struct BlockScaledConfig {
    static constexpr int SFVecSize = SFVecSize_;
    static constexpr int MMA_NSF = 4;
    using Blk_MN = _64;
    using Blk_SF = _4;
    using mnBasicBlockShape = Shape<_16, _4>;
    using mnBasicBlockStride = Stride<_16, _4>;
    using kBasicBlockShape = Shape<Int<SFVecSize>, Int<MMA_NSF>>;
    using kBasicBlockStride = Stride<_0, _1>;
    using SfAtom = Layout<Shape<mnBasicBlockShape, kBasicBlockShape>,
                          Stride<mnBasicBlockStride, kBasicBlockStride>>;

    using LayoutSF = decltype(blocked_product(
        SfAtom{},
        make_layout(
            make_shape(int32_t(0), int32_t(0), int32_t(0), int32_t(0)),
            make_stride(int32_t(0), _1{}, int32_t(0), int32_t(0))
        )
    ));
    using Blk_Elems = decltype(Blk_MN{} * Blk_SF{});
    using sSF_strideMN = decltype(prepend(Blk_Elems{}, mnBasicBlockStride{}));

    template <class ProblemShape>
    CUTE_HOST_DEVICE static constexpr auto tile_atom_to_shape_SFQKV(ProblemShape problem_shape) {
        auto [Seqlen, Dim, HeadNum, Batch] = problem_shape;
        return tile_to_shape(SfAtom{}, make_shape(Seqlen, Dim, HeadNum, Batch), Step<_2, _1, _3, _4>{});
    }

    template <class ProblemShape>
    CUTE_HOST_DEVICE static constexpr auto tile_atom_to_shape_SFVt(ProblemShape problem_shape) {
        auto [Dim, Seqlen, HeadNum, Batch] = problem_shape;
        return tile_to_shape(SfAtom{}, make_shape(Dim, Seqlen, HeadNum, Batch), Step<_2, _1, _3, _4>{});
    }

    template <class TiledMma, class TileShape_MNK>
    CUTE_HOST_DEVICE static constexpr auto deduce_smem_layoutSFQ(TiledMma, TileShape_MNK) {
        using sSFQ_shapeK = decltype(prepend(make_shape(Blk_SF{} / Int<MMA_NSF>{}, size<2>(TileShape_MNK{}) / Int<SFVecSize>{} / Blk_SF{}), kBasicBlockShape{}));
        using sSFQ_shapeM = decltype(prepend(size<0>(TileShape_MNK{}) / Blk_MN{}, mnBasicBlockShape{}));
        using sSFQ_strideK = decltype(prepend(make_stride(Int<MMA_NSF>{}, size<0>(TileShape_MNK{}) / Blk_MN{} * Blk_Elems{}), kBasicBlockStride{}));
        return make_layout(make_shape(sSFQ_shapeM{}, sSFQ_shapeK{}), make_stride(sSF_strideMN{}, sSFQ_strideK{}));
    }

    template <class TiledMma, class TileShape_MNK>
    CUTE_HOST_DEVICE static constexpr auto deduce_smem_layoutSFKV(TiledMma, TileShape_MNK) {
        using sSFK_shapeK = decltype(prepend(make_shape(Blk_SF{} / Int<MMA_NSF>{}, size<2>(TileShape_MNK{}) / Int<SFVecSize>{} / Blk_SF{}), kBasicBlockShape{}));
        using sSFK_shapeN = decltype(prepend(size<1>(TileShape_MNK{}) / Blk_MN{}, mnBasicBlockShape{}));
        using sSFK_strideK = decltype(prepend(make_stride(Int<MMA_NSF>{}, size<1>(TileShape_MNK{}) / Blk_MN{} * Blk_Elems{}), kBasicBlockStride{}));
        return make_layout(make_shape(sSFK_shapeN{}, sSFK_shapeK{}), make_stride(sSF_strideMN{}, sSFK_strideK{}));
    }

    template <class TiledMma, class TileShape_MNK>
    CUTE_HOST_DEVICE static constexpr auto deduce_smem_layoutSFVt(TiledMma, TileShape_MNK) {
        using sSFVt_shapeK = decltype(prepend(make_shape(Blk_SF{} / Int<MMA_NSF>{}, size<2>(TileShape_MNK{}) / Int<SFVecSize>{} / Blk_SF{}), kBasicBlockShape{}));
        using sSFVt_shapeN = decltype(prepend(size<1>(TileShape_MNK{}) / Blk_MN{}, mnBasicBlockShape{}));
        using sSFVt_strideK = decltype(prepend(make_stride(Int<MMA_NSF>{}, size<1>(TileShape_MNK{}) / Blk_MN{} * Blk_Elems{}), kBasicBlockStride{}));
        return make_layout(make_shape(sSFVt_shapeN{}, sSFVt_shapeK{}), make_stride(sSF_strideMN{}, sSFVt_strideK{}));
    }
};

template <int Rows>
struct SoftmaxFused {
    using TensorT = decltype(make_fragment_like<float>(Shape<Int<Rows>>{}));
    TensorT row_sum, row_max, scores_scale;
    static constexpr float fp8_scalexfp4_scale_log2 = -11.392317422778762f;
    static constexpr float fp4_scale_log2 = -2.584962500721156f;
    static constexpr int RowReductionThr = 4;

    template <bool FirstTile, bool InfCheck = true, typename TensorAcc, typename TensorMax>
    CUTLASS_DEVICE void online_softmax_with_quant(
        TensorAcc& acc,
        TensorMax& AbsMaxP,
        const float softmax_scale_log2
    ) {
        Tensor acc_red = make_tensor(acc.data(), convert_to_reduction_layout(acc.layout()));
        Tensor acc_conv = make_tensor(acc.data(), convert_to_conversion_layout(acc.layout()));
        Tensor acc_conv_flat = group_modes<1, 5>(group_modes<0, 2>(flatten(acc_conv)));

        if constexpr (FirstTile) {
            fill(row_max, -INFINITY);
            clear(row_sum);
            fill(scores_scale, 1.0f);
            fill(AbsMaxP, -INFINITY);

            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < size<0>(acc_red); ++mi) {
                CUTLASS_PRAGMA_UNROLL
                for (int ni = 0; ni < size<1, 1>(acc_red); ++ni) {
                    float lmax = -INFINITY;
                    CUTLASS_PRAGMA_UNROLL
                    for (int ei = 0; ei < size<1, 0>(acc_red); ++ei) {
                        lmax = fmaxf(lmax, acc_red(mi, make_coord(ei, ni)));
                    }
                    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
                    AbsMaxP(mi, ni) = lmax;
                    row_max(mi) = fmaxf(row_max(mi), lmax);
                }
                row_max(mi) = fmaxf(row_max(mi), __shfl_xor_sync(0xffffffffu, row_max(mi), 2));

                const float max_scaled = (InfCheck && row_max(mi) == -INFINITY)
                    ? 0.0f
                    : (row_max(mi) * softmax_scale_log2 + fp8_scalexfp4_scale_log2);
                CUTLASS_PRAGMA_UNROLL
                for (int ni = 0; ni < size<1>(acc_red); ++ni) {
                    acc_red(mi, ni) = (InfCheck && acc_red(mi, ni) == -INFINITY)
                        ? 0.0f
                        : ptx_exp2(acc_red(mi, ni) * softmax_scale_log2 - max_scaled);
                    row_sum(mi) += acc_red(mi, ni);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int sfi = 0; sfi < size<1>(AbsMaxP); ++sfi) {
                    AbsMaxP(mi, sfi) = (InfCheck && AbsMaxP(mi, sfi) == -INFINITY)
                        ? 0.0f
                        : ptx_exp2(AbsMaxP(mi, sfi) * softmax_scale_log2 - max_scaled + fp4_scale_log2);
                }
            }
        } else {
            Tensor prev_max = make_fragment_like(row_max);
            cute::copy(row_max, prev_max);
            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < size<0>(acc_red); ++mi) {
                CUTLASS_PRAGMA_UNROLL
                for (int ni = 0; ni < size<1, 1>(acc_red); ++ni) {
                    float lmax = -INFINITY;
                    CUTLASS_PRAGMA_UNROLL
                    for (int ei = 0; ei < size<1, 0>(acc_red); ++ei) {
                        lmax = fmaxf(lmax, acc_red(mi, make_coord(ei, ni)));
                    }
                    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
                    AbsMaxP(mi, ni) = lmax;
                    row_max(mi) = fmaxf(row_max(mi), lmax);
                }
                row_max(mi) = fmaxf(row_max(mi), __shfl_xor_sync(0xffffffffu, row_max(mi), 2));

                const float cur_m = (InfCheck && row_max(mi) == -INFINITY) ? 0.0f : row_max(mi);
                scores_scale(mi) = (InfCheck && prev_max(mi) == -INFINITY)
                    ? 0.0f
                    : ptx_exp2((prev_max(mi) - cur_m) * softmax_scale_log2);

                const float max_scaled = (InfCheck && row_max(mi) == -INFINITY)
                    ? 0.0f
                    : (row_max(mi) * softmax_scale_log2 + fp8_scalexfp4_scale_log2);
                row_sum(mi) *= scores_scale(mi);
                CUTLASS_PRAGMA_UNROLL
                for (int ni = 0; ni < size<1>(acc_red); ++ni) {
                    acc_red(mi, ni) = (InfCheck && acc_red(mi, ni) == -INFINITY)
                        ? 0.0f
                        : ptx_exp2(acc_red(mi, ni) * softmax_scale_log2 - max_scaled);
                    row_sum(mi) += acc_red(mi, ni);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int sfi = 0; sfi < size<1>(AbsMaxP); ++sfi) {
                    AbsMaxP(mi, sfi) = (InfCheck && AbsMaxP(mi, sfi) == -INFINITY)
                        ? 0.0f
                        : ptx_exp2(AbsMaxP(mi, sfi) * softmax_scale_log2 - max_scaled + fp4_scale_log2);
                }
            }
        }

        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(AbsMaxP); ++i) {
            const float denom = AbsMaxP(i);
            const float inv = (denom == 0.0f) ? 0.0f : (1.0f / denom);
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < size<0>(acc_conv_flat); ++j) {
                acc_conv_flat(j, i) *= inv;
            }
        }
    }

    template <typename TensorAcc>
    CUTLASS_DEVICE void rescale_o(TensorAcc& o_store, TensorAcc const& o_tmp) {
        Tensor os = make_tensor(o_store.data(), convert_to_reduction_layout(o_store.layout()));
        Tensor ot = make_tensor(o_tmp.data(), convert_to_reduction_layout(o_tmp.layout()));
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < size(row_max); ++mi) {
            CUTLASS_PRAGMA_UNROLL
            for (int ni = 0; ni < size<1>(os); ++ni) {
                os(mi, ni) = os(mi, ni) * scores_scale(mi) + ot(mi, ni);
            }
        }
    }

    template <typename TensorAcc>
    CUTLASS_DEVICE void finalize(TensorAcc& o_store) {
        Tensor os = make_tensor(o_store.data(), convert_to_reduction_layout(o_store.layout()));
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < size(row_max); ++mi) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 1; i < RowReductionThr; i <<= 1) {
                row_sum(mi) += __shfl_xor_sync(0xffffffffu, row_sum(mi), i);
            }
            float sum = row_sum(mi);
            float inv_sum = (sum == 0.0f || sum != sum) ? 0.0f : (1.0f / sum);
            CUTLASS_PRAGMA_UNROLL
            for (int ni = 0; ni < size<1>(os); ++ni) {
                os(mi, ni) *= inv_sum;
            }
        }
    }
};

class StaticPersistentTileScheduler {
public:
    struct Arguments {
        int const num_blocks_m, num_head, num_batch;
    };
    struct Params {
        int total_blocks;
        cutlass::FastDivmod m_block_divmod, head_divmod;
    };
    static Params to_underlying_arguments(Arguments const& args) {
        return {
            args.num_blocks_m * args.num_head * args.num_batch,
            cutlass::FastDivmod(args.num_blocks_m),
            cutlass::FastDivmod(args.num_head)
        };
    }
    static dim3 get_grid_dim(Arguments const& args, int num_sm) {
        int total = args.num_blocks_m * args.num_head * args.num_batch;
        return {uint32_t(std::max(1, std::min(total, num_sm)))};
    }
    struct WorkTileInfo {
        int tile_idx;
        CUTLASS_DEVICE bool is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }
        CUTLASS_DEVICE cute::tuple<int32_t, int32_t, int32_t> get_block_coord(Params const& params) const {
            int m_block, bidh, bidb;
            bidb = params.head_divmod.divmod(bidh, params.m_block_divmod.divmod(m_block, tile_idx));
            return {m_block, bidh, bidb};
        }
    };
    CUTLASS_DEVICE WorkTileInfo get_initial_work() const {
        return {int(blockIdx.x)};
    }
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const&, WorkTileInfo const& cur) const {
        return {cur.tile_idx + int(gridDim.x)};
    }
};

template <
    int kStages,
    int EpiStages,
    typename Element,
    typename ElementSF,
    typename OutputType,
    typename SmemLayoutQ,
    typename SmemLayoutK,
    typename SmemLayoutV,
    typename SmemLayoutDS,
    typename SmemLayoutO,
    typename SmemLayoutSFQ,
    typename SmemLayoutSFK,
    typename SmemLayoutSFV
>
struct SharedStorageQKVOwithSF : cute::aligned_struct<128, _0> {
    alignas(1024) cute::ArrayEngine<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    alignas(1024) cute::ArrayEngine<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    cute::ArrayEngine<ElementSF, cute::cosize_v<SmemLayoutSFQ>> smem_SFQ;
    cute::ArrayEngine<ElementSF, cute::cosize_v<SmemLayoutSFK>> smem_SFK;
    cute::ArrayEngine<ElementSF, cute::cosize_v<SmemLayoutSFV>> smem_SFV;
    alignas(1024) cute::ArrayEngine<float, cute::cosize_v<SmemLayoutDS>> smem_ds;
    alignas(1024) cute::ArrayEngine<Element, cute::cosize_v<SmemLayoutV>> smem_v;
    alignas(1024) cute::ArrayEngine<OutputType, cute::cosize_v<SmemLayoutO>> smem_o;
    struct {
        alignas(16) typename cutlass::PipelineTmaAsync<1>::SharedStorage pipeline_q;
        alignas(16) typename cutlass::PipelineTmaAsync<kStages>::SharedStorage pipeline_k;
        alignas(16) typename cutlass::PipelineTmaAsync<kStages>::SharedStorage pipeline_v;
        alignas(16) typename OrderedSequenceBarrierVarGroupSize<EpiStages, 2>::SharedStorage barrier_o;
    };
};

template <
    int kHeadDim_,
    int kBlockM_,
    int kBlockN_,
    int kStages_,
    bool BlockMean_,
    typename ElementOut_ = cutlass::bfloat16_t
>
struct Sage3KernelTraits {
    static constexpr int kBlockM = kBlockM_;
    static constexpr int kBlockN = kBlockN_;
    static constexpr int kHeadDim = kHeadDim_;
    static constexpr bool BlockMean = BlockMean_;
    static constexpr int kNWarps = (kBlockM == 128) ? 12 : 8;
    static constexpr int kNThreads = kNWarps * cutlass::NumThreadsPerWarp;
    static constexpr int kStages = kStages_;
    static constexpr int EpiStages = 1;
    static constexpr auto SFVectorSize = 16;

    using ElementSF = cutlass::float_ue4m3_t;
    using Element = cutlass::float_e2m1_t;
    using ElementAccum = float;
    using ElementOut = ElementOut_;

    using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using ClusterShape_MNK = Shape<_1, _1, _1>;
    using PermTileM = decltype(cute::min(size<0>(TileShape_MNK{}), _128{}));
    using PermTileN = _32;
    using PermTileK = Int<kHeadDim>;

    using AtomLayoutMNK = std::conditional_t<
        kBlockM == 128,
        Layout<Shape<_8, _1, _1>>,
        Layout<Shape<_4, _1, _1>>
    >;
    using TiledMmaQK = decltype(cute::make_tiled_mma(
        cute::SM120::BLOCKSCALED::DK_SM120_16x32x64_TN_VS_NVFP4{},
        AtomLayoutMNK{},
        Tile<PermTileM, PermTileN, PermTileK>{}
    ));
    using TiledMmaPV = decltype(cute::make_tiled_mma(
        cute::SM120::BLOCKSCALED::DK_SM120_16x32x64_TN_VS_NVFP4{},
        AtomLayoutMNK{},
        Tile<PermTileM, _32, PermTileK>{}
    ));

    using GmemTiledCopy = SM90_TMA_LOAD;
    using GmemTiledCopySF = SM90_TMA_LOAD;

    using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::sm120_rr_smem_selector<Element, decltype(size<2>(TileShape_MNK{}))>());
    using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::sm120_rr_smem_selector<Element, decltype(size<2>(TileShape_MNK{}))>());
    using SmemLayoutAtomV = decltype(cutlass::gemm::collective::detail::sm120_rr_smem_selector<Element, decltype(size<2>(TileShape_MNK{}))>());
    using SmemLayoutAtomVt = decltype(cutlass::gemm::collective::detail::sm120_rr_smem_selector<Element, decltype(size<1>(TileShape_MNK{}))>());

    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, select<0, 2>(TileShape_MNK{})));
    using SmemLayoutK = decltype(tile_to_shape(SmemLayoutAtomK{}, make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));
    using SmemLayoutV = decltype(tile_to_shape(SmemLayoutAtomV{}, make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));
    using SmemLayoutVt = decltype(tile_to_shape(SmemLayoutAtomVt{}, make_shape(shape<2>(TileShape_MNK{}), shape<1>(TileShape_MNK{}), Int<kStages>{})));

    using SmemLayoutAtomDS = Layout<Shape<Int<kBlockM>, Int<kBlockN>>, Stride<_0, _1>>;
    using SmemLayoutDS = decltype(tile_to_shape(SmemLayoutAtomDS{}, make_shape(shape<0>(TileShape_MNK{}), shape<1>(TileShape_MNK{}), Int<kStages>{})));

    using SmemCopyAtomQ = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
    using SmemCopyAtomKV = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
    using SmemCopyAtomSF = Copy_Atom<UniversalCopy<ElementSF>, ElementSF>;

    using BlkScaledCfg = BlockScaledConfig<SFVectorSize>;
    using LayoutSF = typename BlkScaledCfg::LayoutSF;
    using SfAtom = typename BlkScaledCfg::SfAtom;
    using SmemLayoutAtomSFQ = decltype(BlkScaledCfg::deduce_smem_layoutSFQ(TiledMmaQK{}, TileShape_MNK{}));
    using SmemLayoutAtomSFK = decltype(BlkScaledCfg::deduce_smem_layoutSFKV(TiledMmaQK{}, TileShape_MNK{}));
    using SmemLayoutAtomSFVt = decltype(BlkScaledCfg::deduce_smem_layoutSFVt(TiledMmaPV{}, Shape<Int<kBlockM>, Int<kHeadDim>, Int<kBlockN>>{}));

    using LayoutSFP = decltype(make_layout(
        make_shape(make_shape(_16{}, _4{}), _1{}, Int<kBlockN / 64>{}),
        make_stride(make_stride(_0{}, _1{}), _0{}, _4{})
    ));
    using LayoutP = decltype(make_layout(
        make_shape(make_shape(_8{}, _2{}, _2{}), _1{}, Int<kBlockN / 64>{}),
        make_stride(make_stride(_1{}, _8{}, _16{}), _0{}, _32{})
    ));

    using SmemLayoutSFQ = decltype(make_layout(shape(SmemLayoutAtomSFQ{}), stride(SmemLayoutAtomSFQ{})));
    using SmemLayoutSFK = decltype(make_layout(
        append(shape(SmemLayoutAtomSFK{}), Int<kStages>{}),
        append(stride(SmemLayoutAtomSFK{}), size(filter_zeros(SmemLayoutAtomSFK{})))
    ));
    using SmemLayoutSFVt = decltype(make_layout(
        append(shape(SmemLayoutAtomSFVt{}), Int<kStages>{}),
        append(stride(SmemLayoutAtomSFVt{}), size(filter_zeros(SmemLayoutAtomSFVt{})))
    ));

    using SmemLayoutAtomO = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
        GMMA::Major::K, ElementOut,
        decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
    using SmemLayoutO = decltype(tile_to_shape(SmemLayoutAtomO{}, select<0, 2>(TileShape_MNK{}), Step<_1, _2>{}));

    using SharedStorage = SharedStorageQKVOwithSF<
        kStages, EpiStages, Element, ElementSF, ElementOut,
        SmemLayoutQ, SmemLayoutK, SmemLayoutV, SmemLayoutDS,
        SmemLayoutO, SmemLayoutSFQ, SmemLayoutSFK, SmemLayoutSFVt>;

    using MainloopPipeline = cutlass::PipelineTmaAsync<kStages>;
    using PipelineState = cutlass::PipelineState<kStages>;
    using MainloopPipelineQ = cutlass::PipelineTmaAsync<1>;
    using PipelineParamsQ = typename MainloopPipelineQ::Params;
    using PipelineStateQ = cutlass::PipelineState<1>;
    using EpilogueBarrier = OrderedSequenceBarrierVarGroupSize<EpiStages, 2>;
};

template <typename Ktraits, bool Is_causal>
struct CollectiveMainloopFwd {
    using Element = typename Ktraits::Element;
    using ElementSF = typename Ktraits::ElementSF;
    using TileShape_MNK = typename Ktraits::TileShape_MNK;
    using ClusterShape = typename Ktraits::ClusterShape_MNK;

    static constexpr int kStages = Ktraits::kStages;
    static constexpr int kHeadDim = Ktraits::kHeadDim;
    static constexpr bool BlockMean = Ktraits::BlockMean;

    using GmemTiledCopy = typename Ktraits::GmemTiledCopy;
    using GmemTiledCopySF = typename Ktraits::GmemTiledCopySF;
    using SmemLayoutQ = typename Ktraits::SmemLayoutQ;
    using SmemLayoutK = typename Ktraits::SmemLayoutK;
    using SmemLayoutVt = typename Ktraits::SmemLayoutVt;
    using SmemLayoutDS = typename Ktraits::SmemLayoutDS;
    using SmemLayoutAtomDS = typename Ktraits::SmemLayoutAtomDS;
    using BlkScaledCfg = typename Ktraits::BlkScaledCfg;
    using LayoutSF = typename Ktraits::LayoutSF;
    using LayoutP = typename Ktraits::LayoutP;
    using LayoutSFP = typename Ktraits::LayoutSFP;
    using SmemLayoutSFQ = typename Ktraits::SmemLayoutSFQ;
    using SmemLayoutSFK = typename Ktraits::SmemLayoutSFK;
    using SmemLayoutSFVt = typename Ktraits::SmemLayoutSFVt;

    using LayoutDS = decltype(blocked_product(
        SmemLayoutAtomDS{},
        make_layout(
            make_shape(int32_t(0), int32_t(0), int32_t(0), int32_t(0)),
            make_stride(int32_t(0), _1{}, int32_t(0), int32_t(0))
        )
    ));

    using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
    using StrideQKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapeSF = cute::Shape<int32_t, int32_t, int32_t, int32_t>;

    using TMA_Q = decltype(make_tma_copy(
        GmemTiledCopy{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(StrideQKV{}, int32_t(0)), StrideQKV{}),
        SmemLayoutQ{}, select<0, 2>(TileShape_MNK{}), _1{}));
    using TMA_KV = decltype(make_tma_copy(
        GmemTiledCopy{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(StrideQKV{}, int32_t(0)), StrideQKV{}),
        take<0, 2>(SmemLayoutK{}), select<1, 2>(TileShape_MNK{}), _1{}));
    using TMA_Vt = decltype(make_tma_copy(
        GmemTiledCopy{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(StrideQKV{}, int32_t(0)), StrideQKV{}),
        take<0, 2>(SmemLayoutVt{}), make_shape(shape<2>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), _1{}));
    using TMA_DS = decltype(make_tma_copy(
        GmemTiledCopy{},
        make_tensor(make_gmem_ptr(static_cast<float const*>(nullptr)), LayoutDS{}),
        take<0, 2>(SmemLayoutDS{}), make_shape(shape<0>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), _1{}));
    using TMA_SFQ = decltype(make_tma_copy<uint16_t>(
        GmemTiledCopySF{}, make_tensor(static_cast<ElementSF const*>(nullptr), LayoutSF{}),
        SmemLayoutSFQ{}, make_shape(shape<0>(TileShape_MNK{}), shape<2>(TileShape_MNK{})), _1{}));
    using TMA_SFKV = decltype(make_tma_copy<uint16_t>(
        GmemTiledCopySF{}, make_tensor(static_cast<ElementSF const*>(nullptr), LayoutSF{}),
        SmemLayoutSFK{}(_, _, cute::Int<0>{}), make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{})), _1{}));
    using TMA_SFVt = decltype(make_tma_copy<uint16_t>(
        GmemTiledCopySF{}, make_tensor(static_cast<ElementSF const*>(nullptr), LayoutSF{}),
        SmemLayoutSFVt{}(_, _, cute::Int<0>{}), make_shape(shape<2>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), _1{}));

    using SmemCopyAtomQ = typename Ktraits::SmemCopyAtomQ;
    using SmemCopyAtomKV = typename Ktraits::SmemCopyAtomKV;
    using SmemCopyAtomSF = typename Ktraits::SmemCopyAtomSF;
    using TiledMmaQK = typename Ktraits::TiledMmaQK;
    using TiledMmaPV = typename Ktraits::TiledMmaPV;
    using MainloopPipeline = typename Ktraits::MainloopPipeline;
    using PipelineState = typename Ktraits::PipelineState;
    using MainloopPipelineQ = typename Ktraits::MainloopPipelineQ;
    using PipelineStateQ = typename Ktraits::PipelineStateQ;

    static constexpr uint32_t TmaTransactionBytesQ = static_cast<uint32_t>(
        cutlass::bits_to_bytes(cosize(SmemLayoutSFQ{}) * cute::sizeof_bits_v<ElementSF>) +
        cutlass::bits_to_bytes(size(SmemLayoutQ{}) * sizeof_bits<Element>::value));
    static constexpr uint32_t TmaTransactionBytesK = static_cast<uint32_t>(
        cutlass::bits_to_bytes(cosize(take<0, 2>(SmemLayoutSFK{})) * cute::sizeof_bits_v<ElementSF>) +
        cutlass::bits_to_bytes(cosize(take<0, 2>(SmemLayoutDS{})) * cute::sizeof_bits_v<float>) +
        cutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutK{})) * sizeof_bits<Element>::value));
    static constexpr uint32_t TmaTransactionBytesV = static_cast<uint32_t>(
        cutlass::bits_to_bytes(cosize(take<0, 2>(SmemLayoutSFVt{})) * cute::sizeof_bits_v<ElementSF>) +
        cutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutVt{})) * sizeof_bits<Element>::value));

    struct Arguments {
        Element const* ptr_Q;
        ShapeQKV const shape_Q;
        StrideQKV const stride_Q;
        int32_t const unpadded_seqlen_q;
        Element const* ptr_K;
        ShapeQKV const shape_K;
        StrideQKV const stride_K;
        int32_t const unpadded_seqlen_k;
        Element const* ptr_Vt;
        ShapeQKV const shape_Vt;
        StrideQKV const stride_Vt;
        ElementSF const* ptr_SFQ;
        ShapeSF const shape_SFQ;
        ElementSF const* ptr_SFK;
        ShapeSF const shape_SFK;
        ElementSF const* ptr_SFVt;
        ShapeSF const shape_SFVt;
        float const* ptr_ds;
        ShapeQKV const shape_ds;
        int32_t const h_h_k_ratio;
        float const softmax_scale_log2;
    };

    struct Params {
        ShapeQKV shape_Q;
        int32_t unpadded_seqlen_q;
        LayoutSF layout_SFQ;
        ShapeQKV shape_K;
        int32_t unpadded_seqlen_k;
        LayoutSF layout_SFK;
        ShapeQKV shape_Vt;
        LayoutSF layout_SFVt;
        LayoutDS layout_DS;
        TMA_Q tma_load_Q;
        TMA_SFQ tma_load_SFQ;
        TMA_KV tma_load_K;
        TMA_SFKV tma_load_SFK;
        TMA_Vt tma_load_Vt;
        TMA_SFVt tma_load_SFVt;
        TMA_DS tma_load_DS;
        int32_t h_h_k_ratio;
        float softmax_scale_log2;
    };

    static Params to_underlying_arguments(Arguments const& args) {
        Tensor mQ = make_tensor(make_gmem_ptr(args.ptr_Q), args.shape_Q, args.stride_Q);
        TMA_Q tma_q = make_tma_copy(GmemTiledCopy{}, mQ, SmemLayoutQ{}, select<0, 2>(TileShape_MNK{}), _1{});

        Tensor mK = make_tensor(make_gmem_ptr(args.ptr_K), args.shape_K, args.stride_K);
        TMA_KV tma_k = make_tma_copy(GmemTiledCopy{}, mK, SmemLayoutK{}(_, _, _0{}), select<1, 2>(TileShape_MNK{}), _1{});

        Tensor mVt = make_tensor(make_gmem_ptr(args.ptr_Vt), args.shape_Vt, args.stride_Vt);
        TMA_Vt tma_vt = make_tma_copy(GmemTiledCopy{}, mVt, SmemLayoutVt{}(_, _, _0{}), make_shape(shape<2>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), _1{});

        auto [SeqQ, SeqK, HeadQ, Batch] = args.shape_ds;
        LayoutDS layout_ds = tile_to_shape(SmemLayoutAtomDS{}, make_shape(SeqQ, SeqK, HeadQ, Batch), Step<_2, _1, _3, _4>{});
        Tensor mDS = make_tensor(make_gmem_ptr(args.ptr_ds), layout_ds);
        TMA_DS tma_ds = make_tma_copy(GmemTiledCopy{}, mDS, SmemLayoutDS{}(_, _, _0{}), make_shape(shape<0>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), _1{});

        LayoutSF layout_sfq = BlkScaledCfg::tile_atom_to_shape_SFQKV(args.shape_SFQ);
        Tensor mSFQ = make_tensor(make_gmem_ptr(args.ptr_SFQ), layout_sfq);
        TMA_SFQ tma_sfq = make_tma_copy<uint16_t>(GmemTiledCopySF{}, mSFQ, SmemLayoutSFQ{}, make_shape(shape<0>(TileShape_MNK{}), shape<2>(TileShape_MNK{})), _1{});

        LayoutSF layout_sfk = BlkScaledCfg::tile_atom_to_shape_SFQKV(args.shape_SFK);
        Tensor mSFK = make_tensor(make_gmem_ptr(args.ptr_SFK), layout_sfk);
        TMA_SFKV tma_sfk = make_tma_copy<uint16_t>(GmemTiledCopySF{}, mSFK, SmemLayoutSFK{}(_, _, _0{}), make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{})), _1{});

        LayoutSF layout_sfvt = BlkScaledCfg::tile_atom_to_shape_SFVt(args.shape_SFVt);
        Tensor mSFVt = make_tensor(make_gmem_ptr(args.ptr_SFVt), layout_sfvt);
        TMA_SFVt tma_sfvt = make_tma_copy<uint16_t>(GmemTiledCopySF{}, mSFVt, SmemLayoutSFVt{}(_, _, _0{}), make_shape(shape<2>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), _1{});

        return {
            args.shape_Q, args.unpadded_seqlen_q, layout_sfq,
            args.shape_K, args.unpadded_seqlen_k, layout_sfk,
            args.shape_Vt, layout_sfvt, layout_ds,
            tma_q, tma_sfq, tma_k, tma_sfk, tma_vt, tma_sfvt, tma_ds,
            args.h_h_k_ratio, args.softmax_scale_log2
        };
    }

    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& mp) {
        cute::prefetch_tma_descriptor(mp.tma_load_Q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mp.tma_load_K.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mp.tma_load_Vt.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mp.tma_load_SFQ.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mp.tma_load_SFK.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mp.tma_load_SFVt.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mp.tma_load_DS.get_tma_descriptor());
    }

    CUTLASS_DEVICE int get_n_block_max(Params const& mp, int m_block) const {
        static constexpr int kBlockM = get<0>(TileShape_MNK{});
        static constexpr int kBlockN = get<1>(TileShape_MNK{});
        int n_block_max = cute::ceil_div(mp.unpadded_seqlen_k, kBlockN);
        if constexpr (Is_causal) {
            int row_limit = std::min(mp.unpadded_seqlen_q, (m_block + 1) * kBlockM);
            n_block_max = std::min(
                n_block_max,
                cute::ceil_div(row_limit + mp.unpadded_seqlen_k - mp.unpadded_seqlen_q, kBlockN)
            );
        }
        return n_block_max;
    }

    template <class SFATensor, class Atom, class TiledThr, class TiledPerm>
    CUTE_HOST_DEVICE constexpr auto thrfrg_SFA(SFATensor&& sfatensor, TiledMMA<Atom, TiledThr, TiledPerm>& mma) {
        using AtomShape_MNK = typename Atom::Shape_MNK;
        using AtomLayoutSFA_TV = typename Atom::Traits::SFALayout;
        auto perm = TiledPerm{};
        auto thr_vmnk = mma.get_thr_layout_vmnk();
        auto t_tensor = logical_divide(sfatensor, make_tile(get<0>(perm), get<2>(perm)));
        auto a_tensor = zipped_divide(t_tensor, make_tile(make_layout(size<0>(AtomShape_MNK{})), make_layout(size<2>(AtomShape_MNK{}))));
        auto tv_tensor = a_tensor.compose(AtomLayoutSFA_TV{}, _);
        return zipped_divide(tv_tensor, make_tile(_, make_tile(make_layout(size<1>(thr_vmnk)), make_layout(size<3>(thr_vmnk)))));
    }

    template <class SFBTensor, class Atom, class TiledThr, class TiledPerm>
    CUTE_HOST_DEVICE constexpr auto thrfrg_SFB(SFBTensor&& sfbtensor, TiledMMA<Atom, TiledThr, TiledPerm>& mma) {
        using AtomShape_MNK = typename Atom::Shape_MNK;
        using AtomLayoutSFB_TV = typename Atom::Traits::SFBLayout;
        auto perm = TiledPerm{};
        auto thr_vmnk = mma.get_thr_layout_vmnk();
        auto t_tensor = logical_divide(sfbtensor, make_tile(get<1>(perm), get<2>(perm)));
        auto a_tensor = zipped_divide(t_tensor, make_tile(make_layout(size<1>(AtomShape_MNK{})), make_layout(size<2>(AtomShape_MNK{}))));
        auto tv_tensor = a_tensor.compose(AtomLayoutSFB_TV{}, _);
        return zipped_divide(tv_tensor, make_tile(_, make_tile(make_layout(size<2>(thr_vmnk)), make_layout(size<3>(thr_vmnk)))));
    }

    template <class SFATensor, class ThrMma>
    CUTE_HOST_DEVICE constexpr auto partition_fragment_SFA(SFATensor&& sfatensor, ThrMma& thread_mma) {
        using ValTypeSF = typename ThrMma::Atom::Traits::ValTypeSF;
        auto thr_tensor = make_tensor(static_cast<SFATensor&&>(sfatensor).data(), thrfrg_SFA(sfatensor.layout(), thread_mma));
        auto thr_vmnk = thread_mma.thr_vmnk_;
        auto thr_vmk = make_coord(get<0>(thr_vmnk), make_coord(get<1>(thr_vmnk), get<3>(thr_vmnk)));
        return make_fragment_like<ValTypeSF>(thr_tensor(thr_vmk, make_coord(_, repeat<rank<1, 1>(thr_tensor)>(_))));
    }

    template <class SFBTensor, class ThrMma>
    CUTE_HOST_DEVICE constexpr auto partition_fragment_SFB(SFBTensor&& sfbtensor, ThrMma& thread_mma) {
        using ValTypeSF = typename ThrMma::Atom::Traits::ValTypeSF;
        auto thr_tensor = make_tensor(static_cast<SFBTensor&&>(sfbtensor).data(), thrfrg_SFB(sfbtensor.layout(), thread_mma));
        auto thr_vmnk = thread_mma.thr_vmnk_;
        auto thr_vnk = make_coord(get<0>(thr_vmnk), make_coord(get<2>(thr_vmnk), get<3>(thr_vmnk)));
        return make_fragment_like<ValTypeSF>(thr_tensor(thr_vnk, make_coord(_, repeat<rank<1, 1>(thr_tensor)>(_))));
    }

    template <class TiledMma>
    CUTE_HOST_DEVICE constexpr auto get_layoutSFA_TV(TiledMma& mma) {
        auto ts = tile_shape(mma);
        auto ref_A = make_layout(make_shape(size<0>(ts), size<2>(ts)));
        auto tvmnk = mma.get_thr_layout_vmnk();
        auto atile = make_tile(_, make_tile(make_layout(make_shape(size<1>(tvmnk), size<2>(tvmnk)), make_stride(Int<1>{}, Int<0>{})), _));
        return thrfrg_SFA(ref_A, mma).compose(atile, _).compose(right_inverse(tvmnk), _);
    }

    template <class TiledMma>
    CUTE_HOST_DEVICE constexpr auto get_layoutSFB_TV(TiledMma& mma) {
        auto ts = tile_shape(mma);
        auto ref_B = make_layout(make_shape(size<1>(ts), size<2>(ts)));
        auto tvmnk = mma.get_thr_layout_vmnk();
        auto btile = make_tile(_, make_tile(make_layout(make_shape(size<1>(tvmnk), size<2>(tvmnk)), make_stride(Int<0>{}, Int<1>{})), _));
        return thrfrg_SFB(ref_B, mma).compose(btile, _).compose(right_inverse(tvmnk), _);
    }

    template <typename SchedulerParams, typename SharedStorage, typename WorkTileInfo>
    CUTLASS_DEVICE void load(
        Params const& mp,
        SchedulerParams const& sp,
        MainloopPipelineQ pipeline_q,
        MainloopPipeline pipeline_k,
        MainloopPipeline pipeline_v,
        PipelineStateQ& pipe_w_q,
        PipelineState& pipe_w_k,
        PipelineState& pipe_w_v,
        SharedStorage& ss,
        WorkTileInfo wti
    ) {
        auto [m_block, bidh, bidb] = wti.get_block_coord(sp);
        int n_block_max = get_n_block_max(mp, m_block);
        if (Is_causal && n_block_max <= 0) {
            return;
        }
        const int bidh_kv = bidh / mp.h_h_k_ratio;

        Tensor sQ = make_tensor(make_smem_ptr(ss.smem_q.begin()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(ss.smem_k.begin()), SmemLayoutK{});
        Tensor sVt = make_tensor(make_smem_ptr(ss.smem_v.begin()), SmemLayoutVt{});
        Tensor sSFQ = make_tensor(make_smem_ptr(ss.smem_SFQ.begin()), SmemLayoutSFQ{});
        Tensor sSFK = make_tensor(make_smem_ptr(ss.smem_SFK.begin()), SmemLayoutSFK{});
        Tensor sSFVt = make_tensor(make_smem_ptr(ss.smem_SFV.begin()), SmemLayoutSFVt{});
        Tensor sDS = make_tensor(make_smem_ptr(ss.smem_ds.begin()), SmemLayoutDS{});

        Tensor mQ = mp.tma_load_Q.get_tma_tensor(mp.shape_Q);
        Tensor mK = mp.tma_load_K.get_tma_tensor(mp.shape_K);
        Tensor mVt = mp.tma_load_Vt.get_tma_tensor(mp.shape_Vt);
        Tensor mDS = mp.tma_load_DS.get_tma_tensor(shape(mp.layout_DS));
        Tensor mSFQ = mp.tma_load_SFQ.get_tma_tensor(shape(mp.layout_SFQ));
        Tensor mSFK = mp.tma_load_SFK.get_tma_tensor(shape(mp.layout_SFK));
        Tensor mSFVt = mp.tma_load_SFVt.get_tma_tensor(shape(mp.layout_SFVt));

        Tensor gQ = local_tile(mQ(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        Tensor gK = local_tile(mK(_, _, bidh_kv, bidb), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
        Tensor gVt = local_tile(mVt(_, _, bidh_kv, bidb), make_shape(shape<2>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), make_coord(_0{}, _));
        Tensor gDS = [&] {
            if constexpr (BlockMean) {
                return local_tile(mDS(_, _, bidh, bidb), select<0, 1>(TileShape_MNK{}), make_coord(m_block, _));
            } else {
                return local_tile(mDS(_, _, bidh, bidb), select<0, 1>(TileShape_MNK{}), make_coord(_0{}, _));
            }
        }();
        Tensor gSFQ = local_tile(mSFQ(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        Tensor gSFK = local_tile(mSFK(_, _, bidh_kv, bidb), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
        Tensor gSFVt = local_tile(mSFVt(_, _, bidh_kv, bidb), make_shape(shape<2>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), make_coord(_0{}, _));

        auto btq = mp.tma_load_Q.get_slice(_0{});
        Tensor tQgQ = btq.partition_S(gQ);
        Tensor tQsQ = btq.partition_D(sQ);

        auto btsfq = mp.tma_load_SFQ.get_slice(_0{});
        Tensor tQgSFQ = btsfq.partition_S(gSFQ);
        Tensor tQsSFQ = btsfq.partition_D(sSFQ);

        auto btk = mp.tma_load_K.get_slice(_0{});
        Tensor tKgK = group_modes<0, 3>(btk.partition_S(gK));
        Tensor tKsK = group_modes<0, 3>(btk.partition_D(sK));

        auto btsfk = mp.tma_load_SFK.get_slice(_0{});
        Tensor tKgSFK = group_modes<0, 3>(btsfk.partition_S(gSFK));
        Tensor tKsSFK = group_modes<0, 3>(btsfk.partition_D(sSFK));

        auto btvt = mp.tma_load_Vt.get_slice(_0{});
        Tensor tVgVt = group_modes<0, 3>(btvt.partition_S(gVt));
        Tensor tVsVt = group_modes<0, 3>(btvt.partition_D(sVt));

        auto btsfvt = mp.tma_load_SFVt.get_slice(_0{});
        Tensor tVgSFVt = group_modes<0, 3>(btsfvt.partition_S(gSFVt));
        Tensor tVsSFVt = group_modes<0, 3>(btsfvt.partition_D(sSFVt));

        auto btds = mp.tma_load_DS.get_slice(_0{});
        Tensor tDSgDS = group_modes<0, 3>(btds.partition_S(gDS));
        Tensor tDSsDS = group_modes<0, 3>(btds.partition_D(sDS));

        int lane_predicate = cute::elect_one_sync();
        if (lane_predicate) {
            pipeline_q.producer_acquire(pipe_w_q);
            copy(mp.tma_load_Q.with(*pipeline_q.producer_get_barrier(pipe_w_q), 0), tQgQ, tQsQ);
            copy(mp.tma_load_SFQ.with(*pipeline_q.producer_get_barrier(pipe_w_q), 0), tQgSFQ, tQsSFQ);
            ++pipe_w_q;

            #pragma unroll 2
            for (int n_block = n_block_max - 1; n_block >= 0; --n_block) {
                pipeline_k.producer_acquire(pipe_w_k);
                copy(mp.tma_load_K.with(*pipeline_k.producer_get_barrier(pipe_w_k), 0), tKgK(_, n_block), tKsK(_, pipe_w_k.index()));
                copy(mp.tma_load_SFK.with(*pipeline_k.producer_get_barrier(pipe_w_k), 0), tKgSFK(_, n_block), tKsSFK(_, pipe_w_k.index()));
                copy(mp.tma_load_DS.with(*pipeline_k.producer_get_barrier(pipe_w_k), 0), tDSgDS(_, n_block), tDSsDS(_, pipe_w_k.index()));
                ++pipe_w_k;

                pipeline_v.producer_acquire(pipe_w_v);
                copy(mp.tma_load_Vt.with(*pipeline_v.producer_get_barrier(pipe_w_v), 0), tVgVt(_, n_block), tVsVt(_, pipe_w_v.index()));
                copy(mp.tma_load_SFVt.with(*pipeline_v.producer_get_barrier(pipe_w_v), 0), tVgSFVt(_, n_block), tVsSFVt(_, pipe_w_v.index()));
                ++pipe_w_v;
            }
        }
    }

    CUTLASS_DEVICE void load_tail(
        MainloopPipelineQ pipeline_q,
        MainloopPipeline pipeline_k,
        MainloopPipeline pipeline_v,
        PipelineStateQ& pipe_w_q,
        PipelineState& pipe_w_k,
        PipelineState& pipe_w_v
    ) {
        if (cute::elect_one_sync()) {
            pipeline_q.producer_tail(pipe_w_q);
            pipeline_k.producer_tail(pipe_w_k);
            pipeline_v.producer_tail(pipe_w_v);
        }
    }

    template <typename SharedStorage, typename FrgTensorO, typename SoftmaxT>
    CUTLASS_DEVICE void mma(
        Params const& mp,
        MainloopPipelineQ pipeline_q,
        MainloopPipeline pipeline_k,
        MainloopPipeline pipeline_v,
        PipelineStateQ& pipe_r_q,
        PipelineState& pipe_r_k,
        PipelineState& pipe_r_v,
        FrgTensorO& tOrO_store,
        SoftmaxT& softmax_fused,
        int n_block_count,
        int thread_idx,
        int m_block,
        SharedStorage& ss
    ) {
        static constexpr int kBlockM = get<0>(TileShape_MNK{});
        static constexpr int kBlockN = get<1>(TileShape_MNK{});

        Tensor sQ = make_tensor(make_smem_ptr(ss.smem_q.begin()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(ss.smem_k.begin()), SmemLayoutK{});
        Tensor sVt = make_tensor(make_smem_ptr(ss.smem_v.begin()), SmemLayoutVt{});
        Tensor sDS = make_tensor(make_smem_ptr(ss.smem_ds.begin()), SmemLayoutDS{});
        Tensor sSFQ = make_tensor(make_smem_ptr(ss.smem_SFQ.begin()), SmemLayoutSFQ{});
        Tensor sSFK = make_tensor(make_smem_ptr(ss.smem_SFK.begin()), SmemLayoutSFK{});
        Tensor sSFVt = make_tensor(make_smem_ptr(ss.smem_SFV.begin()), SmemLayoutSFVt{});

        TiledMmaQK tiled_mma_qk;
        TiledMmaPV tiled_mma_pv;
        auto thr_qk = tiled_mma_qk.get_thread_slice(thread_idx);
        auto thr_pv = tiled_mma_pv.get_thread_slice(thread_idx);

        Tensor tSrQ = thr_qk.partition_fragment_A(sQ);
        Tensor tSrK = thr_qk.partition_fragment_B(sK(_, _, Int<0>{}));
        Tensor tOrVt = thr_pv.partition_fragment_B(sVt(_, _, Int<0>{}));
        Tensor tOrP = make_tensor_like<Element>(LayoutP{});
        Tensor tSrSFQ = partition_fragment_SFA(sSFQ, thr_qk);
        Tensor tSrSFK = partition_fragment_SFB(sSFK(_, _, Int<0>{}), thr_qk);
        Tensor tOrSFVt = partition_fragment_SFB(sSFVt(_, _, Int<0>{}), thr_pv);
        Tensor tOrSFP = make_tensor<ElementSF>(LayoutSFP{});

        auto copy_Q = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_qk);
        auto thr_copy_Q = copy_Q.get_thread_slice(thread_idx);
        Tensor tSsQ = thr_copy_Q.partition_S(as_position_independent_swizzle_tensor(sQ));
        Tensor tSrQ_v = thr_copy_Q.retile_D(tSrQ);

        auto copy_K = make_tiled_copy_B(SmemCopyAtomKV{}, tiled_mma_qk);
        auto thr_copy_K = copy_K.get_thread_slice(thread_idx);
        Tensor tSsK = thr_copy_K.partition_S(as_position_independent_swizzle_tensor(sK));
        Tensor tSrK_v = thr_copy_K.retile_D(tSrK);

        auto copy_V = make_tiled_copy_B(SmemCopyAtomKV{}, tiled_mma_pv);
        auto thr_copy_V = copy_V.get_thread_slice(thread_idx);
        Tensor tOsVt = thr_copy_V.partition_S(as_position_independent_swizzle_tensor(sVt));
        Tensor tOrVt_v = thr_copy_V.retile_D(tOrVt);

        auto ts_mnk = tile_shape(tiled_mma_qk);
        auto copy_SFQ = make_tiled_copy_impl(SmemCopyAtomSF{}, get_layoutSFA_TV(tiled_mma_qk), make_shape(size<0>(ts_mnk), size<2>(ts_mnk)));
        auto thr_SFQ = copy_SFQ.get_thread_slice(thread_idx);
        Tensor tSsSFQ = thr_SFQ.partition_S(as_position_independent_swizzle_tensor(sSFQ));
        Tensor tSrSFQ_v = thr_SFQ.retile_D(tSrSFQ);

        auto copy_SFK = make_tiled_copy_impl(SmemCopyAtomSF{}, get_layoutSFB_TV(tiled_mma_qk), make_shape(size<1>(ts_mnk), size<2>(ts_mnk)));
        auto thr_SFK = copy_SFK.get_thread_slice(thread_idx);
        Tensor tSsSFK = thr_SFK.partition_S(as_position_independent_swizzle_tensor(sSFK));
        Tensor tSrSFK_v = thr_SFK.retile_D(tSrSFK);

        auto copy_SFV = make_tiled_copy_impl(SmemCopyAtomSF{}, get_layoutSFB_TV(tiled_mma_pv), make_shape(size<1>(ts_mnk), size<2>(ts_mnk)));
        auto thr_SFV = copy_SFV.get_thread_slice(thread_idx);
        Tensor tOsSFVt = thr_SFV.partition_S(as_position_independent_swizzle_tensor(sSFVt));
        Tensor tOrSFVt_v = thr_SFV.retile_D(tOrSFVt);

        auto wait_p = [](auto& pipe, auto& st) {
            auto tok = pipe.consumer_try_wait(st);
            pipe.consumer_wait(st, tok);
        };

        auto copy_k_blk = [&](auto bid) {
            copy(copy_K, tSsK(_, _, bid, pipe_r_k.index()), tSrK_v(_, _, bid));
            copy(copy_SFK, tSsSFK(_, _, bid, pipe_r_k.index()), tSrSFK_v(_, _, bid));
        };
        auto copy_v_blk = [&](auto bid) {
            copy(copy_V, tOsVt(_, _, bid, pipe_r_v.index()), tOrVt_v(_, _, bid));
            copy(copy_SFV, tOsSFVt(_, _, bid, pipe_r_v.index()), tOrSFVt_v(_, _, bid));
        };
        auto add_delta_s = [&](auto& acc) {
            auto ds_f4 = recast<float4>(sDS(_, _, pipe_r_k.index()));
            auto acc_f4 = recast<float4>(acc);
            int quad_id = (threadIdx.x % 4) * 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int num = quad_id + i * 8;
                float4 d0 = ds_f4(make_coord(_0{}, _0{}), make_coord(num, _0{}));
                float4 d1 = ds_f4(make_coord(_0{}, _0{}), make_coord(num + 1, _0{}));
                acc_f4(make_coord(make_coord(_0{}, _0{}), _0{}), _0{}, i) = d0;
                acc_f4(make_coord(make_coord(_0{}, _0{}), _1{}), _0{}, i) = d0;
                acc_f4(make_coord(make_coord(_0{}, _1{}), _0{}), _0{}, i) = d1;
                acc_f4(make_coord(make_coord(_0{}, _1{}), _1{}), _0{}, i) = d1;
            }
        };

        wait_p(pipeline_q, pipe_r_q);
        copy(copy_Q, tSsQ, tSrQ_v);
        copy(copy_SFQ, tSsSFQ, tSrSFQ_v);
        pipeline_q.consumer_release(pipe_r_q);
        ++pipe_r_q;

        Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
        Tensor tSrS_conv = make_tensor(tSrS.data(), convert_to_conversion_layout(tSrS.layout()));
        Tensor AbsMaxP = make_tensor_like<float>(
            make_layout(shape(group<1, 4>(flatten(tSrS_conv.layout()(make_coord(_0{}, _), _, _)))))
        );

        auto quantize_p = [&](auto mma_k, auto acc_conv_view) {
            Tensor amax_k = AbsMaxP(_, make_coord(_, _, mma_k));
            Tensor acc_k = acc_conv_view(_, _, mma_k);
            Tensor SFP = make_tensor_like<cutlass::float_ue4m3_t>(amax_k.layout());
            Tensor SFP_u32 = recast<uint32_t>(SFP);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(amax_k); i += 4) {
                packed_float_to_ue4m3(amax_k(i), amax_k(i + 1), amax_k(i + 2), amax_k(i + 3), SFP_u32(i / 4));
            }
            int const quad_id = threadIdx.x & 3;
            uint32_t mask = (0xFF00FFu) << ((quad_id & 1) * 8);
            Tensor tOrSFP_u32 = recast<uint32_t>(tOrSFP(_, _, mma_k));
            Tensor tOrP_u32 = recast<uint32_t>(tOrP(_, _, mma_k));

            CUTLASS_PRAGMA_UNROLL
            for (int mma_m = 0; mma_m < size<1>(tOrP); ++mma_m) {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < 4; ++i) {
                    packed_float_to_e2m1(
                        acc_k(make_coord(_0{}, i), mma_m),
                        acc_k(make_coord(_1{}, i), mma_m),
                        acc_k(make_coord(_2{}, i), mma_m),
                        acc_k(make_coord(_3{}, i), mma_m),
                        acc_k(make_coord(_4{}, i), mma_m),
                        acc_k(make_coord(_5{}, i), mma_m),
                        acc_k(make_coord(_6{}, i), mma_m),
                        acc_k(make_coord(_7{}, i), mma_m),
                        tOrP_u32(i, mma_m)
                    );
                }
                uint32_t local_sfp = SFP_u32(_0{}, _0{}, mma_m);
                uint32_t peer_sfp = __shfl_xor_sync(0xffffffffu, local_sfp, 2);
                tOrSFP_u32(_0{}, mma_m) = ((quad_id & 1) == 0)
                    ? ((local_sfp & mask) | ((peer_sfp & mask) << 8))
                    : ((peer_sfp & mask) | ((local_sfp & mask) >> 8));
            }
        };

        int const unpad_q = mp.unpadded_seqlen_q;
        int const unpad_k = mp.unpadded_seqlen_k;
        auto col_limit_causal = [&](int row_in_tile, int nb) {
            return (m_block * kBlockM + row_in_tile) + 1 + unpad_k - nb * kBlockN - unpad_q;
        };

        auto unpermute_col = [](int raw_c) {
            int r32 = raw_c & 31;
            return (raw_c & ~31) + (r32 >> 3) * 2 + ((r32 & 7) >> 1) * 8 + (r32 & 1);
        };

        int n_block = n_block_count - 1;

        // First tile (rightmost boundary / causal tile).
        wait_p(pipeline_k, pipe_r_k);
        copy_k_blk(_0{});
        add_delta_s(tSrS);
        CUTLASS_PRAGMA_UNROLL
        for (int kb = 0; kb < size<2>(tSrQ); ++kb) {
            cute::gemm(tiled_mma_qk, make_zip_tensor(tSrQ(_, _, kb), tSrSFQ(_, _, kb)),
                       make_zip_tensor(tSrK(_, _, kb), tSrSFK(_, _, kb)), tSrS);
            if (kb < size<2>(tSrQ) - 1) {
                copy_k_blk(kb + 1);
            } else {
                pipeline_k.consumer_release(pipe_r_k);
                ++pipe_r_k;
            }
        }
        {
            Tensor cS = cute::make_identity_tensor(select<0, 1>(TileShape_MNK{}));
            Tensor tScS = thr_qk.partition_C(cS);
            const int valid_k_in_blk = unpad_k - n_block * kBlockN;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(tSrS); ++i) {
                int col = unpermute_col(int(get<1>(tScS(i))));
                if constexpr (!Is_causal) {
                    if (col >= valid_k_in_blk) {
                        tSrS(i) = -INFINITY;
                    }
                } else {
                    int lim = std::min(valid_k_in_blk, col_limit_causal(int(get<0>(tScS(i))), n_block));
                    if (col >= lim) {
                        tSrS(i) = -INFINITY;
                    }
                }
            }
        }
        softmax_fused.template online_softmax_with_quant<true, true>(tSrS, AbsMaxP, mp.softmax_scale_log2);
        clear(tOrO_store);
        wait_p(pipeline_v, pipe_r_v);
        copy_v_blk(_0{});
        quantize_p(_0{}, tSrS_conv);
        CUTLASS_PRAGMA_UNROLL
        for (int vb = 0; vb < size<2>(tOrP); ++vb) {
            cute::gemm(tiled_mma_pv, make_zip_tensor(tOrP(_, _, vb), tOrSFP(_, _, vb)),
                       make_zip_tensor(tOrVt(_, _, vb), tOrSFVt(_, _, vb)), tOrO_store);
            if (vb < size<2>(tOrP) - 1) {
                copy_v_blk(vb + 1);
                quantize_p(vb + 1, tSrS_conv);
            } else {
                pipeline_v.consumer_release(pipe_r_v);
                ++pipe_r_v;
            }
        }

        --n_block;
        if constexpr (Is_causal) {
            constexpr int kExtraMaskSteps = cute::ceil_div(kBlockM, kBlockN);
            for (int ms = 0; ms < kExtraMaskSteps && n_block >= 0; ++ms, --n_block) {
                Tensor tSrS_m = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                Tensor tSrS_m_conv = make_tensor(tSrS_m.data(), convert_to_conversion_layout(tSrS_m.layout()));
                wait_p(pipeline_k, pipe_r_k);
                copy_k_blk(_0{});
                add_delta_s(tSrS_m);
                CUTLASS_PRAGMA_UNROLL
                for (int kb = 0; kb < size<2>(tSrQ); ++kb) {
                    cute::gemm(tiled_mma_qk, make_zip_tensor(tSrQ(_, _, kb), tSrSFQ(_, _, kb)),
                               make_zip_tensor(tSrK(_, _, kb), tSrSFK(_, _, kb)), tSrS_m);
                    if (kb < size<2>(tSrQ) - 1) {
                        copy_k_blk(kb + 1);
                    } else {
                        pipeline_k.consumer_release(pipe_r_k);
                        ++pipe_r_k;
                    }
                }
                Tensor cS = cute::make_identity_tensor(select<0, 1>(TileShape_MNK{}));
                Tensor tScS = thr_qk.partition_C(cS);
                const int valid_k_in_blk = unpad_k - n_block * kBlockN;
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < size(tSrS_m); ++i) {
                    int lim = std::min(valid_k_in_blk, col_limit_causal(int(get<0>(tScS(i))), n_block));
                    if (unpermute_col(int(get<1>(tScS(i)))) >= lim) {
                        tSrS_m(i) = -INFINITY;
                    }
                }
                softmax_fused.template online_softmax_with_quant<false, true>(tSrS_m, AbsMaxP, mp.softmax_scale_log2);
                Tensor tOrO_tmp = make_fragment_like(tOrO_store);
                clear(tOrO_tmp);
                wait_p(pipeline_v, pipe_r_v);
                copy_v_blk(_0{});
                quantize_p(_0{}, tSrS_m_conv);
                CUTLASS_PRAGMA_UNROLL
                for (int vb = 0; vb < size<2>(tOrP); ++vb) {
                    cute::gemm(tiled_mma_pv, make_zip_tensor(tOrP(_, _, vb), tOrSFP(_, _, vb)),
                               make_zip_tensor(tOrVt(_, _, vb), tOrSFVt(_, _, vb)), tOrO_tmp);
                    if (vb < size<2>(tOrP) - 1) {
                        copy_v_blk(vb + 1);
                        quantize_p(vb + 1, tSrS_m_conv);
                    } else {
                        pipeline_v.consumer_release(pipe_r_v);
                        ++pipe_r_v;
                    }
                }
                softmax_fused.rescale_o(tOrO_store, tOrO_tmp);
            }
        }

        // Unmasked interior tiles.
        #pragma unroll 1
        for (; n_block >= 0; --n_block) {
            Tensor tSrS_u = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
            Tensor tSrS_u_conv = make_tensor(tSrS_u.data(), convert_to_conversion_layout(tSrS_u.layout()));
            wait_p(pipeline_k, pipe_r_k);
            copy_k_blk(_0{});
            add_delta_s(tSrS_u);
            CUTLASS_PRAGMA_UNROLL
            for (int kb = 0; kb < size<2>(tSrQ); ++kb) {
                cute::gemm(tiled_mma_qk, make_zip_tensor(tSrQ(_, _, kb), tSrSFQ(_, _, kb)),
                           make_zip_tensor(tSrK(_, _, kb), tSrSFK(_, _, kb)), tSrS_u);
                if (kb < size<2>(tSrQ) - 1) {
                    copy_k_blk(kb + 1);
                } else {
                    pipeline_k.consumer_release(pipe_r_k);
                    ++pipe_r_k;
                }
            }
            softmax_fused.template online_softmax_with_quant<false, false>(tSrS_u, AbsMaxP, mp.softmax_scale_log2);
            Tensor tOrO_tmp = make_fragment_like(tOrO_store);
            clear(tOrO_tmp);
            wait_p(pipeline_v, pipe_r_v);
            copy_v_blk(_0{});
            quantize_p(_0{}, tSrS_u_conv);
            CUTLASS_PRAGMA_UNROLL
            for (int vb = 0; vb < size<2>(tOrP); ++vb) {
                cute::gemm(tiled_mma_pv, make_zip_tensor(tOrP(_, _, vb), tOrSFP(_, _, vb)),
                           make_zip_tensor(tOrVt(_, _, vb), tOrSFVt(_, _, vb)), tOrO_tmp);
                if (vb < size<2>(tOrP) - 1) {
                    copy_v_blk(vb + 1);
                    quantize_p(vb + 1, tSrS_u_conv);
                } else {
                    pipeline_v.consumer_release(pipe_r_v);
                    ++pipe_r_v;
                }
            }
            softmax_fused.rescale_o(tOrO_store, tOrO_tmp);
        }
        softmax_fused.finalize(tOrO_store);
    }
};

template <typename Ktraits>
struct CollectiveEpilogueFwd {
    using Element = typename Ktraits::ElementOut;
    static constexpr int kBlockM = Ktraits::kBlockM;
    static constexpr int kBlockN = Ktraits::kBlockN;
    static constexpr int kHeadDim = Ktraits::kHeadDim;
    using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    static constexpr int kNThreads = Ktraits::kNThreads;
    static constexpr int NumMmaThreads = kNThreads - cutlass::NumThreadsPerWarpGroup;

    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kHeadDim / kGmemElemsPerLoad;
    using GmemLayoutAtom = Layout<
        Shape<Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
        Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyO = decltype(make_tiled_copy(
        Copy_Atom<DefaultCopy, Element>{},
        GmemLayoutAtom{},
        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));

    using SmemLayoutO = typename Ktraits::SmemLayoutO;
    using SmemCopyAtomO = Copy_Atom<SM90_U32x2_STSM_N, Element>;
    using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
    using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t>;

    using TMA_O = decltype(make_tma_copy(
        SM90_TMA_STORE{},
        make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), repeat_like(StrideO{}, int32_t(0)), StrideO{}),
        SmemLayoutO{}, select<0, 2>(TileShape_MNK{}), _1{}));

    struct Arguments {
        Element* ptr_O;
        ShapeO const shape_O;
        StrideO const stride_O;
    };

    struct Params {
        Element* ptr_O;
        ShapeO shape_O;
        StrideO stride_O;
        TMA_O tma_store_O;
    };

    static Params to_underlying_arguments(Arguments const& args) {
        Tensor mO = make_tensor(make_gmem_ptr(args.ptr_O), args.shape_O, args.stride_O);
        TMA_O tma_o = make_tma_copy(SM90_TMA_STORE{}, mO, SmemLayoutO{}, select<0, 2>(TileShape_MNK{}), _1{});
        return {args.ptr_O, args.shape_O, args.stride_O, tma_o};
    }

    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& ep) {
        cute::prefetch_tma_descriptor(ep.tma_store_O.get_tma_descriptor());
    }

    template <typename SharedStorage, typename FrgTensorO, typename TiledMma>
    CUTLASS_DEVICE void mma_store(SharedStorage& ss, TiledMma tiled_mma, FrgTensorO const& tOrO, int thread_idx) {
        Tensor sO = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(ss.smem_o.begin()), SmemLayoutO{}));
        auto copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
        auto thr_O = copy_O.get_thread_slice(thread_idx);
        constexpr int numel = decltype(size(tOrO))::value;
        cutlass::NumericArrayConverter<Element, float, numel> conv;
        auto frag = conv(*reinterpret_cast<const cutlass::Array<float, numel>*>(tOrO.data()));
        auto tOrO_out = make_tensor(make_rmem_ptr<Element>(&frag), tOrO.layout());
        cute::copy(copy_O, thr_O.retile_S(tOrO_out), thr_O.partition_D(sO));
        cutlass::arch::fence_view_async_shared();
    }

    template <typename SharedStorage, typename WorkTileInfo, typename SchedulerParams>
    CUTLASS_DEVICE void tma_store(
        SharedStorage& ss,
        Params const& ep,
        WorkTileInfo wti,
        SchedulerParams const& sp
    ) {
        auto [m_block, bidh, bidb] = wti.get_block_coord(sp);
        Tensor sO = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(ss.smem_o.begin()), SmemLayoutO{}));
        Tensor mO = ep.tma_store_O.get_tma_tensor(ep.shape_O);
        Tensor gO = local_tile(mO(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        auto bto = ep.tma_store_O.get_slice(_0{});
        cute::copy(ep.tma_store_O, bto.partition_S(sO), bto.partition_D(gO));
        tma_store_arrive();
    }

    CUTLASS_DEVICE void store_tail() {
        tma_store_wait<0>();
    }

    CUTLASS_DEVICE void store_zero(
        Params const& ep,
        int thread_idx,
        cute::tuple<int32_t, int32_t, int32_t> const& block_coord
    ) {
        auto [m_block, bidh, bidb] = block_coord;
        Tensor mO = make_tensor(make_gmem_ptr(ep.ptr_O), ep.shape_O, ep.stride_O);
        Tensor gO = local_tile(mO(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        GmemTiledCopyO copy_O;
        auto thr_O = copy_O.get_thread_slice(thread_idx);
        Tensor tOgO = thr_O.partition_D(gO);
        Tensor tOrO = make_fragment_like(tOgO);
        clear(tOrO);
        Tensor cO = cute::make_identity_tensor(select<0, 2>(TileShape_MNK{}));
        Tensor tOcO = thr_O.partition_D(cO);
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) {
            tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(ep.shape_O);
        }
        predicated_copy<false, false, false, false>(
            copy_O, tOrO, tOgO, tOcO, tOpO, get<0>(ep.shape_O) - m_block * kBlockM
        );
    }
};

template <typename Ktraits, bool Is_causal, typename TileScheduler>
__global__ void __launch_bounds__(Ktraits::kNThreads, 1)
sage3_compute_attn_ws_kernel(
    CUTE_GRID_CONSTANT typename CollectiveMainloopFwd<Ktraits, Is_causal>::Params const mainloop_params,
    CUTE_GRID_CONSTANT typename CollectiveEpilogueFwd<Ktraits>::Params const epilogue_params,
    CUTE_GRID_CONSTANT typename TileScheduler::Params const scheduler_params
) {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)))
    using TileShape_MNK = typename Ktraits::TileShape_MNK;
    using ClusterShape = typename Ktraits::ClusterShape_MNK;
    static constexpr int NumMmaThreads = size(typename Ktraits::TiledMmaQK{});
    static constexpr int NumCopyThreads = cutlass::NumThreadsPerWarpGroup;
    static constexpr int kBlockM = Ktraits::kBlockM;

    using CollectiveMainloop = CollectiveMainloopFwd<Ktraits, Is_causal>;
    using CollectiveEpilogue = CollectiveEpilogueFwd<Ktraits>;
    using MainloopPipeline = typename Ktraits::MainloopPipeline;
    using PipelineState = typename Ktraits::PipelineState;
    using MainloopPipelineQ = typename Ktraits::MainloopPipelineQ;
    using PipelineStateQ = typename Ktraits::PipelineStateQ;
    using EpilogueBarrier = typename Ktraits::EpilogueBarrier;

    extern __shared__ char shared_memory[];
    auto& ss = *reinterpret_cast<typename Ktraits::SharedStorage*>(shared_memory);

    int const lane_predicate = cute::elect_one_sync();
    int const warp_idx = cutlass::canonical_warp_idx_sync();
    int const warp_group_idx = cutlass::canonical_warp_group_idx();
    int const wg_tid = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
    int const warp_in_wg = warp_idx % cutlass::NumWarpsPerWarpGroup;
    bool const is_producer = (warp_group_idx == 0);

    if (warp_idx == 0 && lane_predicate) {
        CollectiveMainloop::prefetch_tma_descriptors(mainloop_params);
        CollectiveEpilogue::prefetch_tma_descriptors(epilogue_params);
    }

    typename MainloopPipeline::Params pp_v;
    pp_v.transaction_bytes = CollectiveMainloop::TmaTransactionBytesV;
    pp_v.role = is_producer ? MainloopPipeline::ThreadCategory::Producer : MainloopPipeline::ThreadCategory::Consumer;
    pp_v.is_leader = (wg_tid == 0);
    pp_v.num_consumers = NumMmaThreads;

    typename MainloopPipeline::Params pp_k;
    pp_k.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
    pp_k.role = is_producer ? MainloopPipeline::ThreadCategory::Producer : MainloopPipeline::ThreadCategory::Consumer;
    pp_k.is_leader = (wg_tid == 0);
    pp_k.num_consumers = NumMmaThreads;

    typename MainloopPipelineQ::Params pp_q;
    pp_q.transaction_bytes = CollectiveMainloop::TmaTransactionBytesQ;
    pp_q.role = is_producer ? MainloopPipelineQ::ThreadCategory::Producer : MainloopPipelineQ::ThreadCategory::Consumer;
    pp_q.is_leader = (wg_tid == 0);
    pp_q.num_consumers = NumMmaThreads;

    MainloopPipelineQ pipeline_q(ss.pipeline_q, pp_q, ClusterShape{});
    MainloopPipeline pipeline_k(ss.pipeline_k, pp_k, ClusterShape{});
    MainloopPipeline pipeline_v(ss.pipeline_v, pp_v, ClusterShape{});

    uint32_t epi_groups[2] = {cutlass::NumThreadsPerWarp, NumMmaThreads};
    typename EpilogueBarrier::Params pp_epi;
    pp_epi.group_id = is_producer ? 1u : 0u;
    pp_epi.group_size_list = epi_groups;
    EpilogueBarrier barrier_o(ss.barrier_o, pp_epi);

    CollectiveMainloop mainloop;
    CollectiveEpilogue epilogue;
    __syncthreads();

    if (is_producer) {
        cutlass::arch::warpgroup_reg_dealloc<24>();
        TileScheduler scheduler;
        if (warp_in_wg == 0) {
            PipelineStateQ pw_q = cutlass::make_producer_start_state<MainloopPipelineQ>();
            PipelineState pw_k = cutlass::make_producer_start_state<MainloopPipeline>();
            PipelineState pw_v = cutlass::make_producer_start_state<MainloopPipeline>();
            for (auto wti = scheduler.get_initial_work(); wti.is_valid(scheduler_params); wti = scheduler.get_next_work(scheduler_params, wti)) {
                mainloop.load(mainloop_params, scheduler_params, pipeline_q, pipeline_k, pipeline_v, pw_q, pw_k, pw_v, ss, wti);
            }
            mainloop.load_tail(pipeline_q, pipeline_k, pipeline_v, pw_q, pw_k, pw_v);
        } else if (warp_in_wg == 1) {
            for (auto wti = scheduler.get_initial_work(); wti.is_valid(scheduler_params); wti = scheduler.get_next_work(scheduler_params, wti)) {
                auto [m_block, bidh, bidb] = wti.get_block_coord(scheduler_params);
                (void)bidh; (void)bidb;
                int n_block_max = mainloop.get_n_block_max(mainloop_params, m_block);
                if (Is_causal && n_block_max <= 0) {
                    continue;
                }
                barrier_o.wait();
                if (lane_predicate) {
                    epilogue.tma_store(ss, epilogue_params, wti, scheduler_params);
                    epilogue.store_tail();
                }
                __syncwarp();
                barrier_o.arrive();
            }
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<232>();
        typename Ktraits::TiledMmaPV tiled_mma_pv;
        TileScheduler scheduler;
        PipelineState pr_k, pr_v;
        PipelineStateQ pr_q;

        CUTLASS_PRAGMA_NO_UNROLL
        for (auto wti = scheduler.get_initial_work(); wti.is_valid(scheduler_params); wti = scheduler.get_next_work(scheduler_params, wti)) {
            Tensor tOrO = partition_fragment_C(tiled_mma_pv, select<0, 2>(TileShape_MNK{}));
            SoftmaxFused<2 * (2 * kBlockM / NumMmaThreads)> softmax_fused;
            auto block_coord = wti.get_block_coord(scheduler_params);
            auto [m_block, bidh, bidb] = block_coord;
            (void)bidh; (void)bidb;

            int n_block_max = mainloop.get_n_block_max(mainloop_params, m_block);
            if (Is_causal && n_block_max <= 0) {
                epilogue.store_zero(epilogue_params, threadIdx.x - NumCopyThreads, block_coord);
                continue;
            }

            mainloop.mma(mainloop_params, pipeline_q, pipeline_k, pipeline_v, pr_q, pr_k, pr_v,
                         tOrO, softmax_fused, n_block_max, threadIdx.x - NumCopyThreads, m_block, ss);
            barrier_o.wait();
            epilogue.mma_store(ss, tiled_mma_pv, tOrO, threadIdx.x - NumCopyThreads);
            barrier_o.arrive();
        }
    }
#else
    (void)mainloop_params;
    (void)epilogue_params;
    (void)scheduler_params;
#endif
}

} // namespace dk_sage3

#endif // defined(DK_HAVE_SM120A_FP4) && defined(COMFY_HAVE_CUTLASS)
