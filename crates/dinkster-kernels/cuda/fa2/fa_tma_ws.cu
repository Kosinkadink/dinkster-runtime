// SPDX-License-Identifier: Apache-2.0
// Native Hopper/Blackwell (sm_90 / sm_120) TMA + Warp-Specialized BF16/FP16 FMHA.
// Uses hardware 4D TMA (cp.async.bulk.tensor / st.async.bulk.tensor) with a 12-warp
// warp-specialized producer/consumer schedule (reg_dealloc<24> on the TMA producer
// warp group, reg_alloc<232> on the two MMA/softmax consumer warp groups) and zero
// external library dependencies.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

#ifdef COMFY_HAVE_CUTLASS
#include "cute/tensor.hpp"
#include "cute/atom/mma_traits_sm90_gmma.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/reg_reconfig.h"
#include "cutlass/pipeline/pipeline.hpp"

namespace dk_tma_ws {

using namespace cute;

constexpr float kLog2e = 1.4426950408889634074f;

__forceinline__ __device__ float fast_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <typename Layout>
__forceinline__ __device__ auto acc_to_rowcol(Layout acc_layout) {
    static_assert(decltype(size<0>(acc_layout))::value == 4);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(acc_layout, Shape<_2>{});
    return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
}

template <typename Layout>
__forceinline__ __device__ auto acc_to_aregs_m16n8k16(Layout acc_layout) {
    using X = Underscore;
    static_assert(decltype(size<0>(acc_layout))::value == 4);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(acc_layout, Shape<X, X, _2>{});
    return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
}

template <typename ToType, typename Engine, typename Layout>
__forceinline__ __device__ auto convert_frag_type(Tensor<Engine, Layout> const& src) {
    using FromType = typename Engine::value_type;
    constexpr int kNumEl = decltype(size(src))::value;
    cutlass::NumericArrayConverter<ToType, FromType, kNumEl> conv;
    auto arr = conv(*reinterpret_cast<const cutlass::Array<FromType, kNumEl>*>(src.data()));
    return make_tensor(make_rmem_ptr<ToType>(&arr), src.layout());
}

template <int kHeadDim_, int kBlockM_, int kBlockN_, int kStages_, typename ElemType>
struct TmaWsTraits {
    using Element = ElemType;
    using ElementAccum = float;

    static constexpr int kHeadDim = kHeadDim_;
    static constexpr int kBlockM = kBlockM_;
    static constexpr int kBlockN = kBlockN_;
    static constexpr int kStages = kStages_;

    static constexpr int kNWarps = 12;
    static constexpr int kNThreads = kNWarps * 32;
    static constexpr int kNumCopyThreads = 128;
    static constexpr int kNumMmaThreads = 256;

    using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using ClusterShape_MNK = Shape<_1, _1, _1>;

    using MmaAtom = std::conditional_t<
        std::is_same_v<Element, cutlass::half_t>,
        MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>,
        MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>
    >;

    using TiledMma = TiledMMA<
        MmaAtom,
        Layout<Shape<_8, _1, _1>>,
        Tile<Int<128>, _16, _16>
    >;

    using SmemCopyAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
    using SmemCopyAtomTransposed = Copy_Atom<SM75_U16x8_LDSM_T, Element>;
    using SmemCopyAtomO = Copy_Atom<SM90_U32x4_STSM_N, Element>;

    using SmemLayoutAtom = std::conditional_t<
        (kHeadDim % 64 == 0),
        cute::GMMA::Layout_K_SW128_Atom<Element>,
        cute::GMMA::Layout_K_SW64_Atom<Element>
    >;

    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtom{}, Shape<Int<kBlockM>, Int<kHeadDim>>{}));
    using SmemLayoutO = SmemLayoutQ;

    using SmemLayoutK = decltype(tile_to_shape(
        SmemLayoutAtom{},
        Shape<Int<kBlockN>, Int<kHeadDim>, Int<kStages>>{}
    ));
    using SmemLayoutV = SmemLayoutK;

    using SmemLayoutKVSingle = decltype(tile_to_shape(SmemLayoutAtom{}, Shape<Int<kBlockN>, Int<kHeadDim>>{}));
    using SmemLayoutVtSingle = decltype(
        composition(SmemLayoutKVSingle{}, make_layout(Shape<Int<kHeadDim>, Int<kBlockN>>{}, GenRowMajor{}))
    );

    using MainloopPipelineQ = cutlass::PipelineTmaAsync<1>;
    using PipelineStateQ = cutlass::PipelineState<1>;
    using MainloopPipelineKV = cutlass::PipelineTmaAsync<kStages>;
    using PipelineStateKV = cutlass::PipelineState<kStages>;

    struct alignas(1024) SharedStorage {
        union {
            alignas(1024) cute::ArrayEngine<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
            alignas(1024) cute::ArrayEngine<Element, cute::cosize_v<SmemLayoutO>> smem_o;
        } qo;
        alignas(1024) cute::ArrayEngine<Element, cute::cosize_v<SmemLayoutK>> smem_k;
        alignas(1024) cute::ArrayEngine<Element, cute::cosize_v<SmemLayoutV>> smem_v;
        alignas(16) typename MainloopPipelineQ::SharedStorage pipeline_q;
        alignas(16) typename MainloopPipelineKV::SharedStorage pipeline_k;
        alignas(16) typename MainloopPipelineKV::SharedStorage pipeline_v;
    };
};

template <typename Ktraits>
struct TmaWsParams {
    using Element = typename Ktraits::Element;
    using TileShape_MNK = typename Ktraits::TileShape_MNK;
    using Shape4D = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
    using Stride4D = cute::Stride<int64_t, _1, int64_t, int64_t>;

    using TMA_Q = decltype(make_tma_copy(
        SM90_TMA_LOAD{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(Stride4D{}, int32_t(0)), Stride4D{}),
        typename Ktraits::SmemLayoutQ{},
        select<0, 2>(TileShape_MNK{}),
        _1{}
    ));
    using TMA_KV = decltype(make_tma_copy(
        SM90_TMA_LOAD{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(Stride4D{}, int32_t(0)), Stride4D{}),
        typename Ktraits::SmemLayoutKVSingle{},
        select<1, 2>(TileShape_MNK{}),
        _1{}
    ));
    using TMA_O = decltype(make_tma_copy(
        SM90_TMA_STORE{},
        make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), repeat_like(Stride4D{}, int32_t(0)), Stride4D{}),
        typename Ktraits::SmemLayoutO{},
        select<0, 2>(TileShape_MNK{}),
        _1{}
    ));

    Shape4D shape_Q;
    Shape4D shape_KV;
    Shape4D shape_O;
    TMA_Q tma_load_Q;
    TMA_KV tma_load_K;
    TMA_KV tma_load_V;
    TMA_O tma_store_O;
    int32_t h_h_k_ratio;
    float scale_softmax_log2;

    static constexpr uint32_t kTmaBytesQ = static_cast<uint32_t>(
        size(typename Ktraits::SmemLayoutQ{}) * sizeof(Element)
    );
    static constexpr uint32_t kTmaBytesKV = static_cast<uint32_t>(
        size(typename Ktraits::SmemLayoutKVSingle{}) * sizeof(Element)
    );
};

template <typename Ktraits, bool IsCausal>
__global__ void __launch_bounds__(Ktraits::kNThreads, 1)
fa_tma_ws_fwd_kernel(CUTE_GRID_CONSTANT TmaWsParams<Ktraits> const params) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUTE_ARCH_TMA_SM90_ENABLED)
    using Element = typename Ktraits::Element;
    using TileShape_MNK = typename Ktraits::TileShape_MNK;
    using ClusterShape = typename Ktraits::ClusterShape_MNK;
    using MainloopPipelineQ = typename Ktraits::MainloopPipelineQ;
    using PipelineStateQ = typename Ktraits::PipelineStateQ;
    using MainloopPipelineKV = typename Ktraits::MainloopPipelineKV;
    using PipelineStateKV = typename Ktraits::PipelineStateKV;

    static constexpr int kBlockM = Ktraits::kBlockM;
    static constexpr int kBlockN = Ktraits::kBlockN;
    static constexpr int kHeadDim = Ktraits::kHeadDim;
    static constexpr int kNumCopyThreads = Ktraits::kNumCopyThreads;
    static constexpr int kNumMmaThreads = Ktraits::kNumMmaThreads;

    const int m_block = int(blockIdx.x);
    const int bidh = int(blockIdx.y);
    const int bidb = int(blockIdx.z);
    const int bidh_kv = bidh / params.h_h_k_ratio;

    const int seqlen_q = get<0>(params.shape_Q);
    const int seqlen_k = get<0>(params.shape_KV);

    int n_block_max = cute::ceil_div(seqlen_k, kBlockN);
    if constexpr (IsCausal) {
        n_block_max = std::min(
            n_block_max,
            cute::ceil_div((m_block + 1) * kBlockM + seqlen_k - seqlen_q, kBlockN)
        );
    }

    extern __shared__ char smem_raw[];
    auto& shared_storage = *reinterpret_cast<typename Ktraits::SharedStorage*>(smem_raw);

    const int lane_predicate = cute::elect_one_sync();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int warp_group_idx = cutlass::canonical_warp_group_idx();
    const int wg_tid = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
    const bool is_producer = (warp_group_idx == 0);

    if (warp_idx == 0 && lane_predicate) {
        cute::prefetch_tma_descriptor(params.tma_load_Q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_load_K.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_load_V.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_store_O.get_tma_descriptor());
    }

    typename MainloopPipelineQ::Params pipe_params_q;
    pipe_params_q.transaction_bytes = TmaWsParams<Ktraits>::kTmaBytesQ;
    pipe_params_q.role = is_producer ? MainloopPipelineQ::ThreadCategory::Producer
                                     : MainloopPipelineQ::ThreadCategory::Consumer;
    pipe_params_q.is_leader = (wg_tid == 0);
    pipe_params_q.num_consumers = kNumMmaThreads;

    typename MainloopPipelineKV::Params pipe_params_kv;
    pipe_params_kv.transaction_bytes = TmaWsParams<Ktraits>::kTmaBytesKV;
    pipe_params_kv.role = is_producer ? MainloopPipelineKV::ThreadCategory::Producer
                                      : MainloopPipelineKV::ThreadCategory::Consumer;
    pipe_params_kv.is_leader = (wg_tid == 0);
    pipe_params_kv.num_consumers = kNumMmaThreads;

    MainloopPipelineQ pipeline_q(shared_storage.pipeline_q, pipe_params_q, ClusterShape{});
    MainloopPipelineKV pipeline_k(shared_storage.pipeline_k, pipe_params_kv, ClusterShape{});
    MainloopPipelineKV pipeline_v(shared_storage.pipeline_v, pipe_params_kv, ClusterShape{});
    __syncthreads();

    if (n_block_max <= 0) {
        // Entire tile is masked out by causal attention: store zeros via TMA.
        if (!is_producer) {
            const int mma_tid = threadIdx.x - kNumCopyThreads;
            Element* smem_o_ptr = shared_storage.qo.smem_o.begin();
            for (int idx = mma_tid; idx < kBlockM * kHeadDim; idx += kNumMmaThreads) {
                smem_o_ptr[idx] = Element(0);
            }
            cutlass::arch::fence_view_async_shared();
            cutlass::arch::NamedBarrier::sync(kNumMmaThreads, 1);
            if (mma_tid == 0) {
                Tensor sO = make_tensor(make_smem_ptr(shared_storage.qo.smem_o.begin()), typename Ktraits::SmemLayoutO{});
                Tensor mO = params.tma_store_O.get_tma_tensor(params.shape_O);
                Tensor gO = local_tile(mO(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
                auto btma_o = params.tma_store_O.get_slice(_0{});
                cute::copy(params.tma_store_O, btma_o.partition_S(sO), btma_o.partition_D(gO));
                cute::tma_store_arrive();
                cute::tma_store_wait<0>();
            }
        }
        return;
    }

    if (is_producer) {
        cutlass::arch::warpgroup_reg_dealloc<24>();
        if (warp_idx == 0 && lane_predicate) {
            PipelineStateQ pipe_w_q = cutlass::make_producer_start_state<MainloopPipelineQ>();
            PipelineStateKV pipe_w_k = cutlass::make_producer_start_state<MainloopPipelineKV>();
            PipelineStateKV pipe_w_v = cutlass::make_producer_start_state<MainloopPipelineKV>();

            Tensor sQ = make_tensor(make_smem_ptr(shared_storage.qo.smem_q.begin()), typename Ktraits::SmemLayoutQ{});
            Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.begin()), typename Ktraits::SmemLayoutK{});
            Tensor sV = make_tensor(make_smem_ptr(shared_storage.smem_v.begin()), typename Ktraits::SmemLayoutV{});

            Tensor mQ = params.tma_load_Q.get_tma_tensor(params.shape_Q);
            Tensor mK = params.tma_load_K.get_tma_tensor(params.shape_KV);
            Tensor mV = params.tma_load_V.get_tma_tensor(params.shape_KV);

            Tensor gQ = local_tile(mQ(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
            Tensor gK = local_tile(mK(_, _, bidh_kv, bidb), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
            Tensor gV = local_tile(mV(_, _, bidh_kv, bidb), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));

            auto btma_q = params.tma_load_Q.get_slice(_0{});
            Tensor tQgQ = btma_q.partition_S(gQ);
            Tensor tQsQ = btma_q.partition_D(sQ);

            auto btma_k = params.tma_load_K.get_slice(_0{});
            Tensor tKgK = group_modes<0, 3>(btma_k.partition_S(gK));
            Tensor tKsK = group_modes<0, 3>(btma_k.partition_D(sK));

            auto btma_v = params.tma_load_V.get_slice(_0{});
            Tensor tVgV = group_modes<0, 3>(btma_v.partition_S(gV));
            Tensor tVsV = group_modes<0, 3>(btma_v.partition_D(sV));

            pipeline_q.producer_acquire(pipe_w_q);
            cute::copy(params.tma_load_Q.with(*pipeline_q.producer_get_barrier(pipe_w_q), 0), tQgQ, tQsQ);
            ++pipe_w_q;

            #pragma unroll 2
            for (int nb = n_block_max - 1; nb >= 0; --nb) {
                pipeline_k.producer_acquire(pipe_w_k);
                cute::copy(
                    params.tma_load_K.with(*pipeline_k.producer_get_barrier(pipe_w_k), 0),
                    tKgK(_, nb),
                    tKsK(_, pipe_w_k.index())
                );
                ++pipe_w_k;

                pipeline_v.producer_acquire(pipe_w_v);
                cute::copy(
                    params.tma_load_V.with(*pipeline_v.producer_get_barrier(pipe_w_v), 0),
                    tVgV(_, nb),
                    tVsV(_, pipe_w_v.index())
                );
                ++pipe_w_v;
            }

            pipeline_q.producer_tail(pipe_w_q);
            pipeline_k.producer_tail(pipe_w_k);
            pipeline_v.producer_tail(pipe_w_v);
        }
        return;
    }

    // Consumer WarpGroups 1 & 2 (8 warps = 256 MMA/softmax threads).
    cutlass::arch::warpgroup_reg_alloc<232>();
    const int mma_tid = threadIdx.x - kNumCopyThreads;

    typename Ktraits::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(mma_tid);

    Tensor sQ = make_tensor(make_smem_ptr(shared_storage.qo.smem_q.begin()), typename Ktraits::SmemLayoutQ{});
    Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.begin()), typename Ktraits::SmemLayoutK{});

    Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
    Tensor tSrK = thr_mma.partition_fragment_B(sK(_, _, _0{}));
    Tensor tOrO = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});
    clear(tOrO);

    auto smem_copy_Q = make_tiled_copy_A(typename Ktraits::SmemCopyAtom{}, tiled_mma);
    auto thr_copy_Q = smem_copy_Q.get_thread_slice(mma_tid);
    Tensor tSsQ = thr_copy_Q.partition_S(sQ);
    Tensor tSrQ_view = thr_copy_Q.retile_D(tSrQ);

    auto smem_copy_K = make_tiled_copy_B(typename Ktraits::SmemCopyAtom{}, tiled_mma);
    auto thr_copy_K = smem_copy_K.get_thread_slice(mma_tid);
    Tensor tSsK = thr_copy_K.partition_S(sK);
    Tensor tSrK_view = thr_copy_K.retile_D(tSrK);

    auto smem_copy_Vt = make_tiled_copy_B(typename Ktraits::SmemCopyAtomTransposed{}, tiled_mma);
    auto thr_copy_Vt = smem_copy_Vt.get_thread_slice(mma_tid);

    PipelineStateQ pipe_r_q;
    PipelineStateKV pipe_r_k;
    PipelineStateKV pipe_r_v;

    auto wait_pipe = [](auto& pipe, auto& st) {
        auto tok = pipe.consumer_try_wait(st);
        pipe.consumer_wait(st, tok);
    };

    // Preload Q into registers once, then release smem_q so epilogue can reuse smem_o.
    wait_pipe(pipeline_q, pipe_r_q);
    cute::copy(smem_copy_Q, tSsQ, tSrQ_view);
    pipeline_q.consumer_release(pipe_r_q);
    ++pipe_r_q;

    static constexpr int kRowsPerThr = 2 * (2 * kBlockM / kNumMmaThreads);
    float row_max[kRowsPerThr];
    float row_sum[kRowsPerThr];
    #pragma unroll
    for (int r = 0; r < kRowsPerThr; ++r) {
        row_max[r] = -INFINITY;
        row_sum[r] = 0.0f;
    }

    auto gemm_qk_stage = [&](int stage_idx, auto& acc_s) {
        auto tSsK_st = tSsK(_, _, _, stage_idx);
        cute::copy(smem_copy_K, tSsK_st(_, _, _0{}), tSrK_view(_, _, _0{}));
        #pragma unroll
        for (int ki = 0; ki < size<2>(tSrQ); ++ki) {
            if (ki < size<2>(tSrQ) - 1) {
                cute::copy(smem_copy_K, tSsK_st(_, _, ki + 1), tSrK_view(_, _, ki + 1));
            }
            cute::gemm(tiled_mma, tSrQ(_, _, ki), tSrK(_, _, ki), acc_s);
        }
    };

    auto gemm_pv_stage = [&](int stage_idx, auto const& rP_aregs) {
        constexpr size_t kStageElems = cute::cosize_v<typename Ktraits::SmemLayoutKVSingle>;
        Element* v_stage_ptr = shared_storage.smem_v.begin() + stage_idx * kStageElems;
        Tensor sVt_st = make_tensor(make_smem_ptr(v_stage_ptr), typename Ktraits::SmemLayoutVtSingle{});
        Tensor tOrVt = thr_mma.partition_fragment_B(sVt_st);
        Tensor tOsVt = thr_copy_Vt.partition_S(sVt_st);
        Tensor tOrVt_view = thr_copy_Vt.retile_D(tOrVt);
        cute::copy(smem_copy_Vt, tOsVt(_, _, _0{}), tOrVt_view(_, _, _0{}));
        #pragma unroll
        for (int ki = 0; ki < size<2>(rP_aregs); ++ki) {
            if (ki < size<2>(rP_aregs) - 1) {
                cute::copy(smem_copy_Vt, tOsVt(_, _, ki + 1), tOrVt_view(_, _, ki + 1));
            }
            cute::gemm(tiled_mma, rP_aregs(_, _, ki), tOrVt(_, _, ki), tOrO);
        }
    };

    const int n_mask_steps = IsCausal ? (cute::ceil_div(kBlockM, kBlockN) + 1) : 1;
    int nb = n_block_max - 1;

    // Boundary / causal-masked tiles first.
    for (int ms = 0; ms < n_mask_steps && nb >= 0; ++ms, --nb) {
        Tensor tSrS = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(tSrS);

        wait_pipe(pipeline_k, pipe_r_k);
        gemm_qk_stage(pipe_r_k.index(), tSrS);
        pipeline_k.consumer_release(pipe_r_k);
        ++pipe_r_k;

        Tensor cS = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor tScS = thr_mma.partition_C(cS);
        const int col_base = nb * kBlockN;
        const int row_base = m_block * kBlockM;
        #pragma unroll
        for (int i = 0; i < size(tSrS); ++i) {
            const int col = col_base + int(get<1>(tScS(i)));
            if constexpr (!IsCausal) {
                if (col >= seqlen_k) {
                    tSrS(i) = -INFINITY;
                }
            } else {
                const int row = row_base + int(get<0>(tScS(i)));
                const int causal_lim = row + 1 + seqlen_k - seqlen_q;
                if (col >= seqlen_k || col >= causal_lim) {
                    tSrS(i) = -INFINITY;
                }
            }
        }

        Tensor s_rc = make_tensor(tSrS.data(), acc_to_rowcol(tSrS.layout()));
        Tensor o_rc = make_tensor(tOrO.data(), acc_to_rowcol(tOrO.layout()));

        #pragma unroll
        for (int mi = 0; mi < kRowsPerThr; ++mi) {
            float cur_max = row_max[mi];
            #pragma unroll
            for (int ni = 0; ni < size<1>(s_rc); ++ni) {
                cur_max = fmaxf(cur_max, s_rc(mi, ni));
            }
            cur_max = fmaxf(cur_max, __shfl_xor_sync(0xffffffffu, cur_max, 2));
            cur_max = fmaxf(cur_max, __shfl_xor_sync(0xffffffffu, cur_max, 1));

            const float max_scaled = (cur_max == -INFINITY) ? 0.0f : (cur_max * params.scale_softmax_log2);
            if (ms > 0) {
                const float prev_scaled = (row_max[mi] == -INFINITY) ? 0.0f : (row_max[mi] * params.scale_softmax_log2);
                const float rescale = fast_exp2(prev_scaled - max_scaled);
                row_sum[mi] *= rescale;
                #pragma unroll
                for (int oi = 0; oi < size<1>(o_rc); ++oi) {
                    o_rc(mi, oi) *= rescale;
                }
            }
            row_max[mi] = cur_max;

            float local_sum = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < size<1>(s_rc); ++ni) {
                float p_val = (s_rc(mi, ni) == -INFINITY)
                    ? 0.0f
                    : fast_exp2(s_rc(mi, ni) * params.scale_softmax_log2 - max_scaled);
                s_rc(mi, ni) = p_val;
                local_sum += p_val;
            }
            row_sum[mi] += local_sum;
        }

        Tensor rP = convert_frag_type<Element>(tSrS);
        Tensor rP_aregs = make_tensor(rP.data(), acc_to_aregs_m16n8k16(rP.layout()));

        wait_pipe(pipeline_v, pipe_r_v);
        gemm_pv_stage(pipe_r_v.index(), rP_aregs);
        pipeline_v.consumer_release(pipe_r_v);
        ++pipe_r_v;
    }

    // Full unmasked interior tiles (hot loop: zero branch divergence, full TMA overlap).
    #pragma unroll 1
    for (; nb >= 0; --nb) {
        Tensor tSrS = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(tSrS);

        wait_pipe(pipeline_k, pipe_r_k);
        gemm_qk_stage(pipe_r_k.index(), tSrS);
        pipeline_k.consumer_release(pipe_r_k);
        ++pipe_r_k;

        Tensor s_rc = make_tensor(tSrS.data(), acc_to_rowcol(tSrS.layout()));
        Tensor o_rc = make_tensor(tOrO.data(), acc_to_rowcol(tOrO.layout()));

        #pragma unroll
        for (int mi = 0; mi < kRowsPerThr; ++mi) {
            float local_max = row_max[mi];
            #pragma unroll
            for (int ni = 0; ni < size<1>(s_rc); ++ni) {
                local_max = fmaxf(local_max, s_rc(mi, ni));
            }
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));

            const float prev_max = row_max[mi];
            const float rescale = (prev_max == -INFINITY)
                ? 0.0f
                : fast_exp2((prev_max - local_max) * params.scale_softmax_log2);
            row_max[mi] = local_max;
            row_sum[mi] *= rescale;
            #pragma unroll
            for (int oi = 0; oi < size<1>(o_rc); ++oi) {
                o_rc(mi, oi) *= rescale;
            }

            const float max_scaled = local_max * params.scale_softmax_log2;
            float local_sum = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < size<1>(s_rc); ++ni) {
                float p_val = fast_exp2(s_rc(mi, ni) * params.scale_softmax_log2 - max_scaled);
                s_rc(mi, ni) = p_val;
                local_sum += p_val;
            }
            row_sum[mi] += local_sum;
        }

        Tensor rP = convert_frag_type<Element>(tSrS);
        Tensor rP_aregs = make_tensor(rP.data(), acc_to_aregs_m16n8k16(rP.layout()));

        wait_pipe(pipeline_v, pipe_r_v);
        gemm_pv_stage(pipe_r_v.index(), rP_aregs);
        pipeline_v.consumer_release(pipe_r_v);
        ++pipe_r_v;
    }

    // Final softmax normalization across each 4-lane row quad + swizzled TMA store.
    Tensor o_rc = make_tensor(tOrO.data(), acc_to_rowcol(tOrO.layout()));
    #pragma unroll
    for (int mi = 0; mi < kRowsPerThr; ++mi) {
        float sum = row_sum[mi];
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        const float inv_sum = (sum == 0.0f || sum != sum) ? 0.0f : (1.0f / sum);
        #pragma unroll
        for (int oi = 0; oi < size<1>(o_rc); ++oi) {
            o_rc(mi, oi) *= inv_sum;
        }
    }

    cutlass::arch::NamedBarrier::sync(kNumMmaThreads, 1);
    Tensor sO = make_tensor(make_smem_ptr(shared_storage.qo.smem_o.begin()), typename Ktraits::SmemLayoutO{});
    auto smem_copy_O = make_tiled_copy_C(typename Ktraits::SmemCopyAtomO{}, tiled_mma);
    auto thr_copy_O = smem_copy_O.get_thread_slice(mma_tid);
    Tensor rO_out = convert_frag_type<Element>(tOrO);
    cute::copy(smem_copy_O, thr_copy_O.retile_S(rO_out), thr_copy_O.partition_D(sO));
    cutlass::arch::fence_view_async_shared();
    cutlass::arch::NamedBarrier::sync(kNumMmaThreads, 2);

    if (mma_tid == 0) {
        Tensor mO = params.tma_store_O.get_tma_tensor(params.shape_O);
        Tensor gO = local_tile(mO(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        auto btma_o = params.tma_store_O.get_slice(_0{});
        cute::copy(params.tma_store_O, btma_o.partition_S(sO), btma_o.partition_D(gO));
        cute::tma_store_arrive();
        cute::tma_store_wait<0>();
    }
#else
    (void)params;
#endif
}

template <typename Ktraits, bool IsCausal>
bool ensure_tma_ws_smem_attr(int dev, int dev_max_smem, cudaStream_t stream) {
    constexpr size_t kSmemBytes = sizeof(typename Ktraits::SharedStorage);
    if (static_cast<int>(kSmemBytes) > dev_max_smem) {
        return false;
    }
    static std::atomic<uint32_t> attr_mask{0};
    const uint32_t bit = 1u << (dev & 31);
    if ((attr_mask.load(std::memory_order_relaxed) & bit) != 0) {
        return true;
    }
    if (stream != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return false;
        }
    }
    if (kSmemBytes > 48 * 1024) {
        if (cudaFuncSetAttribute(
                fa_tma_ws_fwd_kernel<Ktraits, IsCausal>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kSmemBytes)) != cudaSuccess) {
            return false;
        }
    }
    attr_mask.fetch_or(bit, std::memory_order_relaxed);
    return true;
}

template <typename Ktraits, bool IsCausal>
bool launch_tma_ws_fwd(
    const void* q,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    const void* k,
    int64_t k_stride_b,
    int64_t k_stride_s,
    int64_t k_stride_h,
    const void* v,
    int64_t v_stride_b,
    int64_t v_stride_s,
    int64_t v_stride_h,
    void* out,
    int64_t o_stride_b,
    int64_t o_stride_s,
    int64_t o_stride_h,
    int b,
    int sq,
    int skv,
    int hq,
    int hkv,
    cudaStream_t stream
) {
    using Element = typename Ktraits::Element;
    using TileShape_MNK = typename Ktraits::TileShape_MNK;
    using Params = TmaWsParams<Ktraits>;
    constexpr int kHeadDim = Ktraits::kHeadDim;
    constexpr size_t kSmemBytes = sizeof(typename Ktraits::SharedStorage);

    int dev = 0;
    cudaGetDevice(&dev);
    static int dev_max_smem[16] = {0};
    if (dev_max_smem[dev & 15] == 0) {
        int max_smem = 0;
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        dev_max_smem[dev & 15] = max_smem;
    }
    if (!ensure_tma_ws_smem_attr<Ktraits, IsCausal>(dev, dev_max_smem[dev & 15], stream)) {
        return false;
    }

    typename Params::Shape4D shape_Q = make_shape(int32_t(sq), int32_t(kHeadDim), int32_t(hq), int32_t(b));
    typename Params::Stride4D stride_Q = make_stride(q_stride_s, _1{}, q_stride_h, q_stride_b);
    typename Params::Shape4D shape_KV = make_shape(int32_t(skv), int32_t(kHeadDim), int32_t(hkv), int32_t(b));
    typename Params::Stride4D stride_K = make_stride(k_stride_s, _1{}, k_stride_h, k_stride_b);
    typename Params::Stride4D stride_V = make_stride(v_stride_s, _1{}, v_stride_h, v_stride_b);
    typename Params::Shape4D shape_O = make_shape(int32_t(sq), int32_t(kHeadDim), int32_t(hq), int32_t(b));
    typename Params::Stride4D stride_O = make_stride(o_stride_s, _1{}, o_stride_h, o_stride_b);

    Tensor mQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element const*>(q)), shape_Q, stride_Q);
    Tensor mK = make_tensor(make_gmem_ptr(reinterpret_cast<Element const*>(k)), shape_KV, stride_K);
    Tensor mV = make_tensor(make_gmem_ptr(reinterpret_cast<Element const*>(v)), shape_KV, stride_V);
    Tensor mO = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(out)), shape_O, stride_O);

    Params params{
        shape_Q,
        shape_KV,
        shape_O,
        make_tma_copy(SM90_TMA_LOAD{}, mQ, typename Ktraits::SmemLayoutQ{}, select<0, 2>(TileShape_MNK{}), _1{}),
        make_tma_copy(SM90_TMA_LOAD{}, mK, typename Ktraits::SmemLayoutKVSingle{}, select<1, 2>(TileShape_MNK{}), _1{}),
        make_tma_copy(SM90_TMA_LOAD{}, mV, typename Ktraits::SmemLayoutKVSingle{}, select<1, 2>(TileShape_MNK{}), _1{}),
        make_tma_copy(SM90_TMA_STORE{}, mO, typename Ktraits::SmemLayoutO{}, select<0, 2>(TileShape_MNK{}), _1{}),
        int32_t(hq / hkv),
        (1.0f / std::sqrt(static_cast<float>(kHeadDim))) * kLog2e
    };

    const uint32_t num_m_blocks = static_cast<uint32_t>((sq + Ktraits::kBlockM - 1) / Ktraits::kBlockM);
    dim3 grid(num_m_blocks, static_cast<uint32_t>(hq), static_cast<uint32_t>(b));
    fa_tma_ws_fwd_kernel<Ktraits, IsCausal><<<grid, Ktraits::kNThreads, kSmemBytes, stream>>>(params);
    return cudaGetLastError() == cudaSuccess;
}

template <typename Ktraits, bool IsCausal>
void prewarm_one_tma_ws(int dev, int dev_max_smem) {
    (void)ensure_tma_ws_smem_attr<Ktraits, IsCausal>(dev, dev_max_smem, nullptr);
}

} // namespace dk_tma_ws
#endif

extern "C" void dk_prewarm_fa_tma_ws() {
#ifdef COMFY_HAVE_CUTLASS
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::atomic<uint32_t> prewarm_mask{0};
    const uint32_t bit = 1u << (dev & 31);
    if ((prewarm_mask.load(std::memory_order_relaxed) & bit) != 0) return;

    int maj = 0, max_smem = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    if (maj < 9) {
        prewarm_mask.fetch_or(bit, std::memory_order_relaxed);
        return;
    }
    cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);

    using BF16 = cutlass::bfloat16_t;
    using FP16 = cutlass::half_t;
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<64, 128, 64, 3, BF16>, false>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<64, 128, 64, 3, BF16>, true>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<64, 128, 64, 3, FP16>, false>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<64, 128, 64, 3, FP16>, true>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<96, 128, 64, 2, BF16>, false>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<96, 128, 64, 2, BF16>, true>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<96, 128, 64, 2, FP16>, false>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<96, 128, 64, 2, FP16>, true>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<128, 128, 64, 2, BF16>, false>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<128, 128, 64, 2, BF16>, true>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<128, 128, 64, 2, FP16>, false>(dev, max_smem);
    dk_tma_ws::prewarm_one_tma_ws<dk_tma_ws::TmaWsTraits<128, 128, 64, 2, FP16>, true>(dev, max_smem);
    (void)cudaGetLastError();
    prewarm_mask.fetch_or(bit, std::memory_order_relaxed);
#endif
}

extern "C" bool dk_fa_tma_ws_fwd(
    const void* q,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    const void* k,
    int64_t k_stride_b,
    int64_t k_stride_s,
    int64_t k_stride_h,
    const void* v,
    int64_t v_stride_b,
    int64_t v_stride_s,
    int64_t v_stride_h,
    void* out,
    int64_t o_stride_b,
    int64_t o_stride_s,
    int64_t o_stride_h,
    int b,
    int sq,
    int skv,
    int hq,
    int hkv,
    int head_dim,
    int is_bf16,
    int is_causal,
    void* stream
) {
#ifdef COMFY_HAVE_CUTLASS
    if (b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0 || (hq % hkv) != 0) {
        return false;
    }
    if (head_dim != 64 && head_dim != 96 && head_dim != 128) {
        return false;
    }
    // TMA requires 16-byte aligned base addresses and 16-byte (8 half/bf16 element) aligned strides.
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(q)
                             | reinterpret_cast<uintptr_t>(k)
                             | reinterpret_cast<uintptr_t>(v)
                             | reinterpret_cast<uintptr_t>(out);
    const int64_t stride_bits = q_stride_b | q_stride_s | q_stride_h
                              | k_stride_b | k_stride_s | k_stride_h
                              | v_stride_b | v_stride_s | v_stride_h
                              | o_stride_b | o_stride_s | o_stride_h;
    if ((ptr_bits & 15u) != 0u || (stride_bits & 7) != 0) {
        return false;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    static int dev_cc[16] = {0};
    if (dev_cc[dev & 15] == 0) {
        int maj = 0, minr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
        dev_cc[dev & 15] = maj * 10 + minr;
    }
    if (dev_cc[dev & 15] < 90) {
        return false;
    }

    if (b > 32768) {
        constexpr int kMaxB = 32768;
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(q);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(k);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(v);
        uint8_t* ob = reinterpret_cast<uint8_t*>(out);
        for (int b0 = 0; b0 < b; b0 += kMaxB) {
            int cb = std::min(kMaxB, b - b0);
            if (!dk_fa_tma_ws_fwd(
                    qb + int64_t(b0) * q_stride_b * 2, q_stride_b, q_stride_s, q_stride_h,
                    kb + int64_t(b0) * k_stride_b * 2, k_stride_b, k_stride_s, k_stride_h,
                    vb + int64_t(b0) * v_stride_b * 2, v_stride_b, v_stride_s, v_stride_h,
                    ob + int64_t(b0) * o_stride_b * 2, o_stride_b, o_stride_s, o_stride_h,
                    cb, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream)) {
                return false;
            }
        }
        return true;
    }

    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    using BF16 = cutlass::bfloat16_t;
    using FP16 = cutlass::half_t;

    if (head_dim == 64) {
        if (is_bf16) {
            return is_causal
                ? dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<64, 128, 64, 3, BF16>, true>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s)
                : dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<64, 128, 64, 3, BF16>, false>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s);
        } else {
            return is_causal
                ? dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<64, 128, 64, 3, FP16>, true>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s)
                : dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<64, 128, 64, 3, FP16>, false>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s);
        }
    }
    if (head_dim == 96) {
        if (is_bf16) {
            return is_causal
                ? dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<96, 128, 64, 2, BF16>, true>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s)
                : dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<96, 128, 64, 2, BF16>, false>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s);
        } else {
            return is_causal
                ? dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<96, 128, 64, 2, FP16>, true>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s)
                : dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<96, 128, 64, 2, FP16>, false>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s);
        }
    }
    if (head_dim == 128) {
        if (is_bf16) {
            return is_causal
                ? dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<128, 128, 64, 2, BF16>, true>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s)
                : dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<128, 128, 64, 2, BF16>, false>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s);
        } else {
            return is_causal
                ? dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<128, 128, 64, 2, FP16>, true>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s)
                : dk_tma_ws::launch_tma_ws_fwd<dk_tma_ws::TmaWsTraits<128, 128, 64, 2, FP16>, false>(
                      q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                      v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                      b, sq, skv, hq, hkv, cu_s);
        }
    }
    return false;
#else
    (void)q; (void)q_stride_b; (void)q_stride_s; (void)q_stride_h;
    (void)k; (void)k_stride_b; (void)k_stride_s; (void)k_stride_h;
    (void)v; (void)v_stride_b; (void)v_stride_s; (void)v_stride_h;
    (void)out; (void)o_stride_b; (void)o_stride_s; (void)o_stride_h;
    (void)b; (void)sq; (void)skv; (void)hq; (void)hkv; (void)head_dim;
    (void)is_bf16; (void)is_causal; (void)stream;
    return false;
#endif
}
