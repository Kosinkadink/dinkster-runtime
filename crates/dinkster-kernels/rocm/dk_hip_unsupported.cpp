// Entry points of the CUDA-only kernel libraries (CUTLASS INT8 GEMM, cuDNN SDPA, the TMA and CuTe
// FlashAttention kernels, SageAttention 3 NVFP4, SageAttention INT8, SOL / Spark sparse attention)
// for AMD builds. Each reports itself unavailable the way the CUDA build does without that
// library, so callers take their portable paths. The launchers with no status to return are never
// reached: their Rust callers check for these kernels first, so reaching one aborts loudly rather
// than leaving the output unwritten.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

[[noreturn]] void unavailable(const char* name) {
    std::fprintf(stderr, "dinkster-kernels: %s is not available in AMD ROCm builds\n", name);
    std::fflush(stderr);
    std::abort();
}

}  // namespace

extern "C" {

// CUTLASS INT8 GEMM: no configuration is available, so `has_cutlass_int8()` is false.
int cutlass_int8_selected_config(int64_t, int64_t, int64_t) { return -1; }
void dk_set_cutlass_workspace(void*, size_t) {}
bool launch_cutlass_int8_dequant(const void*, const void*, const void*, const void*, const void*, void*, int64_t,
                                 int64_t, int64_t, int, void*) {
    return false;
}
bool launch_cutlass_int8_dequant_residual(const void*, const void*, const void*, const void*, const void*,
                                          const void*, const void*, void*, int64_t, int64_t, int64_t, int, void*) {
    return false;
}

// cuDNN SDPA.
void dk_prewarm_cudnn_sdpa() {}
bool dk_has_cudnn_sdpa() { return false; }
size_t dk_cudnn_version() { return 0; }
bool dk_cudnn_sdpa_fwd(const void*, int64_t, int64_t, int64_t, const void*, int64_t, int64_t, int64_t, const void*,
                       int64_t, int64_t, int64_t, void*, int64_t, int64_t, int64_t, void*, size_t, int, int, int, int,
                       int, int, int, int, void*) {
    return false;
}

// Hopper / Blackwell TMA warp-specialized FlashAttention.
void dk_prewarm_fa_tma_ws() {}
bool dk_fa_tma_ws_fwd(const void*, int64_t, int64_t, int64_t, const void*, int64_t, int64_t, int64_t, const void*,
                      int64_t, int64_t, int64_t, void*, int64_t, int64_t, int64_t, int, int, int, int, int, int, int,
                      int, void*) {
    return false;
}

// CuTe FlashAttention-2 split-KV decode; callers fall back to their GQA decode kernel.
bool dk_has_cute_fa2() { return false; }
size_t dk_fa2_splitkv_scratch_bytes(int b, int hq, int head_dim, int max_splits) {
    const int ms = max_splits < 1 ? 1 : (max_splits > 128 ? 128 : max_splits);
    const size_t elems = size_t(ms) * size_t(b < 1 ? 1 : b) * size_t(hq < 1 ? 1 : hq);
    const size_t lse_bytes = ((elems * sizeof(float)) + 255) & ~size_t(255);
    const size_t o_bytes = ((elems * size_t(head_dim < 1 ? 1 : head_dim) * sizeof(float)) + 255) & ~size_t(255);
    return lse_bytes + o_bytes;
}
bool dk_fa2_splitkv_decode(const void*, void*, void*, int64_t, int64_t, int64_t, const void*, const void*, int64_t,
                           int64_t, int64_t, const int32_t*, void*, void*, int, int, int, int, int, int, int, void*) {
    return false;
}

// SageAttention 3 NVFP4.
void dk_prewarm_sage3_nvfp4() {}
bool dk_has_sage3_nvfp4() { return false; }
size_t dk_sage3_nvfp4_scratch_bytes(int, int, int, int, int, int, int) { return 0; }
bool dk_sage3_nvfp4_attn_fwd(const void*, int64_t, int64_t, int64_t, const void*, int64_t, int64_t, int64_t,
                             const void*, int64_t, int64_t, int64_t, void*, int64_t, int64_t, int64_t, void*, size_t,
                             int, int, int, int, int, int, int, int, int, void*) {
    return false;
}

// SageAttention INT8 (`CkInt8`); the Rust dispatcher skips this policy on AMD builds.
void dk_prewarm_ck_int8() {}
void launch_quant_qk_per_thread_int8(const void*, void*, void*, const void*, void*, void*, int, int, int, int, int,
                                     int, int, int, int, int, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                     int, void*, void*) {
    unavailable("launch_quant_qk_per_thread_int8");
}
void launch_quant_v_int8_kernel(const void*, void*, void*, int, int, int, int, int, int64_t, int64_t, int64_t, int,
                                void*) {
    unavailable("launch_quant_v_int8_kernel");
}
void launch_sage_attn_kernel(...) { unavailable("launch_sage_attn_kernel"); }

// SOL / Spark sparse attention; the Rust dispatcher skips these policies on AMD builds. The plan
// reports an empty workspace (stage and total bytes of zero).
int sol_attn_plan(int, int, int, int, int, int64_t* out, int cap) {
    if (out == nullptr || cap < 2) return 0;
    out[0] = 0;
    out[1] = 0;
    return 2;
}
size_t spark_attn_workspace_bytes(int, int, int) { return 0; }
void sol_producer_begin(...) { unavailable("sol_producer_begin"); }
void sol_producer_chunk(...) { unavailable("sol_producer_chunk"); }
void launch_sol_attn_core(...) { unavailable("launch_sol_attn_core"); }
void launch_sol_attn(...) { unavailable("launch_sol_attn"); }
void launch_sol_attn_strided(...) { unavailable("launch_sol_attn_strided"); }
void launch_spark_attn_strided(...) { unavailable("launch_spark_attn_strided"); }

}  // extern "C"
