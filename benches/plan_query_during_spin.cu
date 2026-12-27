// Which first uses of a kernel wait for a kernel that spins, and what do they keep out?
//
// A kernel spins on a flag on one device, as a rank's meeting kernel does while it waits
// for its peer. While it spins, a thread makes one call and the time it takes is
// measured. One second later a witness thread on the other device makes a call of its
// own on a stream of its own, by default a peer copy to the spinning device as the peer
// of a rank queues, and that call is timed too. The flag is in page-locked host memory
// mapped to the device and is set from the host after HOLD_MS, so the kernel ends
// whatever the calls hold. A call that waits for the kernel takes about HOLD_MS; a
// witness that takes as long was kept out of the driver by the call. One call a
// process, because the first use of a kernel happens once in a process.
//
// Build: nvcc -O2 -std=c++17 plan_query_during_spin.cu -o plan_query_during_spin -lcublasLt -lcublas -lpthread
// Run with exactly two devices visible:
//   plan_query_during_spin <call> <setup> [--no-kernel] [--witness=<what>] [--plan=M,N,K,code,bias]
// <call>:
//   heuristic-first       the first cublasLtMatmulAlgoGetHeuristic of the process
//   heuristic-new-shape   the same after a query for another shape before the kernel started
//   heuristic-same-shape  the same after a query for that shape
//   heuristic-plan        the query for the product --plan names, described as the
//                         runtime describes it, after a query for a 16 x 16 x 16 product
//                         of the same type as the runtime makes when a context is new
//   matmul-first          the first cublasLtMatmul of a shape whose plan was queried before
//   occupancy             cudaOccupancyMaxActiveBlocksPerMultiprocessor of a kernel never launched
//   launch-first          the first launch of a kernel never launched
//   malloc                cudaMalloc, which returns at once in every setup
//   sync                  cudaStreamSynchronize of the spinning device's stream, which
//                         waits for the kernel by its nature; run for its witness, and
//                         only in the setups where the caller is on that device
// <setup>: where the caller is and what is queued, with peer access between the devices:
//   same                  the caller is on the spinning device
//   other                 the caller is on the other device
//   other-peer-copy       the caller is on the other device, and a copy from its memory to
//                         the spinning device's is queued on the spinning device's stream
//                         behind the kernel
//   other-peer-copy-out   the same with the copy from the spinning device's memory to the
//                         caller's
//   same-peer-copy        the caller is on the spinning device, and a copy from the other
//                         device's memory is queued behind the kernel
//   same-peer-copy-out    the same with the copy from the spinning device's memory to the
//                         other's
// --no-kernel times the call with no kernel running.
// --witness=<what>: what the witness thread on the other device does one second into
// the call: peer (the default, a peer copy to the spinning device), peer-back (a peer
// copy from the spinning device), launch (a kernel it has launched before), memcpy (a
// copy within its device) or malloc.
//
// Measured on two RTX PRO 6000 Blackwell with a direct link, driver 595.99.02, CUDA
// 13.2, Linux 7.0, each cell three times unless said otherwise. "Waits" means the call
// returned only once the kernel had ended; every other call returned within 2 ms, the
// first heuristic of a process within 120 ms. heuristic-* stands for heuristic-first
// and heuristic-new-shape, which plan 128 x 12288 x 3072 BF16 without a bias.
// heuristic-plan was run with --plan=2048,64,3072,9,1, the last layer of Qwen-Image as a
// rank of two plans it for a latent of 128 x 128.
//
//   setup                 heuristic-*   heuristic-plan   matmul-first   occupancy     launch-first   malloc
//   same                  -             waits            waits          -             -              -
//   same-peer-copy        -             waits            waits          -             -              -
//   same-peer-copy-out    -             waits            waits          -             -              -
//   other                 -             -                -              -             -              -
//   other-peer-copy       -             waits            waits          once of four  once of four   -
//   other-peer-copy-out   -             -                -              -             -              -
//
// heuristic-plan with --plan=9,3072,12288,9,1 returned at once in setups same and
// same-peer-copy-out, run once: whether a plan query waits depends on the product.
// With --no-kernel, run in setup same, no call takes longer than it does where the
// table has a dash. With CUDA_MODULE_LOADING=EAGER, run once in the four setups whose
// name does not end in -out, heuristic-first and matmul-first wait in all four and
// occupancy and launch-first in none.
//
// What the witness could do while the call waited:
//   matmul-first, setup same:             peer and peer-back waited for the kernel too;
//                                         launch, memcpy and malloc returned at once
//   matmul-first, setup other-peer-copy:  the caller is on the witness's device, and
//                                         every witness waited
//   heuristic-plan, where it waited:      peer waited for the kernel too
//   sync, the three same setups:          peer, peer-back and launch returned at once,
//                                         twice each
// While malloc was the call, peer and launch returned at once.
//
// So the first cuBLASLt product on a device where a kernel waits for a peer, and the
// plan query of some products there, do not return until that kernel ends, and until
// they return no thread can queue a peer copy to or from that device. A rank that
// queued its pass ahead and went on to such a call would be in the driver until its
// meeting, while the peer could not queue the transfer that meeting waits for. A thread
// that waits for the kernel in cudaStreamSynchronize keeps nothing out. Every rank of a
// Ring therefore waits on the host for each meeting before it queues what follows
// (`Usp2dAttentionContext::met`), and `crates/dinkster-nn/tests/exchange_late_peer.rs`
// runs ranks that would otherwise stop each other. A head split's meetings wait for a
// peer's kernels and for no copy between the devices, and the witness could launch a
// kernel while matmul-first waited in setup same.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <unistd.h>

static const int HOLD_MS = 4000;

__global__ void spin(volatile unsigned long long* flag) {
    // Ends by itself after about a minute at the latest.
    for (unsigned long long i = 0; i < 40000000000ULL; ++i) {
        if (*flag != 0) return;
    }
}

__global__ void touch(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] + 1.0f;
}

__global__ void never_launched(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * 2.0f + 1.0f;
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

#define OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(e)); exit(2); } } while (0)
#define LT(call) do { cublasStatus_t s = (call); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "%s failed: %d\n", #call, (int)s); exit(2); } } while (0)

// A BF16 product [n, k] x [k, m] as the runtime describes its linear layers.
struct Product {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur[16];
    int found = 0;
    int64_t m, n, k;

    // `code` as the runtime numbers its products: 0 FP32, 2 BF16, 5 BF16 to FP32, 9 BF16
    // without a split dot product. `bias` adds the bias epilogue.
    Product(int64_t m, int64_t n, int64_t k, int code = 2, bool bias = false) : m(m), n(n), k(k) {
        const cudaDataType_t in = code == 0 ? CUDA_R_32F : CUDA_R_16BF;
        const cudaDataType_t out = (code == 0 || code == 5) ? CUDA_R_32F : CUDA_R_16BF;
        LT(cublasLtMatmulDescCreate(&op, code == 0 ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
        if (bias) {
            cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
            static char some[64];
            const void* at = some;
            LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
            LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &out, sizeof(out)));
            LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &at, sizeof(at)));
        }
        LT(cublasLtMatrixLayoutCreate(&a, in, k, n, k));
        LT(cublasLtMatrixLayoutCreate(&b, in, k, m, k));
        LT(cublasLtMatrixLayoutCreate(&c, out, n, m, n));
        LT(cublasLtMatmulPreferenceCreate(&pref));
        uint64_t workspace = 64u << 20;
        LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace)));
        if (code == 9) {
            const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
            LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
        }
    }

    void query(cublasLtHandle_t lt) {
        LT(cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 16, heur, &found));
        if (found == 0) { fprintf(stderr, "no algorithm\n"); exit(2); }
    }
};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <call> <setup> [--no-kernel]\n", argv[0]); return 2; }
    const std::string call = argv[1], setup = argv[2];
    bool kernel = true;
    std::string witness_does = "peer";
    long long pm = 0, pn = 0, pk = 0;
    int pcode = 2, pbias = 0;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--no-kernel") kernel = false;
        else if (arg.rfind("--witness=", 0) == 0) witness_does = arg.substr(10);
        else if (arg.rfind("--plan=", 0) == 0) {
            if (sscanf(arg.c_str() + 7, "%lld,%lld,%lld,%d,%d", &pm, &pn, &pk, &pcode, &pbias) != 5) { fprintf(stderr, "--plan=M,N,K,code,bias\n"); return 2; }
        }
        else { fprintf(stderr, "unknown argument %s\n", arg.c_str()); return 2; }
    }
    const bool same = setup.rfind("same", 0) == 0;
    // The copy queued behind the kernel on the spinning device's stream, and whether it
    // goes out of the spinning device's memory instead of into it.
    const bool peer_copy = setup.find("-peer-copy") != std::string::npos;
    const bool copy_out = setup.size() > 4 && setup.compare(setup.size() - 4, 4, "-out") == 0;
    if (setup != "same" && setup != "other" && setup != "other-peer-copy" && setup != "same-peer-copy"
        && setup != "other-peer-copy-out" && setup != "same-peer-copy-out") { fprintf(stderr, "unknown setup %s\n", setup.c_str()); return 2; }
    int count = 0;
    OK(cudaGetDeviceCount(&count));
    if (count != 2) { fprintf(stderr, "expected exactly two visible devices, found %d\n", count); return 2; }
    for (int d = 0; d < 2; ++d) { OK(cudaSetDevice(d)); OK(cudaFree(0)); }
    for (int d = 0; d < 2; ++d) { OK(cudaSetDevice(d)); OK(cudaDeviceEnablePeerAccess(1 - d, 0)); }
    const int spin_on = 0, on = same ? 0 : 1;

    // What the spinning device holds: the flag, its stream and the peer copies' ends.
    unsigned long long* flag = nullptr;
    unsigned long long* flag_host = nullptr;
    cudaStream_t spin_stream = nullptr, witness_stream = nullptr;
    void *peer_dst = nullptr, *peer_src = nullptr, *witness_dst = nullptr, *witness_src = nullptr;
    OK(cudaSetDevice(spin_on));
    OK(cudaHostAlloc(&flag_host, 4096, cudaHostAllocPortable | cudaHostAllocMapped));
    *flag_host = 0;
    OK(cudaHostGetDevicePointer(&flag, flag_host, 0));
    OK(cudaStreamCreate(&spin_stream));
    OK(cudaMalloc(&peer_dst, 1 << 20));
    OK(cudaMalloc(&witness_dst, 1 << 20));
    OK(cudaSetDevice(1));
    OK(cudaMalloc(&peer_src, 1 << 20));
    OK(cudaMalloc(&witness_src, 1 << 20));
    OK(cudaStreamCreate(&witness_stream));
    // The witness's kernel has run on its device before anything is timed.
    touch<<<16, 256, 0, witness_stream>>>((float*)witness_src, 4096);
    OK(cudaGetLastError());
    OK(cudaStreamSynchronize(witness_stream));

    cublasLtHandle_t lt = nullptr;
    Product timed(128, 12288, 3072), earlier(4096, 3072, 3072);
    void *a = nullptr, *b = nullptr, *c = nullptr, *workspace = nullptr, *x = nullptr;
    cudaStream_t stream = nullptr;
    std::function<void()> prepare = [] {}, run;
    if (call == "heuristic-first") {
        run = [&] { timed.query(lt); };
    } else if (call == "heuristic-new-shape") {
        prepare = [&] { earlier.query(lt); };
        run = [&] { timed.query(lt); };
    } else if (call == "heuristic-same-shape") {
        prepare = [&] { timed.query(lt); };
        run = [&] { timed.query(lt); };
    } else if (call == "matmul-first") {
        prepare = [&] {
            timed.query(lt);
            OK(cudaMalloc(&a, timed.k * timed.n * 2)); OK(cudaMemset(a, 0, timed.k * timed.n * 2));
            OK(cudaMalloc(&b, timed.k * timed.m * 2)); OK(cudaMemset(b, 0, timed.k * timed.m * 2));
            OK(cudaMalloc(&c, timed.n * timed.m * 2));
            OK(cudaMalloc(&workspace, 32u << 20));
        };
        run = [&] {
            float one = 1.0f, zero = 0.0f;
            LT(cublasLtMatmul(lt, timed.op, &one, a, timed.a, b, timed.b, &zero, c, timed.c, c, timed.c,
                              &timed.heur[0].algo, workspace, 32u << 20, stream));
        };
    } else if (call == "heuristic-plan") {
        // As the runtime plans: one small product of the type while the context is new,
        // then the product a layer needs when the layer first runs.
        if (pm == 0) { fprintf(stderr, "heuristic-plan needs --plan=M,N,K,code,bias\n"); return 2; }
        static Product small(16, 16, 16, pcode, false), asked(pm, pn, pk, pcode, pbias != 0);
        prepare = [&] { small.query(lt); };
        run = [&] { asked.query(lt); };
    } else if (call == "occupancy") {
        run = [&] { int blocks = 0; OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, never_launched, 256, 0)); };
    } else if (call == "launch-first") {
        prepare = [&] { OK(cudaMalloc(&x, 4096 * sizeof(float))); OK(cudaMemset(x, 0, 4096 * sizeof(float))); };
        run = [&] { never_launched<<<16, 256, 0, stream>>>((float*)x, 4096); OK(cudaGetLastError()); };
    } else if (call == "malloc") {
        run = [&] { OK(cudaMalloc(&x, 1 << 20)); };
    } else if (call == "sync") {
        if (!same) { fprintf(stderr, "sync needs the caller on the spinning device\n"); return 2; }
        run = [&] { OK(cudaStreamSynchronize(spin_stream)); };
    } else {
        fprintf(stderr, "unknown call %s\n", call.c_str()); return 2;
    }

    std::atomic<int> stage{0};
    std::atomic<bool> returned{false}, witnessed{false};
    double took = 0.0, witness_took = 0.0;
    std::thread caller([&] {
        OK(cudaSetDevice(on));
        OK(cudaStreamCreate(&stream));
        LT(cublasLtCreate(&lt));
        prepare();
        OK(cudaDeviceSynchronize());
        stage = 1;
        while (stage != 2) std::this_thread::yield();
        auto t = std::chrono::steady_clock::now();
        run();
        took = ms_since(t);
        returned = true;
    });
    while (stage != 1) std::this_thread::yield();
    auto started = std::chrono::steady_clock::now();
    OK(cudaSetDevice(spin_on));
    if (kernel) {
        spin<<<1, 1, 0, spin_stream>>>(flag);
        OK(cudaGetLastError());
        if (peer_copy) {
            // Between the other device's memory and the spinning device's, behind the kernel.
            if (copy_out) OK(cudaMemcpyPeerAsync(peer_src, 1, peer_dst, spin_on, 1 << 20, spin_stream));
            else OK(cudaMemcpyPeerAsync(peer_dst, spin_on, peer_src, 1, 1 << 20, spin_stream));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    stage = 2;
    // The peer's copy of its keys: from the other device to the spinning one, on a
    // stream of the other device that nothing else uses.
    std::thread witness([&] {
        OK(cudaSetDevice(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        auto t = std::chrono::steady_clock::now();
        void* more = nullptr;
        if (witness_does == "peer") {
            OK(cudaMemcpyPeerAsync(witness_dst, spin_on, witness_src, 1, 1 << 20, witness_stream));
        } else if (witness_does == "peer-back") {
            OK(cudaMemcpyPeerAsync(witness_src, 1, witness_dst, spin_on, 1 << 20, witness_stream));
        } else if (witness_does == "launch") {
            touch<<<16, 256, 0, witness_stream>>>((float*)witness_src, 4096);
            OK(cudaGetLastError());
        } else if (witness_does == "memcpy") {
            OK(cudaMemcpyAsync((char*)witness_src + (512 << 10), witness_src, 256 << 10, cudaMemcpyDeviceToDevice, witness_stream));
        } else if (witness_does == "malloc") {
            OK(cudaMalloc(&more, 1 << 20));
        } else {
            fprintf(stderr, "unknown witness %s\n", witness_does.c_str()); exit(2);
        }
        witness_took = ms_since(t);
        witnessed = true;
    });
    bool before_flag = false, witness_before_flag = false;
    if (kernel) {
        std::this_thread::sleep_for(std::chrono::milliseconds(HOLD_MS - 300));
        before_flag = returned;
        witness_before_flag = witnessed;
        *(volatile unsigned long long*)flag_host = 1;
    }
    // A call that has not returned 20 s after the kernel was told to end never will.
    for (int waited = 0; !(returned && witnessed) && waited < 20000; waited += 50) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const char* loading = getenv("CUDA_MODULE_LOADING");
    char plan[96] = "";
    if (pm) snprintf(plan, sizeof(plan), "\"plan\": \"%lld,%lld,%lld,%d,%d\", ", pm, pn, pk, pcode, pbias);
    printf("{\"call\": \"%s\", \"setup\": \"%s\", %s\"kernel\": %s, \"module_loading\": \"%s\", \"witness\": \"%s\", "
           "\"call_returned\": %s, \"call_ms\": %.1f, \"call_returned_before_kernel_ended\": %s, "
           "\"witness_returned\": %s, \"witness_ms\": %.1f, \"witness_returned_before_kernel_ended\": %s}\n",
           call.c_str(), setup.c_str(), plan, kernel ? "true" : "false", loading ? loading : "default", witness_does.c_str(),
           returned ? "true" : "false", took, (!kernel || before_flag) ? "true" : "false",
           witnessed ? "true" : "false", witness_took, (!kernel || witness_before_flag) ? "true" : "false");
    fflush(stdout);
    if (!(returned && witnessed)) _exit(3);
    caller.join();
    witness.join();
    (void)started;
    return 0;
}
