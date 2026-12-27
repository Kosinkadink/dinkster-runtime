// Which CUDA driver calls on one device wait for a kernel that is running on another?
//
// A kernel on device A spins on a flag, as the ranks of a workgroup do while they wait
// for each other (`dk_mgpu_system_barrier`). While it spins, a thread bound to device B
// makes one driver call and the time it takes is measured. The flag is set after
// HOLD_MS, so a call that waits for the kernel takes about HOLD_MS and every other call
// returns at once. Each call is also timed with no kernel running.
//
// Build: nvcc -O2 -std=c++17 driver_calls_during_spin.cu -o driver_calls_during_spin -lpthread
// Run with exactly two devices visible, once for each setup:
//   (no argument)        two devices that share nothing
//   --peers              peer access between them
//   --mapped-flag        the flag in page-locked host memory mapped to both
//   --queued-peer-copy   peer access, and a copy from B's memory to A's queued on A's
//                        stream behind the kernel
//
// Measured on two RTX PRO 6000 Blackwell, driver 595.99.02, CUDA 13, Linux 7.0: only
// the last setup makes a call wait. With the copy queued, cudaHostUnregister,
// cudaFreeHost and cudaFree on B return when the kernel on A ends (3.7 s of a 4 s
// hold), and cudaHostRegister, cudaHostAlloc and cudaMalloc return at once. A rank
// that gives memory back while a peer holds such a copy behind a kernel that waits for
// the rank therefore never returns (`dinkster_hal::multigpu::in_rank_pass`).
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <sys/mman.h>

static const int HOLD_MS = 4000;
static const size_t BYTES = 256u << 20;
// Set from the command line: peer access between the two devices, as a workgroup with
// direct peer copies has, and the flag in page-locked host memory mapped to both
// devices, as the workgroup's control block is.
static bool PEERS = false;
static bool MAPPED_FLAG = false;
// A copy from the calling device's memory to the spinning device's, queued on the
// spinning device's stream behind the kernel, as a rank's gather of its peers' results is.
static bool QUEUED_PEER_COPY = false;

__global__ void spin(volatile unsigned long long* flag) {
    // Ends by itself after about a minute at the latest.
    for (unsigned long long i = 0; i < 40000000000ULL; ++i) {
        if (*flag != 0) return;
    }
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

#define OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(e)); exit(2); } } while (0)

static void* host_pages() {
    void* p = mmap(nullptr, BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(2); }
    for (size_t i = 0; i < BYTES; i += 4096) ((char*)p)[i] = 1;
    return p;
}

// Times `call` on a thread bound to device `on`, with a kernel spinning on the other
// device `spin_on` (or none when negative). `prepare` runs on that thread before the
// kernel starts.
static void time_call(const char* name, int spin_on, int on,
                      std::function<void()> prepare, std::function<void()> call) {
    unsigned long long* flag = nullptr;
    unsigned long long* flag_host = nullptr;
    cudaStream_t spin_stream = nullptr, flag_stream = nullptr;
    if (spin_on >= 0) {
        OK(cudaSetDevice(spin_on));
        if (MAPPED_FLAG) {
            OK(cudaHostAlloc(&flag_host, 4096, cudaHostAllocPortable | cudaHostAllocMapped));
            *flag_host = 0;
            OK(cudaHostGetDevicePointer(&flag, flag_host, 0));
        } else {
            OK(cudaMalloc(&flag, sizeof(*flag)));
            OK(cudaMemset(flag, 0, sizeof(*flag)));
        }
        OK(cudaStreamCreate(&spin_stream));
        OK(cudaStreamCreate(&flag_stream));
    }
    void* peer_src = nullptr;
    void* peer_dst = nullptr;
    if (QUEUED_PEER_COPY && spin_on >= 0) {
        OK(cudaSetDevice(spin_on)); OK(cudaMalloc(&peer_dst, 1 << 20));
        OK(cudaSetDevice(on)); OK(cudaMalloc(&peer_src, 1 << 20));
    }
    std::atomic<int> stage{0};
    double took = 0.0;
    std::thread caller([&] {
        OK(cudaSetDevice(on));
        prepare();
        stage = 1;
        while (stage != 2) std::this_thread::yield();
        auto t = std::chrono::steady_clock::now();
        call();
        took = ms_since(t);
    });
    while (stage != 1) std::this_thread::yield();
    auto started = std::chrono::steady_clock::now();
    if (spin_on >= 0) {
        OK(cudaSetDevice(spin_on));
        spin<<<1, 1, 0, spin_stream>>>(flag);
        OK(cudaGetLastError());
        if (QUEUED_PEER_COPY) {
            OK(cudaMemcpyPeerAsync(peer_dst, spin_on, peer_src, on, 1 << 20, spin_stream));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    stage = 2;
    if (spin_on >= 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(HOLD_MS - 300));
        static unsigned long long one = 1;
        OK(cudaSetDevice(spin_on));
        if (MAPPED_FLAG) {
            *(volatile unsigned long long*)flag_host = 1;
        } else {
            OK(cudaMemcpyAsync(flag, &one, sizeof(one), cudaMemcpyHostToDevice, flag_stream));
        }
        OK(cudaStreamSynchronize(spin_stream));
    }
    double kernel_ms = ms_since(started);
    caller.join();
    printf("{\"call\": \"%s\", \"kernel_spinning_on\": %d, \"called_on\": %d, \"call_ms\": %.1f, "
           "\"kernel_ms\": %.0f, \"waited_for_kernel\": %s}\n",
           name, spin_on, on, took, spin_on >= 0 ? kernel_ms : 0.0,
           (spin_on >= 0 && took > HOLD_MS * 0.6) ? "true" : "false");
    fflush(stdout);
    if (spin_on >= 0) {
        OK(cudaSetDevice(spin_on));
        OK(cudaStreamDestroy(spin_stream));
        OK(cudaStreamDestroy(flag_stream));
        if (MAPPED_FLAG) { OK(cudaFreeHost(flag_host)); } else { OK(cudaFree(flag)); }
        if (peer_dst) { OK(cudaFree(peer_dst)); OK(cudaSetDevice(on)); OK(cudaFree(peer_src)); }
    }
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--peers") PEERS = true;
        else if (std::string(argv[i]) == "--mapped-flag") MAPPED_FLAG = true;
        else if (std::string(argv[i]) == "--queued-peer-copy") PEERS = QUEUED_PEER_COPY = true;
        else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    int count = 0;
    OK(cudaGetDeviceCount(&count));
    if (count != 2) { fprintf(stderr, "expected exactly two visible devices, found %d\n", count); return 2; }
    for (int d = 0; d < 2; ++d) { OK(cudaSetDevice(d)); OK(cudaFree(0)); }
    if (PEERS) {
        for (int d = 0; d < 2; ++d) { OK(cudaSetDevice(d)); OK(cudaDeviceEnablePeerAccess(1 - d, 0)); }
    }
    printf("{\"peer_access\": %s, \"flag_in_mapped_host_memory\": %s, \"peer_copy_queued_behind_kernel\": %s}\n",
           PEERS ? "true" : "false", MAPPED_FLAG ? "true" : "false", QUEUED_PEER_COPY ? "true" : "false");

    // spin_on: no kernel, then a kernel on the other device.
    for (int spin_on : {-1, 0}) {
        const int on = 1;
        void* pages = nullptr;
        void* dev = nullptr;

        for (unsigned flags : {(unsigned)cudaHostRegisterPortable, (unsigned)cudaHostRegisterDefault}) {
            const char* name = flags == cudaHostRegisterPortable
                ? "cudaHostUnregister, registered portable, read by the calling device"
                : "cudaHostUnregister, registered default, read by the calling device";
            time_call(name, spin_on, on,
                [&] {
                    pages = host_pages();
                    OK(cudaHostRegister(pages, BYTES, flags));
                    OK(cudaMalloc(&dev, BYTES));
                    OK(cudaMemcpy(dev, pages, BYTES, cudaMemcpyHostToDevice));
                },
                [&] { OK(cudaHostUnregister(pages)); });
            OK(cudaSetDevice(on)); OK(cudaFree(dev)); munmap(pages, BYTES);
        }

        time_call("cudaHostUnregister, registered portable, never read", spin_on, on,
            [&] { pages = host_pages(); OK(cudaHostRegister(pages, BYTES, cudaHostRegisterPortable)); },
            [&] { OK(cudaHostUnregister(pages)); });
        munmap(pages, BYTES);

        time_call("cudaHostRegister, portable", spin_on, on,
            [&] { pages = host_pages(); },
            [&] { OK(cudaHostRegister(pages, BYTES, cudaHostRegisterPortable)); });
        // Unregistered with no kernel running.
        OK(cudaSetDevice(on)); OK(cudaHostUnregister(pages)); munmap(pages, BYTES);

        time_call("cudaFreeHost, allocated portable", spin_on, on,
            [&] { OK(cudaHostAlloc(&pages, BYTES, cudaHostAllocPortable)); },
            [&] { OK(cudaFreeHost(pages)); });

        time_call("cudaHostAlloc, portable", spin_on, on,
            [&] {},
            [&] { OK(cudaHostAlloc(&pages, BYTES, cudaHostAllocPortable)); });
        OK(cudaSetDevice(on)); OK(cudaFreeHost(pages));

        time_call("cudaMalloc", spin_on, on,
            [&] {},
            [&] { OK(cudaMalloc(&dev, BYTES)); });
        time_call("cudaFree", spin_on, on,
            [&] {},
            [&] { OK(cudaFree(dev)); });
    }
    return 0;
}
