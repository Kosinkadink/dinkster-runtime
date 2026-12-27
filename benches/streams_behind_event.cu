// Which streams does a stream hold back while its work waits for an event?
//
// A kernel spins on a flag and an event is recorded behind it. One stream waits for
// that event and then queues its work; this is the waiting stream. Every other stream
// then queues work of its own and records an event. After 60 ms the streams whose event
// has not happened are reported: the waiting stream held them back. The flag is then
// set and everything drains. Each stream takes a turn as the waiting one.
//
// Build: nvcc -O2 -std=c++17 streams_behind_event.cu -o streams_behind_event
// Run:   streams_behind_event <waiting> <others> [bytes] [streams] [copies]
//   <waiting> and <others> name the work the waiting stream and the other streams queue:
//   to-host or from-host (a copy to or from page-locked host memory), device (a copy
//   from one device memory to another on the same device) or kernel (a kernel that
//   copies). Each other stream queues its work [copies] times.
//   --others-wait   the other streams first wait for an event too, one that happens
//                   20 ms after they queued their work.
//   --other-device  the other streams and their memory are on device 1, the waiting
//                   stream on device 0.
//   --waiting-runs  implies --others-wait. The waiting stream's event happens with the
//                   others', and its work is a kernel that runs until the turn ends.
//
// Measured on one RTX 4070 Ti, driver 595.99.02, CUDA 13.2, Linux 7.0, with 1 MiB and
// 12 streams unless said otherwise. "The nth" is the nth stream to queue after the
// waiting one.
//
// The other streams wait for nothing:
//   to-host to-host            the 4th and the 8th are held back, every turn; the same
//                              with 8 copies each; none with 4 streams, one with 5
//   from-host from-host        the same
//   to-host to-host, 9216 to 65537 B   on one turn of twelve; from 139776 B every turn
//   to-host from-host, from-host to-host, and every pair with device or kernel   none
//
// With --others-wait:
//   kernel kernel, device device, kernel device, device kernel
//                              the 8th is held back, every turn, also at 9216 B and
//                              with 8 copies each; none with 8 streams, one with 9
//   to-host to-host, from-host from-host   the 4th and the 8th, also at 9216 B
//   to-host from-host, and kernel with to-host or from-host either way   none
//
// With --waiting-runs, the waiting stream's work being a kernel that has started:
//   kernel with kernel, device, to-host or from-host   none, also with 8 and 9 streams
//
// So work that waits for another stream's event goes through queues that every stream
// of the device shares: eight for kernels and copies within the device, four for
// copies to host memory and four for copies from it. A stream takes the next queue in
// turn and keeps it while it has work there, and work that waits holds back all work
// behind it in its queue, whichever stream that is from. A kernel that has started
// holds nothing back. A copy to or from host memory is held back even when it waits
// for no event itself.
//
// With --other-device on two RTX PRO 6000 Blackwell with a direct link, driver
// 595.99.02: none held back, for kernel kernel with --others-wait and for to-host
// to-host, with either card as device 0. Two devices do not share the queues.
//
// The ranks of a Ring queue each step's transfer of keys and values behind an event,
// and the meeting kernel after it behind another. Ranks that share a device and queue
// their pass ahead can therefore stop each other: a later step's transfer, which waits
// for a meeting, holds back a peer's transfer for the current step, which that meeting
// waits for. That stops ranks that share a device and ranks that pass keys and values
// through host memory. Every rank of a Ring waits on the host for each meeting before
// it queues what follows it (`Usp2dAttentionContext::met`); ranks on devices of their
// own need that for the calls `plan_query_during_spin.cu` measures.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

__global__ void spin(volatile unsigned long long* flag) {
    // Ends by itself after about a minute at the latest.
    for (unsigned long long i = 0; i < 40000000000ULL; ++i) {
        if (*flag != 0) return;
    }
}

__global__ void copy_bytes(char* dst, const char* src, size_t n) {
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

#define OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(e)); exit(2); } } while (0)

enum Kind { TO_HOST, FROM_HOST, DEVICE, KERNEL };

static Kind kind_of(const std::string& name) {
    if (name == "to-host") return TO_HOST;
    if (name == "from-host") return FROM_HOST;
    if (name == "device") return DEVICE;
    if (name == "kernel") return KERNEL;
    fprintf(stderr, "unknown copy %s\n", name.c_str());
    exit(2);
}

// A stream with the memory its copies read and write, all on `device`.
struct Lane {
    int device;
    cudaStream_t stream;
    cudaEvent_t copied;
    char* host;
    char* from;
    char* to;
};

static void queue_copy(const Lane& lane, Kind kind, size_t bytes) {
    OK(cudaSetDevice(lane.device));
    switch (kind) {
        case TO_HOST: OK(cudaMemcpyAsync(lane.host, lane.from, bytes, cudaMemcpyDeviceToHost, lane.stream)); break;
        case FROM_HOST: OK(cudaMemcpyAsync(lane.to, lane.host, bytes, cudaMemcpyHostToDevice, lane.stream)); break;
        case DEVICE: OK(cudaMemcpyAsync(lane.to, lane.from, bytes, cudaMemcpyDeviceToDevice, lane.stream)); break;
        case KERNEL: copy_bytes<<<1, 256, 0, lane.stream>>>(lane.to, lane.from, bytes); OK(cudaGetLastError()); break;
    }
}

int main(int argc, char** argv) {
    std::vector<std::string> names;
    bool other_device = false;
    bool others_wait = false;
    bool waiting_runs = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--other-device") other_device = true;
        else if (std::string(argv[i]) == "--others-wait") others_wait = true;
        else if (std::string(argv[i]) == "--waiting-runs") others_wait = waiting_runs = true;
        else names.push_back(argv[i]);
    }
    if (names.size() < 2) {
        fprintf(stderr, "usage: %s <waiting> <others> [bytes] [streams] [copies] [--other-device]\n", argv[0]);
        return 2;
    }
    const Kind waiting = kind_of(names[0]);
    const Kind others = kind_of(names[1]);
    const size_t bytes = names.size() > 2 ? (size_t)atoll(names[2].c_str()) : (1u << 20);
    const int streams = names.size() > 3 ? atoi(names[3].c_str()) : 12;
    const int copies = names.size() > 4 ? atoi(names[4].c_str()) : 1;
    int count = 0;
    OK(cudaGetDeviceCount(&count));
    if (other_device && count < 2) { fprintf(stderr, "--other-device needs two visible devices\n"); return 2; }

    // The kernel the waiting copy's event is recorded behind, on device 0.
    OK(cudaSetDevice(0));
    cudaStream_t gate_stream;
    cudaEvent_t gate;
    unsigned long long* flag = nullptr;
    OK(cudaStreamCreateWithFlags(&gate_stream, cudaStreamNonBlocking));
    OK(cudaEventCreateWithFlags(&gate, cudaEventDisableTiming));
    OK(cudaHostAlloc(&flag, 4096, cudaHostAllocPortable | cudaHostAllocMapped));
    // The kernel the other streams' event is recorded behind with --others-wait, which
    // ends 20 ms after they queued their copies.
    cudaStream_t early_stream;
    cudaEvent_t early;
    OK(cudaStreamCreateWithFlags(&early_stream, cudaStreamNonBlocking));
    OK(cudaEventCreateWithFlags(&early, cudaEventDisableTiming));
    unsigned long long* early_flag = flag + 64;

    // Lane `i` waits on device 0 in its turn and is on the other streams' device otherwise.
    auto lane_on = [&](int device) {
        Lane lane{};
        lane.device = device;
        OK(cudaSetDevice(device));
        OK(cudaStreamCreateWithFlags(&lane.stream, cudaStreamNonBlocking));
        OK(cudaEventCreateWithFlags(&lane.copied, cudaEventDisableTiming));
        OK(cudaHostAlloc(&lane.host, bytes, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(lane.host, 0, bytes);
        OK(cudaMalloc(&lane.from, bytes));
        OK(cudaMalloc(&lane.to, bytes));
        OK(cudaMemset(lane.from, 0, bytes));
        OK(cudaMemset(lane.to, 0, bytes));
        return lane;
    };
    std::vector<Lane> waits, runs;
    for (int i = 0; i < streams; ++i) {
        waits.push_back(lane_on(0));
        runs.push_back(other_device ? lane_on(1) : waits.back());
    }

    // Every kernel and every kind of copy has run once on every stream. The gate and
    // early streams are device 0's, and the lanes left the other device current.
    OK(cudaSetDevice(0));
    *flag = 1;
    *early_flag = 1;
    spin<<<1, 1, 0, gate_stream>>>(flag);
    spin<<<1, 1, 0, early_stream>>>(early_flag);
    OK(cudaGetLastError());
    for (int i = 0; i < streams; ++i) {
        for (Kind kind : {TO_HOST, FROM_HOST, DEVICE, KERNEL}) {
            queue_copy(waits[i], kind, bytes);
            if (other_device) queue_copy(runs[i], kind, bytes);
        }
    }
    for (int d = 0; d < (other_device ? 2 : 1); ++d) { OK(cudaSetDevice(d)); OK(cudaDeviceSynchronize()); }

    printf("{\"waiting\": \"%s\", \"others\": \"%s\", \"bytes\": %zu, \"streams\": %d, \"copies\": %d, \"other_device\": %s}\n",
           names[0].c_str(), names[1].c_str(), bytes, streams, copies, other_device ? "true" : "false");
    for (int turn = 0; turn < streams; ++turn) {
        OK(cudaSetDevice(0));
        *flag = 0;
        if (others_wait) {
            *early_flag = 0;
            spin<<<1, 1, 0, early_stream>>>(early_flag);
            OK(cudaGetLastError());
            OK(cudaEventRecord(early, early_stream));
        }
        if (waiting_runs) {
            // The waiting stream's event happens with the others', and its work is a
            // kernel that then runs until the end of the turn.
            OK(cudaStreamWaitEvent(waits[turn].stream, early, 0));
            spin<<<1, 1, 0, waits[turn].stream>>>(flag);
            OK(cudaGetLastError());
        } else {
            spin<<<1, 1, 0, gate_stream>>>(flag);
            OK(cudaGetLastError());
            OK(cudaEventRecord(gate, gate_stream));
            OK(cudaStreamWaitEvent(waits[turn].stream, gate, 0));
            queue_copy(waits[turn], waiting, bytes);
        }
        for (int i = 0; i < streams; ++i) {
            if (i == turn) continue;
            if (others_wait) { OK(cudaSetDevice(runs[i].device)); OK(cudaStreamWaitEvent(runs[i].stream, early, 0)); }
            for (int c = 0; c < copies; ++c) queue_copy(runs[i], others, bytes);
            OK(cudaEventRecord(runs[i].copied, runs[i].stream));
        }
        if (others_wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            *(volatile unsigned long long*)early_flag = 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        std::string held;
        for (int i = 0; i < streams; ++i) {
            if (i == turn) continue;
            OK(cudaSetDevice(runs[i].device));
            cudaError_t happened = cudaEventQuery(runs[i].copied);
            if (happened == cudaErrorNotReady) held += (held.empty() ? "" : ", ") + std::to_string(i);
            else OK(happened);
        }
        printf("{\"waiting_stream\": %d, \"held_back\": [%s]}\n", turn, held.c_str());
        fflush(stdout);
        *(volatile unsigned long long*)flag = 1;
        for (int d = 0; d < (other_device ? 2 : 1); ++d) { OK(cudaSetDevice(d)); OK(cudaDeviceSynchronize()); }
    }
    return 0;
}
