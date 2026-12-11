// Times the CUDA virtual memory calls a paged weight arena would make, per page size.
// Linux:   g++ -O2 vmm_calls.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcuda -o vmm_calls
// Windows: cl /O2 /EHsc vmm_calls.cpp /I"%CUDA_PATH%\include" /link /LIBPATH:"%CUDA_PATH%\lib\x64" cuda.lib
// usage: vmm_calls [GiB per page size, default 8]
#include <cuda.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s failed: %s\n", #x, s_); exit(1); } } while (0)
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Stat { std::vector<double> v; void add(double x) { v.push_back(x); } double med() { std::sort(v.begin(), v.end()); return v[v.size() / 2]; } double p99() { std::sort(v.begin(), v.end()); return v[v.size() * 99 / 100]; } double sum() { double s = 0; for (double x : v) s += x; return s; } };
int main(int argc, char** argv) {
  size_t total = (argc > 1 ? atoll(argv[1]) : 8) << 30;
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmemAllocationProp prop = {}; prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE; prop.location.id = 0;
  size_t gran; CK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUmemAccessDesc acc = {}; acc.location = prop.location; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUstream st; CK(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING));
  void* host; CK(cuMemAllocHost(&host, 256 << 20));
  printf("granularity %zu KiB, %zu GiB per size\n", gran >> 10, total >> 30);
  printf("%8s %6s | %9s %9s %9s %9s %9s | %9s %9s | %s\n", "page", "pages", "create", "map", "setaccess", "unmap", "release", "pooled in", "fresh in", "us (median; per GiB in ms)");
  for (size_t page : {size_t(2) << 20, size_t(32) << 20, size_t(64) << 20, size_t(256) << 20, total}) {
    size_t n = total / page;
    CUdeviceptr base; CK(cuMemAddressReserve(&base, total, 0, 0, 0));
    std::vector<CUmemGenericAllocationHandle> h(n);
    Stat cr, mp, sa, um, rl, pooled;
    for (size_t i = 0; i < n; i++) { double t = now_us(); CK(cuMemCreate(&h[i], page, &prop, 0)); cr.add(now_us() - t); }
    for (size_t i = 0; i < n; i++) {
      double t = now_us(); CK(cuMemMap(base + i * page, page, 0, h[i], 0)); double t1 = now_us(); CK(cuMemSetAccess(base + i * page, page, &acc, 1)); double t2 = now_us();
      mp.add(t1 - t); sa.add(t2 - t1);
    }
    // touch so the mappings are real
    CK(cuMemsetD8Async(base, 1, total, st)); CK(cuStreamSynchronize(st));
    // steady state: unmap a page and map a pooled handle in its place (what a streamed page costs)
    for (size_t i = 0; i < n; i++) {
      double t = now_us(); CK(cuMemUnmap(base + i * page, page)); double t1 = now_us();
      CK(cuMemMap(base + i * page, page, 0, h[i], 0)); CK(cuMemSetAccess(base + i * page, page, &acc, 1)); double t2 = now_us();
      um.add(t1 - t); pooled.add(t2 - t);
    }
    // first use after the remap, against a second use: a cost the driver defers to first touch shows as the difference
    double tt = now_us(); CK(cuMemsetD8Async(base, 2, total, st)); CK(cuStreamSynchronize(st)); double touch1 = now_us() - tt;
    tt = now_us(); CK(cuMemsetD8Async(base, 3, total, st)); CK(cuStreamSynchronize(st)); double touch2 = now_us() - tt;
    for (size_t i = 0; i < n; i++) CK(cuMemUnmap(base + i * page, page));
    for (size_t i = 0; i < n; i++) { double t = now_us(); CK(cuMemRelease(h[i])); rl.add(now_us() - t); }
    CK(cuMemAddressFree(base, total));
    double per_gib = double(size_t(1) << 30) / page / 1000.0;
    double fresh = cr.med() + mp.med() + sa.med() + um.med() + rl.med();
    printf("%5zu MiB %6zu | %9.1f %9.1f %9.1f %9.1f %9.1f | %9.1f %9.1f | pooled %.2f ms/GiB (p99 page %.0f us), fresh %.2f ms/GiB, first touch after remap %.1f ms, second touch %.1f ms\n", page >> 20, n, cr.med(), mp.med(), sa.med(), um.med(), rl.med(), pooled.med(), fresh, pooled.med() * per_gib, pooled.p99(), fresh * per_gib, touch1 / 1000.0, touch2 / 1000.0);
  }
  // reference: what copying a GiB from pinned host memory costs
  CUdeviceptr d; CK(cuMemAlloc(&d, 256 << 20));
  double t = now_us(); for (int i = 0; i < 8; i++) CK(cuMemcpyHtoDAsync(d, host, 256 << 20, st)); CK(cuStreamSynchronize(st));
  printf("pinned host to device copy: %.1f ms/GiB\n", (now_us() - t) / 1000.0 / 2.0);
  return 0;
}
