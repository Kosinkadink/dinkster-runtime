/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include <tuple>

#if !defined(__CUDACC_RTC__)
#include "cuda_runtime.h"
#endif

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t status_ = call;                                                \
    if (status_ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(status_));                                    \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)


inline int get_current_device() {
    int device = 0;
    cudaGetDevice(&device);
    return device;
}

inline std::tuple<int, int> get_compute_capability(int device) {
    static int cached_major[32] = {};
    static int cached_minor[32] = {};
    const int idx = (device >= 0 && device < 32) ? device : 0;
    if (cached_major[idx] <= 0) {
        int capability_major = 8, capability_minor = 0;
        cudaDeviceGetAttribute(&capability_major, cudaDevAttrComputeCapabilityMajor, idx);
        cudaDeviceGetAttribute(&capability_minor, cudaDevAttrComputeCapabilityMinor, idx);
        cached_major[idx] = capability_major;
        cached_minor[idx] = capability_minor;
    }
    return {cached_major[idx], cached_minor[idx]};
}

inline int get_num_sm(int device) {
    static int cached_sms[32] = {};
    const int idx = (device >= 0 && device < 32) ? device : 0;
    if (cached_sms[idx] <= 0) {
        int multiprocessor_count = 128;
        cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, idx);
        cached_sms[idx] = multiprocessor_count;
    }
    return cached_sms[idx];
}
