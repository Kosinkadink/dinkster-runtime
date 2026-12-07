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
    static int cached_device = -1;
    if (cached_device < 0) {
        int device = 0;
        cudaGetDevice(&device);
        cached_device = device;
    }
    return cached_device;
}

inline std::tuple<int, int> get_compute_capability(int device) {
    static int cached_major = -1;
    static int cached_minor = -1;
    if (cached_major < 0) {
        int capability_major = 8, capability_minor = 0;
        cudaDeviceGetAttribute(&capability_major, cudaDevAttrComputeCapabilityMajor, device);
        cudaDeviceGetAttribute(&capability_minor, cudaDevAttrComputeCapabilityMinor, device);
        cached_major = capability_major;
        cached_minor = capability_minor;
    }
    return {cached_major, cached_minor};
}

inline int get_num_sm(int device) {
    static int cached_sms = -1;
    if (cached_sms < 0) {
        int multiprocessor_count = 128;
        cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, device);
        cached_sms = multiprocessor_count;
    }
    return cached_sms;
}
