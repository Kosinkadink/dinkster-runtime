// Forwards the CUDA header of the same name to the HIP compatibility layer. The kernels open the
// `nvcuda` namespace but use no WMMA fragments, so it stays empty.
#pragma once
#include "dk_cuda_compat.h"
namespace nvcuda {}
