// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>
#include <stdexcept>
#include <string>

namespace mpds::utils {
inline void check_cuda(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* detail = nullptr;
        cuGetErrorString(result, &detail);
        throw std::runtime_error(
            detail ? detail
                   : "CUDA operation failed: CUresult " + std::to_string(static_cast<int>(result)));
    }
}

inline CUcontext validate_cuda_pointer(CUdeviceptr address, int expected_device) {
    CUcontext context = nullptr;
    int device = -1;
    check_cuda(cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, address));
    check_cuda(cuPointerGetAttribute(&device, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, address));
    if (!context || device != expected_device)
        throw std::invalid_argument(
            "CUDA tensor pointer does not belong to its declared device: expected cuda:" +
            std::to_string(expected_device) + ", got " +
            (!context ? "null context" : "cuda:" + std::to_string(device)));
    return context;
}

inline void synchronize_cuda_stream(CUcontext context, CUstream stream) {
    if (!context)
        throw std::invalid_argument("CUDA stream context is unavailable");
    CUcontext previous = nullptr;
    check_cuda(cuCtxGetCurrent(&previous));
    check_cuda(cuCtxSetCurrent(context));
    const auto synchronized = cuStreamSynchronize(stream);
    const auto restored = cuCtxSetCurrent(previous);
    check_cuda(synchronized);
    check_cuda(restored);
}

inline void synchronize_cuda_context(CUcontext context) {
    if (!context)
        throw std::invalid_argument("CUDA context is unavailable");
    CUcontext previous = nullptr;
    check_cuda(cuCtxGetCurrent(&previous));
    check_cuda(cuCtxSetCurrent(context));
    const auto synchronized = cuCtxSynchronize();
    const auto restored = cuCtxSetCurrent(previous);
    check_cuda(synchronized);
    check_cuda(restored);
}
} // namespace mpds::utils
