// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/buffer.hpp"
#include <cuda.h>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace mpds::utils {

inline void check_cuda(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* detail = nullptr;
        cuGetErrorString(result, &detail);
        throw std::runtime_error(detail ? detail : "CUDA operation failed");
    }
}

// Stable per-device CUDA stream used for the Python DLPack producer handshake.
struct CudaExchangeStream {
    CUdevice device{};
    CUcontext context = nullptr;
    CUstream stream = nullptr;

    explicit CudaExchangeStream(int index) {
        check_cuda(cuInit(0));
        check_cuda(cuDeviceGet(&device, index));
        check_cuda(cuDevicePrimaryCtxRetain(&context, device));
        CUcontext previous = nullptr;
        check_cuda(cuCtxGetCurrent(&previous));
        try {
            check_cuda(cuCtxSetCurrent(context));
            const auto result = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
            cuCtxSetCurrent(previous);
            check_cuda(result);
        } catch (...) {
            cuDevicePrimaryCtxRelease(device);
            throw;
        }
    }

    CudaExchangeStream(const CudaExchangeStream&) = delete;
    CudaExchangeStream& operator=(const CudaExchangeStream&) = delete;

    ~CudaExchangeStream() {
        CUcontext previous = nullptr;
        cuCtxGetCurrent(&previous);
        cuCtxSetCurrent(context);
        if (stream)
            cuStreamDestroy(stream);
        cuCtxSetCurrent(previous);
        cuDevicePrimaryCtxRelease(device);
    }

    CudaStream descriptor(const std::shared_ptr<CudaExchangeStream>& owner) const {
        return {
            .context = reinterpret_cast<std::uintptr_t>(context),
            .handle = reinterpret_cast<std::uintptr_t>(stream),
            .owner = owner,
        };
    }
};

inline std::shared_ptr<CudaExchangeStream> cuda_exchange_stream(int device) {
    static std::mutex mutex;
    static std::unordered_map<int, std::shared_ptr<CudaExchangeStream>> streams;
    std::lock_guard lock(mutex);
    auto& stream = streams[device];
    if (!stream)
        stream = std::make_shared<CudaExchangeStream>(device);
    return stream;
}

inline int cuda_context_device(CUcontext context) {
    CUcontext previous = nullptr;
    check_cuda(cuCtxGetCurrent(&previous));
    check_cuda(cuCtxSetCurrent(context));
    CUdevice device = 0;
    const auto queried = cuCtxGetDevice(&device);
    const auto restored = cuCtxSetCurrent(previous);
    check_cuda(queried);
    check_cuda(restored);
    return device;
}

// Wait asynchronously across CUDA contexts using an event, not a host barrier.
inline void wait_cuda_stream(const CudaStream& producer, const CudaStream& consumer) {
    if (!producer.context || !consumer.context)
        throw std::invalid_argument("CUDA stream context is unavailable");
    if (producer.context == consumer.context && producer.handle == consumer.handle)
        return;
    CUcontext previous = nullptr;
    check_cuda(cuCtxGetCurrent(&previous));
    CUevent event = nullptr;
    try {
        check_cuda(cuCtxSetCurrent(reinterpret_cast<CUcontext>(producer.context)));
        check_cuda(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
        check_cuda(cuEventRecord(event, reinterpret_cast<CUstream>(producer.handle)));
        check_cuda(cuCtxSetCurrent(reinterpret_cast<CUcontext>(consumer.context)));
        check_cuda(cuStreamWaitEvent(reinterpret_cast<CUstream>(consumer.handle), event, 0));
    } catch (...) {
        if (event)
            cuEventDestroy(event);
        cuCtxSetCurrent(previous);
        throw;
    }
    check_cuda(cuEventDestroy(event));
    check_cuda(cuCtxSetCurrent(previous));
}

inline void synchronize_cuda_stream(const CudaStream& producer) {
    if (!producer.context)
        throw std::invalid_argument("CUDA stream context is unavailable");
    CUcontext previous = nullptr;
    check_cuda(cuCtxGetCurrent(&previous));
    check_cuda(cuCtxSetCurrent(reinterpret_cast<CUcontext>(producer.context)));
    const auto synchronized = cuStreamSynchronize(reinterpret_cast<CUstream>(producer.handle));
    const auto restored = cuCtxSetCurrent(previous);
    check_cuda(synchronized);
    check_cuda(restored);
}

} // namespace mpds::utils
