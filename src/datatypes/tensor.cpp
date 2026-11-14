#include "mpds/datatypes/tensor.hpp"
#ifdef MPDS_HAS_GSTREAMER_CUDA
#include "../utils/cuda_sync.hpp"
#endif
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mpds {
namespace {

struct Owned {
    DLManagedTensorVersioned handle{};
    Buffer buffer;
    std::vector<std::int64_t> shape, strides;
};

struct Export {
    DLManagedTensorVersioned handle{};
    std::shared_ptr<DLManagedTensorVersioned> source;
    std::vector<std::int64_t> shape, strides;
};

std::size_t bytes_per_item(DLDataType dtype) {
    const auto bits = static_cast<unsigned>(dtype.bits) * dtype.lanes;
    if (!bits || bits % 8)
        throw std::invalid_argument("DLPack dtype must be byte-aligned");
    return bits / 8;
}

std::size_t total_bytes(const DLTensor& t) {
    auto count = bytes_per_item(t.dtype);
    if (t.ndim < 0 || (t.ndim && !t.shape))
        throw std::invalid_argument("invalid DLPack dimensions");
    for (int i = 0; i < t.ndim; ++i) {
        if (t.shape[i] < 0)
            throw std::invalid_argument("negative DLPack dimension");
        if (t.shape[i] && count > SIZE_MAX / static_cast<std::size_t>(t.shape[i]))
            throw std::overflow_error("DLPack tensor size overflow");
        count *= static_cast<std::size_t>(t.shape[i]);
    }
    return count;
}

void validate(const DLTensor& t) {
    const auto count = total_bytes(t);
    if (t.device.device_type != kDLCPU && t.device.device_type != kDLCUDA)
        throw std::invalid_argument("unsupported DLPack device");
    if (t.device.device_id < 0 || (t.device.device_type == kDLCPU && t.device.device_id))
        throw std::invalid_argument("invalid DLPack device index");
    if (count && !t.data)
        throw std::invalid_argument("nonempty DLPack tensor requires memory");
    for (int i = 0; t.strides && i < t.ndim; ++i)
        if (t.strides[i] < 0)
            throw std::invalid_argument("negative DLPack strides unsupported");
}

std::shared_ptr<DLManagedTensorVersioned> adopt(DLManagedTensorVersioned* ptr) {
    return {ptr, [](DLManagedTensorVersioned* p) {
                if (p && p->deleter)
                    p->deleter(p);
            }};
}

} // namespace

Tensor::Tensor(std::shared_ptr<DLManagedTensorVersioned> managed, std::optional<CudaStream> stream)
    : managed_(std::move(managed)), stream_(std::move(stream)) {
    validate(view());
}

Tensor::Tensor(Buffer buffer, DLDataType dtype, std::vector<std::int64_t> shape,
               std::vector<std::int64_t> strides, std::size_t offset) {
    auto owned = std::make_unique<Owned>();
    owned->buffer = std::move(buffer);
    stream_ = owned->buffer.stream();
    if (owned->buffer.device().type != DeviceType::CPU &&
        owned->buffer.device().type != DeviceType::CUDA)
        throw std::invalid_argument("unsupported tensor storage device");
    if (offset > owned->buffer.size())
        throw std::out_of_range("tensor byte offset exceeds allocation");
    owned->shape = std::move(shape);
    if (owned->shape.size() > INT32_MAX)
        throw std::overflow_error("DLPack tensor rank overflow");

    if (strides.empty() && !owned->shape.empty()) {
        strides.resize(owned->shape.size());
        std::int64_t stride = 1;
        for (std::size_t i = owned->shape.size(); i-- > 0;) {
            strides[i] = stride;
            if (owned->shape[i] < 0 || (owned->shape[i] && stride > INT64_MAX / owned->shape[i]))
                throw std::overflow_error("DLPack tensor stride overflow");
            stride *= owned->shape[i];
        }
    }
    owned->strides = std::move(strides);
    if (owned->strides.size() != owned->shape.size())
        throw std::invalid_argument("DLPack shape/stride rank mismatch");
    auto& handle = owned->handle;
    handle.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    handle.manager_ctx = owned.get();
    handle.deleter = [](DLManagedTensorVersioned* p) {
        delete static_cast<Owned*>(p->manager_ctx);
    };
    handle.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
    handle.dl_tensor = {const_cast<void*>(owned->buffer.opaque_address()),
                        {owned->buffer.device().type == DeviceType::CUDA ? kDLCUDA : kDLCPU,
                         owned->buffer.device().index},
                        static_cast<std::int32_t>(owned->shape.size()),
                        dtype,
                        owned->shape.data(),
                        owned->strides.empty() ? nullptr : owned->strides.data(),
                        offset};
    validate(handle.dl_tensor);

    // The buffer bounds-check applies to owned views; external DLPack
    // descriptors are guaranteed by their producers.
    const auto item = bytes_per_item(dtype);
    __int128 high = offset;
    for (std::size_t i = 0; i < owned->shape.size(); ++i)
        if (owned->shape[i])
            high += static_cast<__int128>(owned->shape[i] - 1) * owned->strides[i] * item;
    if (total_bytes(handle.dl_tensor) && high + item > owned->buffer.size())
        throw std::out_of_range("DLPack view exceeds its allocation");
    managed_ = adopt(&owned.release()->handle);
}

Tensor Tensor::from_dlpack(DLManagedTensorVersioned* handle, std::optional<CudaStream> stream) {
    if (!handle)
        throw std::invalid_argument("null DLPack managed tensor");
    auto owner = adopt(handle);
    if (handle->version.major != DLPACK_MAJOR_VERSION)
        throw std::invalid_argument("incompatible DLPack major version");
    return Tensor(std::move(owner), std::move(stream));
}

DLManagedTensorVersioned* Tensor::to_dlpack() const {
    auto out = std::make_unique<Export>();
    out->source = managed_;
    const auto& src = view();
    if (src.ndim)
        out->shape.assign(src.shape, src.shape + src.ndim);
    if (src.strides && src.ndim)
        out->strides.assign(src.strides, src.strides + src.ndim);
    out->handle = *managed_;
    out->handle.manager_ctx = out.get();
    out->handle.deleter = [](DLManagedTensorVersioned* p) {
        delete static_cast<Export*>(p->manager_ctx);
    };
    out->handle.dl_tensor.shape = src.ndim ? out->shape.data() : nullptr;
    out->handle.dl_tensor.strides = src.strides && src.ndim ? out->strides.data() : nullptr;
    out->handle.flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
    return &out.release()->handle;
}

Tensor Tensor::to_cpu() const {
    const auto& src = view();
    if (src.device.device_type == kDLCPU)
        return *this;
    if (src.device.device_type != kDLCUDA)
        throw std::invalid_argument("unsupported tensor device");

#ifndef MPDS_HAS_GSTREAMER_CUDA
    throw std::runtime_error("CUDA tensor transfer requires CUDA support in mpds-core");
#else
    const auto item = bytes_per_item(src.dtype);
    const auto count = total_bytes(src);
    __int128 extent = count ? item : 0;
    __int128 contiguous_stride = 1;
    for (int i = src.ndim; count && i-- > 0;) {
        const auto step = src.strides ? static_cast<__int128>(src.strides[i]) : contiguous_stride;
        extent += static_cast<__int128>(src.shape[i] - 1) * step * item;
        contiguous_stride *= src.shape[i];
    }
    if (extent > SIZE_MAX)
        throw std::overflow_error("tensor host-copy extent overflow");

    Bytes bytes(static_cast<std::size_t>(extent));
    if (!bytes.empty()) {
        utils::check_cuda(cuInit(0));
        auto address = reinterpret_cast<CUdeviceptr>(src.data) + src.byte_offset;
        CUcontext context = stream_ ? reinterpret_cast<CUcontext>(stream_->context) : nullptr;
        if (!context)
            utils::check_cuda(
                cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, address));
        if (!context)
            throw std::runtime_error("CUDA tensor allocation has no context");

        CUcontext previous = nullptr;
        utils::check_cuda(cuCtxGetCurrent(&previous));
        utils::check_cuda(cuCtxSetCurrent(context));
        try {
            if (stream_)
                utils::check_cuda(cuStreamSynchronize(reinterpret_cast<CUstream>(stream_->handle)));
            utils::check_cuda(cuMemcpyDtoH(bytes.data(), address, bytes.size()));
        } catch (...) {
            cuCtxSetCurrent(previous);
            throw;
        }
        utils::check_cuda(cuCtxSetCurrent(previous));
    }

    std::vector<std::int64_t> shape;
    if (src.ndim)
        shape.assign(src.shape, src.shape + src.ndim);
    std::vector<std::int64_t> strides;
    if (src.strides)
        strides.assign(src.strides, src.strides + src.ndim);
    return Tensor(Buffer::from_vector(std::move(bytes)), src.dtype, std::move(shape),
                  std::move(strides));
#endif
}

} // namespace mpds
