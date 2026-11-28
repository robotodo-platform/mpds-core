// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/tensor.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/errors.hpp"
#ifdef MPDS_HAS_GSTREAMER_CUDA
#include "../utils/cuda_sync.hpp"
#endif
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mpds {

TensorSpec TensorSpec::parse(const nlohmann::ordered_json& value) {
    if (!value.is_object() || !value.contains("type") || !value.at("type").is_string() ||
        parse_data_type(value.at("type").get<std::string>()) != DataType::Tensor)
        throw std::invalid_argument("invalid MPDS tensor specification");
    TensorSpec spec;
    if (value.contains("user_data"))
        spec.user_data = value.at("user_data");
    if (value.contains("shape"))
        spec.shape = parse_shape(value.at("shape"));
    if (value.contains("dtype")) {
        if (!value.at("dtype").is_string())
            throw std::invalid_argument("invalid MPDS tensor dtype");
        spec.dtype = parse_data_type(value.at("dtype").get<std::string>());
    }
    spec.validate();
    return spec;
}

nlohmann::ordered_json TensorSpec::serialize() const {
    validate();
    auto result = nlohmann::ordered_json::object();
    result["type"] = "tensor";
    if (user_data)
        result["user_data"] = *user_data;
    if (shape)
        result["shape"] = serialize_shape(*shape);
    if (dtype)
        result["dtype"] = std::string(data_type_name(*dtype));
    return result;
}

void TensorSpec::validate() const {
    if (dtype &&
        (*dtype == DataType::Object || *dtype == DataType::Tensor || *dtype == DataType::Image))
        throw std::invalid_argument("invalid MPDS tensor specification");
    if (dtype)
        (void)data_type_name(*dtype);
}

void TensorSpec::validate(const Tensor& tensor) const {
    validate();
    const auto& view = tensor.view();
    if (shape) {
        if (view.ndim != static_cast<std::int32_t>(shape->size()))
            throw std::invalid_argument("tensor rank does not match TensorSpec");
        for (std::size_t i = 0; i < shape->size(); ++i)
            if (view.shape[i] != static_cast<std::int64_t>((*shape)[i]))
                throw std::invalid_argument("tensor shape does not match TensorSpec");
    }
    if (!dtype)
        return;

    DLDataType expected{};
    switch (*dtype) {
    case DataType::Bool:
        expected = {kDLBool, 8, 1};
        break;
    case DataType::Int8:
        expected = {kDLInt, 8, 1};
        break;
    case DataType::Int16:
        expected = {kDLInt, 16, 1};
        break;
    case DataType::Int32:
        expected = {kDLInt, 32, 1};
        break;
    case DataType::Int64:
        expected = {kDLInt, 64, 1};
        break;
    case DataType::UInt8:
        expected = {kDLUInt, 8, 1};
        break;
    case DataType::UInt16:
        expected = {kDLUInt, 16, 1};
        break;
    case DataType::UInt32:
        expected = {kDLUInt, 32, 1};
        break;
    case DataType::UInt64:
        expected = {kDLUInt, 64, 1};
        break;
    case DataType::Float32:
        expected = {kDLFloat, 32, 1};
        break;
    case DataType::Float64:
        expected = {kDLFloat, 64, 1};
        break;
    default:
        throw UnsupportedError("native tensor dtype is not implemented: " +
                               std::string(data_type_name(*dtype)));
    }
    if (view.dtype.code != expected.code || view.dtype.bits != expected.bits ||
        view.dtype.lanes != expected.lanes)
        throw std::invalid_argument("tensor dtype does not match TensorSpec");
}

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

template <typename Handle>
std::shared_ptr<Handle> adopt(Handle* ptr) {
    return {ptr, [](Handle* p) {
                if (p && p->deleter)
                    p->deleter(p);
            }};
}

} // namespace

class DLPackTensor final : public Tensor {
  public:
    DLPackTensor(std::shared_ptr<DLManagedTensorVersioned> managed,
                 std::optional<CudaStream> stream);
    DLPackTensor(Buffer buffer, DLDataType dtype, std::vector<std::int64_t> shape,
                 std::optional<std::vector<std::int64_t>> strides, std::size_t offset);

    std::span<const std::int64_t> shape() const noexcept override {
        const auto& tensor = view();
        return {tensor.shape, static_cast<std::size_t>(tensor.ndim)};
    }

    DLDataType dtype() const noexcept override {
        return view().dtype;
    }

    const DLTensor& view() const noexcept override {
        return managed_->dl_tensor;
    }

    const std::optional<CudaStream>& stream() const noexcept override {
        return stream_;
    }

    DLManagedTensorVersioned* to_dlpack() const override;

  private:
    std::shared_ptr<DLManagedTensorVersioned> managed_;
    std::optional<CudaStream> stream_;
};

std::shared_ptr<const Tensor> Tensor::cast(std::shared_ptr<const Tensor> tensor) {
    if (!tensor)
        throw std::invalid_argument("cannot cast null tensor");
    return tensor;
}

const Tensor& Tensor::cast(const Tensor& tensor) noexcept {
    return tensor;
}

std::shared_ptr<const Tensor> Tensor::cast(const Image& image) {
    return image.tensor();
}

std::shared_ptr<const Tensor> Tensor::cast(std::shared_ptr<const Image> image) {
    if (!image)
        throw std::invalid_argument("cannot cast null image to tensor");
    return cast(*image);
}

DLPackTensor::DLPackTensor(std::shared_ptr<DLManagedTensorVersioned> managed,
                           std::optional<CudaStream> stream)
    : managed_(std::move(managed)), stream_(std::move(stream)) {
    validate(view());
}

DLPackTensor::DLPackTensor(Buffer buffer, DLDataType dtype, std::vector<std::int64_t> shape,
                           std::optional<std::vector<std::int64_t>> strides, std::size_t offset) {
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

    if (!strides) {
        strides.emplace(owned->shape.size());
        std::int64_t stride = 1;
        for (std::size_t i = owned->shape.size(); i-- > 0;) {
            (*strides)[i] = stride;
            if (owned->shape[i] < 0 || (owned->shape[i] && stride > INT64_MAX / owned->shape[i]))
                throw std::overflow_error("DLPack tensor stride overflow");
            stride *= owned->shape[i];
        }
    }
    owned->strides = std::move(*strides);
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

std::shared_ptr<const Tensor> Tensor::from_buffer(Buffer buffer, DLDataType dtype,
                                                  std::vector<std::int64_t> shape,
                                                  std::optional<std::vector<std::int64_t>> strides,
                                                  std::size_t offset) {
    return std::make_shared<DLPackTensor>(std::move(buffer), dtype, std::move(shape),
                                          std::move(strides), offset);
}

std::shared_ptr<const Tensor> Tensor::from_dlpack(DLManagedTensorVersioned* handle,
                                                  std::optional<CudaStream> stream) {
    if (!handle)
        throw std::invalid_argument("null DLPack managed tensor");
    auto owner = adopt(handle);
    if (handle->version.major != DLPACK_MAJOR_VERSION)
        throw std::invalid_argument("incompatible DLPack major version");
    return std::make_shared<DLPackTensor>(std::move(owner), std::move(stream));
}

std::shared_ptr<const Tensor>
Tensor::from_dlpack(DLManagedTensor* handle, std::optional<CudaStream> stream) {
    if (!handle)
        throw std::invalid_argument("null legacy DLPack managed tensor");
    auto source = adopt(handle);
    struct Import {
        DLManagedTensorVersioned handle{};
        std::shared_ptr<DLManagedTensor> source;
    };
    auto owner = std::make_unique<Import>();
    owner->source = std::move(source);
    owner->handle.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    owner->handle.dl_tensor = owner->source->dl_tensor;
    owner->handle.manager_ctx = owner.get();
    owner->handle.deleter = [](DLManagedTensorVersioned* value) {
        delete static_cast<Import*>(value->manager_ctx);
    };
    return from_dlpack(&owner.release()->handle, std::move(stream));
}

DLManagedTensor* Tensor::to_legacy_dlpack() const {
    struct LegacyExport {
        DLManagedTensor handle{};
        std::shared_ptr<DLManagedTensorVersioned> source;
    };
    auto owner = std::make_unique<LegacyExport>();
    owner->source = adopt(this->to_dlpack());
    owner->handle.dl_tensor = owner->source->dl_tensor;
    owner->handle.manager_ctx = owner.get();
    owner->handle.deleter = [](DLManagedTensor* value) {
        delete static_cast<LegacyExport*>(value->manager_ctx);
    };
    return &owner.release()->handle;
}

DLManagedTensorVersioned* DLPackTensor::to_dlpack() const {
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

std::shared_ptr<const Tensor> Tensor::to_cpu() const {
    const auto& src = view();
    if (src.device.device_type == kDLCPU)
        // This API returns an owning handle, unlike the borrowed identity cast.
        // Exporting a view preserves the allocation without copying its data.
        return from_dlpack(to_dlpack(), stream());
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

    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(extent));
    if (!bytes.empty()) {
        utils::check_cuda(cuInit(0));
        auto address = reinterpret_cast<CUdeviceptr>(src.data) + src.byte_offset;
        CUcontext context = stream() ? reinterpret_cast<CUcontext>(stream()->context) : nullptr;
        if (!context)
            utils::check_cuda(
                cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, address));
        if (!context)
            throw std::runtime_error("CUDA tensor allocation has no context");

        CUcontext previous = nullptr;
        utils::check_cuda(cuCtxGetCurrent(&previous));
        utils::check_cuda(cuCtxSetCurrent(context));
        try {
            if (stream())
                utils::check_cuda(
                    cuStreamSynchronize(reinterpret_cast<CUstream>(stream()->handle)));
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
    return from_buffer(Buffer::from_vector(std::move(bytes)), src.dtype, std::move(shape),
                       std::move(strides));
#endif
}

} // namespace mpds
