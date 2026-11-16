#include "mpds/datatypes/tensor.hpp"
#ifdef MPDS_HAS_GSTREAMER_CUDA
#include "../utils/cuda_sync.hpp"
#endif
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mpds {

namespace {
constexpr std::array type_names{
    std::pair{DataType::Bool, "bool"},       std::pair{DataType::Int8, "int8"},
    std::pair{DataType::Int16, "int16"},     std::pair{DataType::Int32, "int32"},
    std::pair{DataType::Int64, "int64"},     std::pair{DataType::UInt8, "uint8"},
    std::pair{DataType::UInt16, "uint16"},   std::pair{DataType::UInt32, "uint32"},
    std::pair{DataType::UInt64, "uint64"},   std::pair{DataType::Float32, "float32"},
    std::pair{DataType::Float64, "float64"}, std::pair{DataType::Fraction, "fraction"},
    std::pair{DataType::String, "string"},   std::pair{DataType::Bytes, "bytes"},
    std::pair{DataType::Object, "object"},   std::pair{DataType::Tensor, "tensor"},
    std::pair{DataType::Image, "image"},
};
} // namespace

DataType parse_data_type(std::string_view name) {
    for (const auto& [type, text] : type_names)
        if (name == text)
            return type;
    throw std::invalid_argument("unknown MPDS datatype: " + std::string(name));
}

std::string_view data_type_name(DataType type) {
    for (const auto& [item, name] : type_names)
        if (type == item)
            return name;
    throw std::invalid_argument("unknown MPDS datatype");
}

std::vector<std::size_t> parse_shape(const jsoncons::ojson& value) {
    if (!value.is_array())
        throw std::invalid_argument("MPDS shape must be an array");
    std::vector<std::size_t> shape;
    for (const auto& dimension : value.array_range()) {
        if (!dimension.is_int64() && !dimension.is_uint64())
            throw std::invalid_argument("MPDS shape dimensions must be integers");
        if (dimension.is_int64() && dimension.as<std::int64_t>() <= 0)
            throw std::invalid_argument("MPDS shape dimensions must be positive");
        const auto number = dimension.as<std::uint64_t>();
        if (!number || number > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("MPDS shape dimensions must be positive and bounded");
        shape.push_back(static_cast<std::size_t>(number));
    }
    if (shape.empty())
        throw std::invalid_argument("MPDS shape must not be empty");
    return shape;
}

jsoncons::ojson serialize_shape(const std::vector<std::size_t>& shape) {
    if (shape.empty())
        throw std::invalid_argument("MPDS shape must not be empty");
    auto result = jsoncons::ojson::array();
    for (const auto dimension : shape) {
        if (!dimension)
            throw std::invalid_argument("MPDS shape dimensions must be positive");
        result.push_back(static_cast<std::uint64_t>(dimension));
    }
    return result;
}

CommonDataSpec CommonDataSpec::parse(const jsoncons::ojson& value) {
    if (!value.is_object() || !value.contains("type") || !value.at("type").is_string())
        throw std::invalid_argument("invalid MPDS datatype specification");
    CommonDataSpec spec;
    spec.type = parse_data_type(value.at("type").as<std::string>());
    if (value.contains("user_data"))
        spec.user_data = value.at("user_data");
    return spec;
}

jsoncons::ojson CommonDataSpec::serialize() const {
    validate();
    jsoncons::ojson result = jsoncons::ojson::object();
    result["type"] = std::string(data_type_name(type));
    if (user_data)
        result["user_data"] = *user_data;
    return result;
}

void CommonDataSpec::validate() const {
    (void)data_type_name(type);
}

ScalarSpec ScalarSpec::parse(const jsoncons::ojson& value) {
    ScalarSpec spec;
    static_cast<CommonDataSpec&>(spec) = CommonDataSpec::parse(value);
    spec.validate();
    return spec;
}

jsoncons::ojson ScalarSpec::serialize() const {
    validate();
    return CommonDataSpec::serialize();
}

void ScalarSpec::validate() const {
    CommonDataSpec::validate();
    if (type == DataType::Tensor || type == DataType::Image)
        throw std::invalid_argument("scalar specification requires a scalar datatype");
}

TensorSpec TensorSpec::parse(const jsoncons::ojson& value) {
    TensorSpec spec;
    static_cast<CommonDataSpec&>(spec) = CommonDataSpec::parse(value);
    if (value.contains("shape"))
        spec.shape = parse_shape(value.at("shape"));
    if (value.contains("dtype")) {
        if (!value.at("dtype").is_string())
            throw std::invalid_argument("invalid MPDS tensor dtype");
        spec.dtype = parse_data_type(value.at("dtype").as<std::string>());
    }
    spec.validate();
    return spec;
}

jsoncons::ojson TensorSpec::serialize() const {
    validate();
    auto result = CommonDataSpec::serialize();
    if (!shape.empty())
        result["shape"] = serialize_shape(shape);
    if (dtype)
        result["dtype"] = std::string(data_type_name(*dtype));
    return result;
}

void TensorSpec::validate() const {
    CommonDataSpec::validate();
    if (type != DataType::Tensor ||
        (!shape.empty() &&
         std::any_of(shape.begin(), shape.end(), [](std::size_t dimension) { return !dimension; })) ||
        (dtype && (*dtype == DataType::Object || *dtype == DataType::Tensor ||
                   *dtype == DataType::Image)))
        throw std::invalid_argument("invalid MPDS tensor specification");
    if (dtype)
        (void)data_type_name(*dtype);
}

void TensorSpec::validate(const Tensor& tensor) const {
    validate();
    const auto& view = tensor.view();
    if (!shape.empty()) {
        if (view.ndim != static_cast<std::int32_t>(shape.size()))
            throw std::invalid_argument("tensor rank does not match TensorSpec");
        for (std::size_t i = 0; i < shape.size(); ++i)
            if (view.shape[i] != static_cast<std::int64_t>(shape[i]))
                throw std::invalid_argument("tensor shape does not match TensorSpec");
    }
    if (!dtype)
        return;

    DLDataType expected{};
    switch (*dtype) {
    case DataType::Bool: expected = {kDLBool, 8, 1}; break;
    case DataType::Int8: expected = {kDLInt, 8, 1}; break;
    case DataType::Int16: expected = {kDLInt, 16, 1}; break;
    case DataType::Int32: expected = {kDLInt, 32, 1}; break;
    case DataType::Int64: expected = {kDLInt, 64, 1}; break;
    case DataType::UInt8: expected = {kDLUInt, 8, 1}; break;
    case DataType::UInt16: expected = {kDLUInt, 16, 1}; break;
    case DataType::UInt32: expected = {kDLUInt, 32, 1}; break;
    case DataType::UInt64: expected = {kDLUInt, 64, 1}; break;
    case DataType::Float32: expected = {kDLFloat, 32, 1}; break;
    case DataType::Float64: expected = {kDLFloat, 64, 1}; break;
    default: throw std::invalid_argument("tensor dtype is not representable in DLPack");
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
