// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/tensor.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/errors.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mpds {

namespace {

DLDataType to_dl_dtype(TensorDType dtype) {
    std::uint8_t code = 0;
    switch (dtype.code) {
    case TensorDTypeCode::Int:
        code = kDLInt;
        break;
    case TensorDTypeCode::UInt:
        code = kDLUInt;
        break;
    case TensorDTypeCode::Float:
        code = kDLFloat;
        break;
    case TensorDTypeCode::OpaqueHandle:
        code = kDLOpaqueHandle;
        break;
    case TensorDTypeCode::BFloat:
        code = kDLBfloat;
        break;
    case TensorDTypeCode::Complex:
        code = kDLComplex;
        break;
    case TensorDTypeCode::Bool:
        code = kDLBool;
        break;
    }
    return {code, dtype.bits, dtype.lanes};
}

TensorDType from_dl_dtype(DLDataType dtype) {
    TensorDTypeCode code;
    switch (dtype.code) {
    case kDLInt:
        code = TensorDTypeCode::Int;
        break;
    case kDLUInt:
        code = TensorDTypeCode::UInt;
        break;
    case kDLFloat:
        code = TensorDTypeCode::Float;
        break;
    case kDLOpaqueHandle:
        code = TensorDTypeCode::OpaqueHandle;
        break;
    case kDLBfloat:
        code = TensorDTypeCode::BFloat;
        break;
    case kDLComplex:
        code = TensorDTypeCode::Complex;
        break;
    case kDLBool:
        code = TensorDTypeCode::Bool;
        break;
    default:
        throw UnsupportedError("unsupported DLPack tensor dtype code: " +
                               std::to_string(dtype.code));
    }
    return {code, dtype.bits, dtype.lanes};
}

DLDeviceType to_dl_device_type(DeviceType type) {
    switch (type) {
    case DeviceType::CPU: return kDLCPU;
    case DeviceType::CUDA: return kDLCUDA;
    case DeviceType::WebGPU: return kDLWebGPU;
    case DeviceType::Auto: break;
    }
    throw std::invalid_argument("tensor storage requires a concrete device: " +
                                (type == DeviceType::Auto
                                     ? std::string("auto")
                                     : std::to_string(static_cast<int>(type))));
}

TensorDType tensor_dtype(DataType dtype) {
    switch (dtype) {
    case DataType::Bool:
        return {TensorDTypeCode::Bool, 8, 1};
    case DataType::Int8:
        return {TensorDTypeCode::Int, 8, 1};
    case DataType::Int16:
        return {TensorDTypeCode::Int, 16, 1};
    case DataType::Int32:
        return {TensorDTypeCode::Int, 32, 1};
    case DataType::Int64:
        return {TensorDTypeCode::Int, 64, 1};
    case DataType::UInt8:
        return {TensorDTypeCode::UInt, 8, 1};
    case DataType::UInt16:
        return {TensorDTypeCode::UInt, 16, 1};
    case DataType::UInt32:
        return {TensorDTypeCode::UInt, 32, 1};
    case DataType::UInt64:
        return {TensorDTypeCode::UInt, 64, 1};
    case DataType::Float32:
        return {TensorDTypeCode::Float, 32, 1};
    case DataType::Float64:
        return {TensorDTypeCode::Float, 64, 1};
    default:
        throw UnsupportedError("MPDS datatype is not a tensor element type: " +
                               std::string(data_type_name(dtype)));
    }
}

struct TensorLayout {
    std::size_t elements = 0;
    std::size_t item_size = 0;
    std::size_t bytes = 0;
    __int128 min_offset = 0;
    __int128 max_offset = 0;
    std::size_t span = 0;
    bool contiguous = true;
};

TensorLayout tensor_layout(const DLTensor& tensor) {
    if (tensor.ndim < 0 || (tensor.ndim && !tensor.shape))
        throw std::invalid_argument("invalid DLPack dimensions: ndim=" +
                                    std::to_string(tensor.ndim));
    const auto bits = static_cast<unsigned>(tensor.dtype.bits) * tensor.dtype.lanes;
    if (!bits || bits % 8)
        throw std::invalid_argument("DLPack dtype must be byte-aligned: bits=" +
                                    std::to_string(tensor.dtype.bits) +
                                    ", lanes=" + std::to_string(tensor.dtype.lanes));

    TensorLayout result;
    result.item_size = bits / 8;
    result.elements = 1;
    for (int i = 0; i < tensor.ndim; ++i) {
        if (tensor.shape[i] < 0)
            throw std::invalid_argument("negative DLPack dimension: shape[" + std::to_string(i) +
                                        "]=" + std::to_string(tensor.shape[i]));
        const auto dimension = static_cast<std::size_t>(tensor.shape[i]);
        if (dimension && result.elements > SIZE_MAX / dimension)
            throw std::overflow_error("DLPack tensor element count overflow at axis " +
                                      std::to_string(i) + ": dim=" + std::to_string(dimension));
        result.elements *= dimension;
    }
    if (result.elements > SIZE_MAX / result.item_size)
        throw std::overflow_error("DLPack tensor byte count overflow: elements=" +
                                  std::to_string(result.elements) +
                                  ", item_size=" + std::to_string(result.item_size));
    result.bytes = result.elements * result.item_size;
    if (!result.elements)
        return result;

    __int128 expected_stride = 1;
    for (int axis = tensor.ndim; axis-- > 0;) {
        const auto stride = tensor.strides ? tensor.strides[axis] : expected_stride;
        if (tensor.shape[axis] > 1 && stride != expected_stride)
            result.contiguous = false;
        const auto steps = static_cast<__int128>(tensor.shape[axis] - 1) * stride;
        if (steps > static_cast<__int128>(SIZE_MAX / result.item_size) ||
            steps < -static_cast<__int128>(SIZE_MAX / result.item_size))
            throw std::overflow_error("tensor span overflow at axis " + std::to_string(axis));
        const auto delta = steps * result.item_size;
        result.min_offset += std::min<__int128>(0, delta);
        result.max_offset += std::max<__int128>(0, delta);
        if (result.max_offset - result.min_offset > SIZE_MAX)
            throw std::overflow_error("tensor span overflow at axis " + std::to_string(axis));
        expected_stride *= tensor.shape[axis];
        if (expected_stride > std::numeric_limits<std::int64_t>::max())
            throw std::overflow_error("DLPack contiguous stride overflow at axis " +
                                      std::to_string(axis));
    }
    const auto span = result.max_offset - result.min_offset + result.item_size;
    if (span > SIZE_MAX)
        throw std::overflow_error("tensor span overflow: ndim=" + std::to_string(tensor.ndim));
    result.span = static_cast<std::size_t>(span);
    return result;
}

std::size_t checked_offset(std::uint64_t byte_offset, __int128 relative) {
    const auto absolute = static_cast<__int128>(byte_offset) + relative;
    if (absolute < 0 || absolute > std::numeric_limits<std::size_t>::max())
        throw std::out_of_range("tensor view exceeds its allocation: byte_offset=" +
                                std::to_string(byte_offset));
    return static_cast<std::size_t>(absolute);
}

void validate(const DLTensor& tensor) {
    (void)from_dl_dtype(tensor.dtype);
    const auto layout = tensor_layout(tensor);
    if (tensor.device.device_type == 0 || tensor.device.device_id < 0 ||
        (tensor.device.device_type == kDLCPU && tensor.device.device_id))
        throw std::invalid_argument(
            "invalid DLPack device index: device_type=" + std::to_string(tensor.device.device_type) +
            ", device_id=" + std::to_string(tensor.device.device_id));
    if (layout.elements && !tensor.data)
        throw std::invalid_argument("nonempty DLPack tensor requires memory: elements=" +
                                    std::to_string(layout.elements));
    if (layout.elements) {
        const auto low = static_cast<__int128>(tensor.byte_offset) + layout.min_offset;
        const auto high = static_cast<__int128>(tensor.byte_offset) + layout.max_offset +
                          static_cast<__int128>(layout.item_size);
        const auto address = static_cast<__int128>(reinterpret_cast<std::uintptr_t>(tensor.data));
        if (address + low < 0 || address + high >
                std::numeric_limits<std::uintptr_t>::max())
            throw std::out_of_range("DLPack tensor address range overflows: byte_offset=" +
                                    std::to_string(tensor.byte_offset));
    }
}

template <typename Handle> std::shared_ptr<Handle> adopt(Handle* ptr) {
    return {ptr, [](Handle* p) {
                if (p && p->deleter)
                    p->deleter(p);
            }};
}


} // namespace

TensorSpec TensorSpec::parse(const nlohmann::ordered_json& value) {
    if (!value.is_object() || !value.contains("type") || !value.at("type").is_string() ||
        parse_data_type(value.at("type").get<std::string>()) != DataType::Tensor)
        throw std::invalid_argument("invalid MPDS tensor specification: " + value.dump());
    TensorSpec spec;
    if (value.contains("shape"))
        spec.shape = parse_shape(value.at("shape"));
    if (value.contains("dtype")) {
        if (!value.at("dtype").is_string())
            throw std::invalid_argument("invalid MPDS tensor dtype: " + value.at("dtype").dump());
        spec.dtype = parse_data_type(value.at("dtype").get<std::string>());
    }
    spec.validate();
    return spec;
}

nlohmann::ordered_json TensorSpec::serialize() const {
    validate();
    auto result = nlohmann::ordered_json::object();
    result["type"] = "tensor";
    if (shape)
        result["shape"] = serialize_shape(*shape);
    if (dtype)
        result["dtype"] = std::string(data_type_name(*dtype));
    return result;
}

void TensorSpec::validate() const {
    if (dtype &&
        (*dtype == DataType::Object || *dtype == DataType::Tensor || *dtype == DataType::Image))
        throw std::invalid_argument("invalid MPDS tensor specification: unsupported dtype " +
                                    std::string(data_type_name(*dtype)));
    if (dtype)
        (void)data_type_name(*dtype);
}

void TensorSpec::validate(const Tensor& tensor) const {
    validate();
    const auto actual_shape = tensor.shape();
    if (shape) {
        if (actual_shape.size() != shape->size())
            throw std::invalid_argument("tensor rank does not match TensorSpec: got " +
                                        std::to_string(actual_shape.size()) + ", expected " +
                                        std::to_string(shape->size()));
        for (std::size_t i = 0; i < shape->size(); ++i)
            if (actual_shape[i] != static_cast<std::int64_t>((*shape)[i]))
                throw std::invalid_argument(
                    "tensor shape does not match TensorSpec: axis " + std::to_string(i) + " got " +
                    std::to_string(actual_shape[i]) + ", expected " + std::to_string((*shape)[i]));
    }
    if (!dtype)
        return;
    const auto actual_dtype = tensor.dtype();
    if (actual_dtype != tensor_dtype(*dtype))
        throw std::invalid_argument("tensor dtype does not match TensorSpec: expected " +
                                    std::string(data_type_name(*dtype)) + ", got code=" +
                                    std::to_string(static_cast<int>(actual_dtype.code)) +
                                    ", bits=" + std::to_string(actual_dtype.bits) +
                                    ", lanes=" + std::to_string(actual_dtype.lanes));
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


} // namespace

class DLPackTensor final : public Tensor {
  public:
    explicit DLPackTensor(std::shared_ptr<DLManagedTensorVersioned> managed);
    DLPackTensor(Buffer buffer, TensorDType dtype, std::vector<std::int64_t> shape,
                 std::optional<std::vector<std::int64_t>> strides, std::size_t offset);

    std::span<const std::int64_t> shape() const noexcept override {
        const auto& tensor = managed_->dl_tensor;
        return {tensor.shape, static_cast<std::size_t>(tensor.ndim)};
    }

    TensorDType dtype() const noexcept override {
        return from_dl_dtype(managed_->dl_tensor.dtype);
    }

    DLManagedTensorVersioned* to_dlpack() const override;

  private:
    std::shared_ptr<DLManagedTensorVersioned> managed_;
};

DLPackTensor::DLPackTensor(std::shared_ptr<DLManagedTensorVersioned> managed)
    : managed_(std::move(managed)) {
    validate(managed_->dl_tensor);
}

DLPackTensor::DLPackTensor(Buffer buffer, TensorDType dtype, std::vector<std::int64_t> shape,
                           std::optional<std::vector<std::int64_t>> strides,
                           std::size_t offset) {
    auto owned = std::make_unique<Owned>();
    owned->buffer = std::move(buffer);
    const auto device_type = to_dl_device_type(owned->buffer.device().type);
    if (offset > owned->buffer.size())
        throw std::out_of_range("tensor byte offset exceeds allocation: offset=" +
                                std::to_string(offset) +
                                ", size=" + std::to_string(owned->buffer.size()));
    owned->shape = std::move(shape);
    if (owned->shape.size() > INT32_MAX)
        throw std::overflow_error("DLPack tensor rank overflow: " +
                                  std::to_string(owned->shape.size()));

    if (!strides) {
        strides.emplace(owned->shape.size());
        std::int64_t stride = 1;
        for (std::size_t i = owned->shape.size(); i-- > 0;) {
            (*strides)[i] = stride;
            if (owned->shape[i] < 0 ||
                (owned->shape[i] && stride > INT64_MAX / owned->shape[i]))
                throw std::overflow_error("DLPack tensor stride overflow at axis " +
                                          std::to_string(i) +
                                          ": dim=" + std::to_string(owned->shape[i]));
            stride *= owned->shape[i];
        }
    }
    owned->strides = std::move(*strides);
    if (owned->strides.size() != owned->shape.size())
        throw std::invalid_argument("DLPack shape/stride rank mismatch: shape=" +
                                    std::to_string(owned->shape.size()) +
                                    ", strides=" + std::to_string(owned->strides.size()));
    auto& handle = owned->handle;
    handle.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    handle.manager_ctx = owned.get();
    handle.deleter = [](DLManagedTensorVersioned* p) {
        delete static_cast<Owned*>(p->manager_ctx);
    };
    handle.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
    handle.dl_tensor = {const_cast<void*>(owned->buffer.opaque_address()),
                        {device_type, owned->buffer.device().id},
                        static_cast<std::int32_t>(owned->shape.size()),
                        to_dl_dtype(dtype),
                        owned->shape.data(),
                        owned->strides.empty() ? nullptr : owned->strides.data(),
                        offset};
    validate(handle.dl_tensor);
    const auto layout = tensor_layout(handle.dl_tensor);
    if (layout.elements) {
        const auto low = checked_offset(offset, layout.min_offset);
        const auto high = checked_offset(offset, layout.max_offset + layout.item_size);
        if (high > owned->buffer.size() || low > high)
            throw std::out_of_range("DLPack view exceeds its allocation: range=[" +
                                    std::to_string(low) + ", " + std::to_string(high) +
                                    "), size=" + std::to_string(owned->buffer.size()));
    }
    managed_ = adopt(&owned.release()->handle);
}

std::shared_ptr<const Tensor>
Tensor::from_buffer(Buffer buffer, TensorDType dtype, std::vector<std::int64_t> shape,
                    std::optional<std::vector<std::int64_t>> strides, std::size_t offset) {
    return std::make_shared<DLPackTensor>(std::move(buffer), dtype, std::move(shape),
                                          std::move(strides), offset);
}

std::shared_ptr<const Tensor> Tensor::from_dlpack(DLManagedTensorVersioned* handle) {
    if (!handle)
        throw std::invalid_argument("null DLPack managed tensor");
    auto owner = adopt(handle);
    if (handle->version.major != DLPACK_MAJOR_VERSION)
        throw std::invalid_argument("incompatible DLPack major version: got " +
                                    std::to_string(handle->version.major) + ", expected " +
                                    std::to_string(DLPACK_MAJOR_VERSION));
    return std::make_shared<DLPackTensor>(std::move(owner));
}

std::shared_ptr<const Tensor> Tensor::from_dlpack(DLManagedTensor* handle) {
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
    return from_dlpack(&owner.release()->handle);
}

DLManagedTensor* Tensor::to_dlpack_legacy() const {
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
    const auto& src = managed_->dl_tensor;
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

std::shared_ptr<const Tensor> Tensor::copy(std::optional<DeviceSpec> requested,
                                           bool deep) const {
    if (deep)
        throw UnsupportedError("deep tensor copies are not implemented");

    auto source_owner = adopt(to_dlpack());
    const auto& source = source_owner->dl_tensor;
    validate(source);
    if (requested) {
        if (requested->type == DeviceType::Auto || requested->id < 0 ||
            (requested->type == DeviceType::CPU && requested->id != 0))
            throw std::invalid_argument(
                "invalid tensor copy target device: type=" +
                std::to_string(static_cast<int>(requested->type)) +
                ", id=" + std::to_string(requested->id));
        if (to_dl_device_type(requested->type) != source.device.device_type ||
            requested->id != source.device.device_id)
            throw UnsupportedError(
                "tensor device transfer is not supported: target=" + requested->serialize() +
                ", source device_type=" + std::to_string(source.device.device_type) +
                ", device_id=" + std::to_string(source.device.device_id));
    }
    return std::make_shared<DLPackTensor>(std::move(source_owner));
}

Buffer Tensor::to_buffer() const {
    auto owner = adopt(to_dlpack());
    const auto& tensor = owner->dl_tensor;
    validate(tensor);
    if (tensor.device.device_type != kDLCPU)
        throw UnsupportedError(
            "to_buffer requires CPU tensor storage: device_type=" +
            std::to_string(tensor.device.device_type) +
            ", device_id=" + std::to_string(tensor.device.device_id));
    const auto layout = tensor_layout(tensor);
    if (!layout.elements)
        return Buffer::from_vector({});
    const auto first_offset = tensor.byte_offset;
    if (layout.contiguous) {
        const auto* first = static_cast<const std::uint8_t*>(tensor.data) + first_offset;
        return Buffer::wrap(owner, first, layout.bytes, {});
    }

    // Copy contiguous inner runs, e.g. an entire padded image row.
    std::size_t run = layout.item_size;
    int outer_rank = tensor.ndim;
    while (outer_rank > 0) {
        const auto axis = outer_rank - 1;
        if (tensor.shape[axis] > 1 &&
            tensor.strides[axis] != static_cast<std::int64_t>(run / layout.item_size))
            break;
        run *= static_cast<std::size_t>(tensor.shape[axis]);
        --outer_rank;
    }

    Bytes bytes(layout.bytes);
    std::vector<std::size_t> coordinates(outer_rank, 0);
    const auto base = static_cast<__int128>(reinterpret_cast<std::uintptr_t>(tensor.data)) +
                      tensor.byte_offset;
    __int128 offset = 0;
    for (std::size_t index = 0; index < bytes.size(); index += run) {
        const auto* source = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(base + offset));
        std::memcpy(bytes.data() + index, source, run);
        for (int axis = outer_rank; axis-- > 0;) {
            const auto step = static_cast<__int128>(tensor.strides[axis]) * layout.item_size;
            if (++coordinates[axis] < static_cast<std::size_t>(tensor.shape[axis])) {
                offset += step;
                break;
            }
            offset -= static_cast<__int128>(coordinates[axis] - 1) * step;
            coordinates[axis] = 0;
        }
    }
    return Buffer::from_vector(std::move(bytes));
}

} // namespace mpds
