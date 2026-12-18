// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/tensor.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/errors.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mpds {

namespace {

constexpr char native_endian_char() noexcept {
    return std::endian::native == std::endian::little ? '<' : '>';
}

DLDataType to_dl_dtype(const TensorDType& dtype) {
    if (!dtype.is_dlpack_compatible())
        throw UnsupportedError("tensor dtype is not representable in DLPack: " +
                               dtype.to_string());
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
    default:
        throw UnsupportedError("tensor dtype is not representable in DLPack: " +
                               dtype.to_string());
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

TensorLayout compute_layout(std::span<const std::int64_t> shape,
                            const std::int64_t* strides,
                            std::size_t item_size) {
    TensorLayout result;
    result.item_size = item_size;
    result.elements = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] < 0)
            throw std::invalid_argument("negative tensor dimension: shape[" + std::to_string(i) +
                                        "]=" + std::to_string(shape[i]));
        const auto dimension = static_cast<std::size_t>(shape[i]);
        if (dimension && result.elements > SIZE_MAX / dimension)
            throw std::overflow_error("tensor element count overflow at axis " +
                                      std::to_string(i) + ": dim=" + std::to_string(dimension));
        result.elements *= dimension;
    }
    if (item_size && result.elements > SIZE_MAX / item_size)
        throw std::overflow_error("tensor byte count overflow: elements=" +
                                  std::to_string(result.elements) +
                                  ", item_size=" + std::to_string(item_size));
    result.bytes = result.elements * item_size;
    if (!result.elements || !item_size)
        return result;

    __int128 expected_stride = 1;
    for (std::size_t axis = shape.size(); axis-- > 0;) {
        const auto stride = strides ? strides[axis] : expected_stride;
        if (shape[axis] > 1 && stride != expected_stride)
            result.contiguous = false;
        const auto steps = static_cast<__int128>(shape[axis] - 1) * stride;
        if (steps > static_cast<__int128>(SIZE_MAX / item_size) ||
            steps < -static_cast<__int128>(SIZE_MAX / item_size))
            throw std::overflow_error("tensor span overflow at axis " + std::to_string(axis));
        const auto delta = steps * item_size;
        result.min_offset += std::min<__int128>(0, delta);
        result.max_offset += std::max<__int128>(0, delta);
        if (result.max_offset - result.min_offset > SIZE_MAX)
            throw std::overflow_error("tensor span overflow at axis " + std::to_string(axis));
        expected_stride *= shape[axis];
        if (expected_stride > std::numeric_limits<std::int64_t>::max())
            throw std::overflow_error("tensor contiguous stride overflow at axis " +
                                      std::to_string(axis));
    }
    const auto span = result.max_offset - result.min_offset + item_size;
    if (span > SIZE_MAX)
        throw std::overflow_error("tensor span overflow: ndim=" + std::to_string(shape.size()));
    result.span = static_cast<std::size_t>(span);
    return result;
}

TensorLayout tensor_layout(const DLTensor& tensor) {
    if (tensor.ndim < 0 || (tensor.ndim && !tensor.shape))
        throw std::invalid_argument("invalid DLPack dimensions: ndim=" +
                                    std::to_string(tensor.ndim));
    const auto bits = static_cast<unsigned>(tensor.dtype.bits) * tensor.dtype.lanes;
    if (!bits || bits % 8)
        throw std::invalid_argument("DLPack dtype must be byte-aligned: bits=" +
                                    std::to_string(tensor.dtype.bits) +
                                    ", lanes=" + std::to_string(tensor.dtype.lanes));
    const std::span<const std::int64_t> shape(tensor.shape,
                                              static_cast<std::size_t>(tensor.ndim));
    return compute_layout(shape, tensor.strides, bits / 8);
}

std::size_t checked_offset(std::uint64_t byte_offset, __int128 relative) {
    const auto absolute = static_cast<__int128>(byte_offset) + relative;
    if (absolute < 0 || absolute > std::numeric_limits<std::size_t>::max())
        throw std::out_of_range("tensor view exceeds its allocation: byte_offset=" +
                                std::to_string(byte_offset));
    return static_cast<std::size_t>(absolute);
}

void validate_dlpack(const DLTensor& tensor) {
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

Buffer pack_strided(const void* data, std::uint64_t byte_offset,
                    std::span<const std::int64_t> shape,
                    const std::int64_t* strides,
                    const TensorLayout& layout) {
    // Copy contiguous inner runs, e.g. an entire padded image row.
    std::size_t run = layout.item_size;
    std::size_t outer_rank = shape.size();
    while (outer_rank > 0) {
        const auto axis = outer_rank - 1;
        if (shape[axis] > 1 &&
            strides[axis] != static_cast<std::int64_t>(run / layout.item_size))
            break;
        run *= static_cast<std::size_t>(shape[axis]);
        --outer_rank;
    }

    Bytes bytes(layout.bytes);
    std::vector<std::size_t> coordinates(outer_rank, 0);
    const auto base = static_cast<__int128>(reinterpret_cast<std::uintptr_t>(data)) +
                      byte_offset;
    __int128 offset = 0;
    for (std::size_t index = 0; index < bytes.size(); index += run) {
        const auto* source =
            reinterpret_cast<const void*>(static_cast<std::uintptr_t>(base + offset));
        std::memcpy(bytes.data() + index, source, run);
        for (std::size_t axis = outer_rank; axis-- > 0;) {
            const auto step = static_cast<__int128>(strides[axis]) * layout.item_size;
            if (++coordinates[axis] < static_cast<std::size_t>(shape[axis])) {
                offset += step;
                break;
            }
            offset -= static_cast<__int128>(coordinates[axis] - 1) * step;
            coordinates[axis] = 0;
        }
    }
    return Buffer::from_vector(std::move(bytes));
}

template <typename Handle> std::shared_ptr<Handle> adopt(Handle* ptr) {
    return {ptr, [](Handle* p) {
                if (p && p->deleter)
                    p->deleter(p);
            }};
}

std::size_t parse_decimal_size(std::string_view text, std::string_view full) {
    if (text.empty())
        throw std::invalid_argument("invalid tensor dtype width: " + std::string(full));
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("invalid tensor dtype width: " + std::string(full));
    return value;
}

} // namespace

std::size_t TensorDType::byte_size() const noexcept {
    if (!descriptor.empty() || code == TensorDTypeCode::Bytes ||
        code == TensorDTypeCode::Unicode || code == TensorDTypeCode::Datetime ||
        code == TensorDTypeCode::Timedelta)
        return itemsize;
    return (static_cast<std::size_t>(bits) * lanes) / 8;
}

bool TensorDType::is_dlpack_compatible() const noexcept {
    if (!descriptor.empty())
        return false;
    switch (code) {
    case TensorDTypeCode::Int:
    case TensorDTypeCode::UInt:
    case TensorDTypeCode::Float:
    case TensorDTypeCode::OpaqueHandle:
    case TensorDTypeCode::BFloat:
    case TensorDTypeCode::Complex:
    case TensorDTypeCode::Bool:
        break;
    default:
        return false;
    }
    const auto total_bits = static_cast<unsigned>(bits) * lanes;
    return total_bits > 0 && (total_bits % 8) == 0;
}

std::string TensorDType::to_string() const {
    if (!descriptor.empty()) {
        if (descriptor[0] == '=') {
            std::string normalized = descriptor;
            normalized[0] = native_endian_char();
            return normalized;
        }
        return descriptor;
    }
    if (lanes != 1 || (bits % 8) != 0)
        throw UnsupportedError(
            "tensor dtype requires single-lane, byte-aligned elements: bits=" +
            std::to_string(bits) + ", lanes=" + std::to_string(lanes));
    const std::size_t size = bits / 8;
    char kind = 0;
    switch (code) {
    case TensorDTypeCode::Bool:
        if (size == 1)
            kind = 'b';
        break;
    case TensorDTypeCode::Int:
        if (size == 1 || size == 2 || size == 4 || size == 8)
            kind = 'i';
        break;
    case TensorDTypeCode::UInt:
        if (size == 1 || size == 2 || size == 4 || size == 8)
            kind = 'u';
        break;
    case TensorDTypeCode::Float:
        if (size == 2 || size == 4 || size == 8)
            kind = 'f';
        break;
    case TensorDTypeCode::Complex:
        if (size == 8 || size == 16)
            kind = 'c';
        break;
    default:
        break;
    }
    if (!kind)
        throw UnsupportedError("unsupported tensor dtype: code=" +
                               std::to_string(static_cast<int>(code)) +
                               ", bits=" + std::to_string(bits));
    const char order = size == 1 ? '|' : native_endian_char();
    return std::string(1, order) + kind + std::to_string(size);
}

TensorDType TensorDType::parse(std::string_view text) {
    if (text.size() < 3)
        throw std::invalid_argument("invalid tensor dtype: " + std::string(text));
    const char order = text[0];
    if (order != '|' && order != '<' && order != '>' && order != '=')
        throw std::invalid_argument("invalid tensor dtype byte order: " + std::string(text));
    const char kind = text[1];
    const char native = native_endian_char();
    const char effective_order = (order == '=') ? native : order;

    if (kind == 'S') {
        if (order != '|')
            throw std::invalid_argument("invalid byte-string dtype byte order: " +
                                        std::string(text));
        const auto width = parse_decimal_size(text.substr(2), text);
        return TensorDType{
            .code = TensorDTypeCode::Bytes,
            .bits = 0,
            .lanes = 1,
            .descriptor = "|S" + std::to_string(width),
            .itemsize = width,
        };
    }

    if (kind == 'U') {
        const auto chars = parse_decimal_size(text.substr(2), text);
        if (chars > SIZE_MAX / 4)
            throw std::overflow_error("unicode tensor dtype width overflow: " + std::string(text));
        if (chars > 0 && order == '|')
            throw std::invalid_argument("invalid unicode dtype byte order: " + std::string(text));
        const char stored_order = (chars == 0 && order == '|') ? '|' : effective_order;
        return TensorDType{
            .code = TensorDTypeCode::Unicode,
            .bits = 0,
            .lanes = 1,
            .descriptor = std::string(1, stored_order) + "U" + std::to_string(chars),
            .itemsize = chars * 4,
        };
    }

    if (kind == 'M' || kind == 'm') {
        if (order == '|')
            throw std::invalid_argument("invalid datetime/timedelta dtype byte order: " +
                                        std::string(text));
        const auto rest = text.substr(2);
        if (rest.empty() || rest[0] != '8')
            throw UnsupportedError("unsupported datetime/timedelta dtype width: " +
                                   std::string(text));
        if (rest.size() > 1) {
            if (rest.size() < 4 || rest[1] != '[' || rest.back() != ']' ||
                rest.find('\0') != std::string_view::npos)
                throw std::invalid_argument("invalid datetime/timedelta dtype unit: " +
                                            std::string(text));
        }
        return TensorDType{
            .code = kind == 'M' ? TensorDTypeCode::Datetime : TensorDTypeCode::Timedelta,
            .bits = 64,
            .lanes = 1,
            .descriptor = std::string(1, effective_order) + kind + std::string(rest),
            .itemsize = 8,
        };
    }

    const auto size = parse_decimal_size(text.substr(2), text);
    if (!size)
        throw std::invalid_argument("invalid tensor dtype width: " + std::string(text));

    TensorDTypeCode code{};
    bool valid_size = false;
    switch (kind) {
    case 'b':
        code = TensorDTypeCode::Bool;
        valid_size = (size == 1);
        break;
    case 'i':
        code = TensorDTypeCode::Int;
        valid_size = (size == 1 || size == 2 || size == 4 || size == 8);
        break;
    case 'u':
        code = TensorDTypeCode::UInt;
        valid_size = (size == 1 || size == 2 || size == 4 || size == 8);
        break;
    case 'f':
        code = TensorDTypeCode::Float;
        valid_size = (size == 2 || size == 4 || size == 8);
        break;
    case 'c':
        code = TensorDTypeCode::Complex;
        valid_size = (size == 8 || size == 16);
        break;
    default:
        throw UnsupportedError("unsupported tensor dtype: " + std::string(text));
    }
    if (!valid_size)
        throw UnsupportedError("unsupported tensor dtype width: " + std::string(text));
    if ((size == 1 && order != '|') || (size > 1 && order == '|'))
        throw std::invalid_argument("invalid tensor dtype byte order: " + std::string(text));

    if (size == 1 || effective_order == native)
        return TensorDType{
            .code = code,
            .bits = static_cast<std::uint8_t>(size * 8),
            .lanes = 1,
        };
    return TensorDType{
        .code = code,
        .bits = static_cast<std::uint8_t>(size * 8),
        .lanes = 1,
        .descriptor = std::string(1, effective_order) + kind + std::to_string(size),
        .itemsize = size,
    };
}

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
    const auto& actual_dtype = tensor.dtype();
    if (*dtype == DataType::String) {
        if (actual_dtype.code != TensorDTypeCode::Unicode)
            throw std::invalid_argument("tensor dtype does not match TensorSpec: expected string, got " +
                                        actual_dtype.to_string());
        return;
    }
    if (*dtype == DataType::Bytes) {
        if (actual_dtype.code != TensorDTypeCode::Bytes)
            throw std::invalid_argument("tensor dtype does not match TensorSpec: expected bytes, got " +
                                        actual_dtype.to_string());
        return;
    }
    if (actual_dtype != tensor_dtype(*dtype))
        throw std::invalid_argument("tensor dtype does not match TensorSpec: expected " +
                                    std::string(data_type_name(*dtype)) + ", got code=" +
                                    std::to_string(static_cast<int>(actual_dtype.code)) +
                                    ", bits=" + std::to_string(actual_dtype.bits) +
                                    ", lanes=" + std::to_string(actual_dtype.lanes));
}

namespace {

struct OwnedDLPack {
    DLManagedTensorVersioned handle{};
    Buffer buffer;
    std::vector<std::int64_t> shape, strides;
};

struct ExportDLPack {
    DLManagedTensorVersioned handle{};
    std::shared_ptr<DLManagedTensorVersioned> source;
    std::vector<std::int64_t> shape, strides;
};

class BufferTensor final : public Tensor {
  public:
    BufferTensor(Buffer buffer, TensorDType dtype, std::vector<std::int64_t> shape,
                 std::optional<std::vector<std::int64_t>> strides, std::size_t offset);

    std::span<const std::int64_t> shape() const noexcept override {
        return shape_;
    }

    const TensorDType& dtype() const noexcept override {
        return dtype_;
    }

    std::shared_ptr<const Tensor> copy(std::optional<DeviceSpec> requested,
                                       bool deep) const override;
    Buffer to_buffer() const override;
    DLManagedTensorVersioned* to_dlpack() const override;

  private:
    Buffer buffer_;
    TensorDType dtype_;
    std::vector<std::int64_t> shape_;
    std::vector<std::int64_t> strides_;
    std::size_t offset_;
};

BufferTensor::BufferTensor(Buffer buffer, TensorDType dtype, std::vector<std::int64_t> shape,
                           std::optional<std::vector<std::int64_t>> strides, std::size_t offset)
    : buffer_(std::move(buffer)), dtype_(std::move(dtype)), shape_(std::move(shape)),
      offset_(offset) {
    (void)to_dl_device_type(buffer_.device().type);
    if (offset_ > buffer_.size())
        throw std::out_of_range("tensor byte offset exceeds allocation: offset=" +
                                std::to_string(offset_) +
                                ", size=" + std::to_string(buffer_.size()));
    if (shape_.size() > INT32_MAX)
        throw std::overflow_error("tensor rank overflow: " + std::to_string(shape_.size()));

    const bool zero_width_allowed =
        dtype_.code == TensorDTypeCode::Bytes || dtype_.code == TensorDTypeCode::Unicode;
    const auto item_size = dtype_.byte_size();
    if (!item_size && !zero_width_allowed)
        throw std::invalid_argument("tensor dtype must be byte-aligned and non-empty");
    if (dtype_.is_dlpack_compatible()) {
        const auto bits = static_cast<unsigned>(dtype_.bits) * dtype_.lanes;
        if (!bits || (bits % 8) != 0)
            throw std::invalid_argument("tensor dtype must be byte-aligned: bits=" +
                                        std::to_string(dtype_.bits) +
                                        ", lanes=" + std::to_string(dtype_.lanes));
    }

    if (!strides) {
        strides_.resize(shape_.size());
        std::int64_t stride = 1;
        for (std::size_t i = shape_.size(); i-- > 0;) {
            strides_[i] = stride;
            if (shape_[i] < 0 || (shape_[i] && stride > INT64_MAX / shape_[i]))
                throw std::overflow_error("tensor stride overflow at axis " + std::to_string(i) +
                                          ": dim=" + std::to_string(shape_[i]));
            stride *= shape_[i];
        }
    } else {
        strides_ = std::move(*strides);
        if (strides_.size() != shape_.size())
            throw std::invalid_argument("tensor shape/stride rank mismatch: shape=" +
                                        std::to_string(shape_.size()) +
                                        ", strides=" + std::to_string(strides_.size()));
    }

    const auto layout =
        compute_layout(shape_, strides_.empty() ? nullptr : strides_.data(), item_size);
    if (layout.elements && layout.item_size) {
        const auto low = checked_offset(offset_, layout.min_offset);
        const auto high = checked_offset(offset_, layout.max_offset + layout.item_size);
        if (high > buffer_.size() || low > high)
            throw std::out_of_range("tensor view exceeds its allocation: range=[" +
                                    std::to_string(low) + ", " + std::to_string(high) +
                                    "), size=" + std::to_string(buffer_.size()));
    }
}

std::shared_ptr<const Tensor> BufferTensor::copy(std::optional<DeviceSpec> requested,
                                                 bool deep) const {
    if (deep)
        throw UnsupportedError("deep tensor copies are not implemented");
    if (requested) {
        if (requested->type == DeviceType::Auto || requested->id < 0 ||
            (requested->type == DeviceType::CPU && requested->id != 0))
            throw std::invalid_argument(
                "invalid tensor copy target device: type=" +
                std::to_string(static_cast<int>(requested->type)) +
                ", id=" + std::to_string(requested->id));
        if (requested->type != buffer_.device().type || requested->id != buffer_.device().id)
            throw UnsupportedError(
                "tensor device transfer is not supported: target=" + requested->serialize() +
                ", source=" + buffer_.device().serialize());
    }
    return std::make_shared<BufferTensor>(buffer_, dtype_, shape_, strides_, offset_);
}

Buffer BufferTensor::to_buffer() const {
    if (buffer_.device().type != DeviceType::CPU)
        throw UnsupportedError("to_buffer requires CPU tensor storage: device=" +
                               buffer_.device().serialize());
    const auto item_size = dtype_.byte_size();
    const auto layout =
        compute_layout(shape_, strides_.empty() ? nullptr : strides_.data(), item_size);
    if (!layout.elements || !layout.item_size)
        return Buffer::from_vector({});
    if (layout.contiguous) {
        if (offset_ == 0 && layout.bytes == buffer_.size())
            return buffer_;
        auto owner = std::make_shared<Buffer>(buffer_);
        const auto* first = owner->data() + offset_;
        return Buffer::wrap(std::move(owner), first, layout.bytes, {});
    }
    return pack_strided(buffer_.data(), offset_, shape_, strides_.data(), layout);
}

DLManagedTensorVersioned* BufferTensor::to_dlpack() const {
    const auto dl_dtype = to_dl_dtype(dtype_);
    const auto device_type = to_dl_device_type(buffer_.device().type);
    auto owned = std::make_unique<OwnedDLPack>();
    owned->buffer = buffer_;
    owned->shape = shape_;
    owned->strides = strides_;
    auto& handle = owned->handle;
    handle.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    handle.manager_ctx = owned.get();
    handle.deleter = [](DLManagedTensorVersioned* p) {
        delete static_cast<OwnedDLPack*>(p->manager_ctx);
    };
    handle.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
    handle.dl_tensor = {const_cast<void*>(owned->buffer.opaque_address()),
                        {device_type, owned->buffer.device().id},
                        static_cast<std::int32_t>(owned->shape.size()),
                        dl_dtype,
                        owned->shape.empty() ? nullptr : owned->shape.data(),
                        owned->strides.empty() ? nullptr : owned->strides.data(),
                        offset_};
    validate_dlpack(handle.dl_tensor);
    return &owned.release()->handle;
}

class DLPackTensor final : public Tensor {
  public:
    explicit DLPackTensor(std::shared_ptr<DLManagedTensorVersioned> managed);

    std::span<const std::int64_t> shape() const noexcept override {
        const auto& tensor = managed_->dl_tensor;
        return {tensor.shape, static_cast<std::size_t>(tensor.ndim)};
    }

    const TensorDType& dtype() const noexcept override {
        return dtype_;
    }

    std::shared_ptr<const Tensor> copy(std::optional<DeviceSpec> requested,
                                       bool deep) const override;
    Buffer to_buffer() const override;
    DLManagedTensorVersioned* to_dlpack() const override;

  private:
    std::shared_ptr<DLManagedTensorVersioned> managed_;
    TensorDType dtype_;
};

DLPackTensor::DLPackTensor(std::shared_ptr<DLManagedTensorVersioned> managed)
    : managed_(std::move(managed)), dtype_(from_dl_dtype(managed_->dl_tensor.dtype)) {
    validate_dlpack(managed_->dl_tensor);
}

std::shared_ptr<const Tensor> DLPackTensor::copy(std::optional<DeviceSpec> requested,
                                                 bool deep) const {
    if (deep)
        throw UnsupportedError("deep tensor copies are not implemented");
    const auto& source = managed_->dl_tensor;
    validate_dlpack(source);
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
    return std::make_shared<DLPackTensor>(managed_);
}

Buffer DLPackTensor::to_buffer() const {
    const auto& tensor = managed_->dl_tensor;
    validate_dlpack(tensor);
    if (tensor.device.device_type != kDLCPU)
        throw UnsupportedError(
            "to_buffer requires CPU tensor storage: device_type=" +
            std::to_string(tensor.device.device_type) +
            ", device_id=" + std::to_string(tensor.device.device_id));
    const auto layout = tensor_layout(tensor);
    if (!layout.elements)
        return Buffer::from_vector({});
    if (layout.contiguous) {
        const auto* first = static_cast<const std::uint8_t*>(tensor.data) + tensor.byte_offset;
        return Buffer::wrap(managed_, first, layout.bytes, {});
    }
    const std::span<const std::int64_t> dims(tensor.shape,
                                             static_cast<std::size_t>(tensor.ndim));
    return pack_strided(tensor.data, tensor.byte_offset, dims, tensor.strides, layout);
}

DLManagedTensorVersioned* DLPackTensor::to_dlpack() const {
    auto out = std::make_unique<ExportDLPack>();
    out->source = managed_;
    const auto& src = managed_->dl_tensor;
    if (src.ndim)
        out->shape.assign(src.shape, src.shape + src.ndim);
    if (src.strides && src.ndim)
        out->strides.assign(src.strides, src.strides + src.ndim);
    out->handle = *managed_;
    out->handle.manager_ctx = out.get();
    out->handle.deleter = [](DLManagedTensorVersioned* p) {
        delete static_cast<ExportDLPack*>(p->manager_ctx);
    };
    out->handle.dl_tensor.shape = src.ndim ? out->shape.data() : nullptr;
    out->handle.dl_tensor.strides = src.strides && src.ndim ? out->strides.data() : nullptr;
    out->handle.flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
    return &out.release()->handle;
}

} // namespace

std::shared_ptr<const Tensor>
Tensor::from_buffer(Buffer buffer, TensorDType dtype, std::vector<std::int64_t> shape,
                    std::optional<std::vector<std::int64_t>> strides, std::size_t offset) {
    return std::make_shared<BufferTensor>(std::move(buffer), std::move(dtype), std::move(shape),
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

std::shared_ptr<const Tensor> Tensor::copy(std::optional<DeviceSpec> requested, bool deep) const {
    return DLPackTensor(adopt(this->to_dlpack())).copy(requested, deep);
}

Buffer Tensor::to_buffer() const {
    return DLPackTensor(adopt(this->to_dlpack())).to_buffer();
}

} // namespace mpds
