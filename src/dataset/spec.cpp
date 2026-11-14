#include "mpds/dataset/spec.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <jsoncons/json.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace mpds {
namespace {

using Json = jsoncons::ojson;

constexpr std::array scalar_names{
    std::pair{DataType::Bool, "bool"},       std::pair{DataType::Int8, "int8"},
    std::pair{DataType::Int16, "int16"},     std::pair{DataType::Int32, "int32"},
    std::pair{DataType::Int64, "int64"},     std::pair{DataType::UInt8, "uint8"},
    std::pair{DataType::UInt16, "uint16"},   std::pair{DataType::UInt32, "uint32"},
    std::pair{DataType::UInt64, "uint64"},   std::pair{DataType::Float32, "float32"},
    std::pair{DataType::Float64, "float64"}, std::pair{DataType::Fraction, "fraction"},
    std::pair{DataType::String, "string"},   std::pair{DataType::Bytes, "bytes"},
    std::pair{DataType::Object, "object"},
};
constexpr std::array pixel_formats{
    std::pair{PixelFormat::GRAY8, "gray"},
    std::pair{PixelFormat::RGB24, "rgb24"},
    std::pair{PixelFormat::YUV420P, "yuv420p"},
    std::pair{PixelFormat::NV12, "nv12"},
};

template <class E, std::size_t N>
const char* name_of(E value, const std::array<std::pair<E, const char*>, N>& names) {
    for (auto [item, name] : names)
        if (item == value)
            return name;
    throw std::invalid_argument("unknown MPDS datatype");
}

template <class E, std::size_t N>
E from_name(std::string_view value, const std::array<std::pair<E, const char*>, N>& names) {
    for (auto [item, name] : names)
        if (value == name)
            return item;
    throw std::invalid_argument("unknown MPDS datatype: " + std::string(value));
}

const Json& field(const Json& object, const char* key) {
    if (!object.is_object() || !object.contains(key))
        throw std::invalid_argument(std::string("missing MPDS field: ") + key);
    return object.at(key);
}

std::string string_field(const Json& object, const char* key) {
    const auto& value = field(object, key);
    if (!value.is_string())
        throw std::invalid_argument(std::string("invalid MPDS field: ") + key);
    return value.as<std::string>();
}

void size_is(const Json& object, std::size_t size) {
    if (!object.is_object() || object.size() != size)
        throw std::invalid_argument("unexpected MPDS schema field");
}

Json encode_shape(const std::vector<std::size_t>& shape) {
    if (shape.empty())
        throw std::invalid_argument("MPDS shape must not be empty");
    Json result = Json::array();
    for (auto dimension : shape) {
        if (!dimension)
            throw std::invalid_argument("MPDS shape dimensions must be positive");
        result.push_back(static_cast<std::uint64_t>(dimension));
    }
    return result;
}

std::vector<std::size_t> decode_shape(const Json& value) {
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

Json encode_dtype(const DType& dtype) {
    Json result = Json::object();
    std::visit(
        [&](const auto& type) {
            using T = std::decay_t<decltype(type)>;
            if constexpr (std::is_same_v<T, DataType>) {
                result["type"] = name_of(type, scalar_names);
            } else if constexpr (std::is_same_v<T, TensorSpec>) {
                result["type"] = "tensor";
                result["shape"] = encode_shape(type.shape);
                result["dtype"] = name_of(type.dtype, scalar_names);
            } else {
                type.validate();
                result["type"] = "image";
                if (type.shape)
                    result["shape"] = encode_shape(*type.shape);
                if (type.pixel_format)
                    result["pixel_format"] = name_of(*type.pixel_format, pixel_formats);
            }
        },
        dtype);
    return result;
}

DType decode_dtype(const Json& value) {
    const auto name = string_field(value, "type");
    if (name == "image") {
        const auto expected_fields = 1u + static_cast<unsigned>(value.contains("shape")) +
                                     static_cast<unsigned>(value.contains("pixel_format"));
        size_is(value, expected_fields);
        ImageSpec image;
        if (value.contains("shape"))
            image.shape = decode_shape(field(value, "shape"));
        if (value.contains("pixel_format"))
            image.pixel_format = from_name(string_field(value, "pixel_format"), pixel_formats);
        image.validate();
        return image;
    }
    if (name == "tensor") {
        size_is(value, 3);
        const auto dtype = from_name(string_field(value, "dtype"), scalar_names);
        if (dtype == DataType::Object)
            throw std::invalid_argument("tensor elements must be primitive scalar types");
        return TensorSpec{.shape = decode_shape(field(value, "shape")), .dtype = dtype};
    }
    size_is(value, 1);
    return from_name(name, scalar_names);
}


} // namespace

void DatasetSpec::validate() const {
    if (this->index != DataType::Fraction)
        throw std::invalid_argument("unsupported MPDS index type");
    for (const auto& [name, dtype] : this->columns) {
        if (name.empty())
            throw std::invalid_argument("MPDS column names must be nonempty");
        std::visit(
            [](const auto& type) {
                using T = std::decay_t<decltype(type)>;
                if constexpr (std::is_same_v<T, ImageSpec>) {
                    type.validate();
                } else if constexpr (std::is_same_v<T, TensorSpec>) {
                    if (type.shape.empty() ||
                        std::any_of(type.shape.begin(), type.shape.end(),
                                    [](std::size_t n) { return n == 0; }) ||
                        type.dtype == DataType::Object)
                        throw std::invalid_argument("invalid MPDS tensor specification");
                } else {
                    (void)name_of(type, scalar_names);
                }
            },
            dtype);
    }
}

std::string DatasetSpec::serialize() const {
    this->validate();
    Json document = Json::object();
    document["version"] = "2.0.0";
    document["index"]["type"] = "fraction";
    document["columns"] = Json::object();
    for (const auto& [name, type] : this->columns)
        document["columns"][name] = encode_dtype(type);
    return document.to_string();
}

DatasetSpec DatasetSpec::parse(std::string_view text) {
    Json document;
    try {
        const std::string json(text);
        document = Json::parse(json);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("invalid MPDS JSON: ") + e.what());
    }
    size_is(document, 3);
    if (string_field(document, "version") != "2.0.0")
        throw std::invalid_argument("unsupported MPDS schema version");
    const auto& index = field(document, "index");
    size_is(index, 1);
    const auto index_name = string_field(index, "type");
    const auto index_dtype = from_name(index_name, scalar_names);
    if (index_dtype != DataType::Fraction)
        throw std::invalid_argument("only fraction indexes are supported");

    const auto& columns = field(document, "columns");
    if (!columns.is_object())
        throw std::invalid_argument("MPDS columns must be an object");
    DatasetSpec spec;
    spec.index = index_dtype;
    for (const auto& column : columns.object_range()) {
        auto name = std::string(column.key());
        if (name.empty())
            throw std::invalid_argument("MPDS column names must be nonempty");
        spec.columns.emplace(std::move(name), decode_dtype(column.value()));
    }
    return spec;
}

} // namespace mpds
