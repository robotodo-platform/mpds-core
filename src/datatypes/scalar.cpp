// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/scalar.hpp"
#include <array>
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
    throw std::invalid_argument("unknown MPDS datatype: " +
                                std::to_string(static_cast<int>(type)));
}

ScalarSpec ScalarSpec::parse(const nlohmann::ordered_json& value) {
    if (!value.is_object() || !value.contains("type") || !value.at("type").is_string())
        throw std::invalid_argument("invalid MPDS scalar specification: " + value.dump());
    ScalarSpec spec{parse_data_type(value.at("type").get<std::string>())};
    spec.validate();
    return spec;
}

nlohmann::ordered_json ScalarSpec::serialize() const {
    validate();
    auto result = nlohmann::ordered_json::object();
    result["type"] = std::string(data_type_name(type));
    return result;
}

void ScalarSpec::validate() const {
    const auto name = data_type_name(type);
    if (type == DataType::Tensor || type == DataType::Image)
        throw std::invalid_argument("scalar specification requires a scalar datatype: " +
                                    std::string(name));
}

} // namespace mpds
