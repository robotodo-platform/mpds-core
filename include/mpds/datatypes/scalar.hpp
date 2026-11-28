// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/object.hpp"
#include "mpds/utils/fraction.hpp"
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace mpds {

// Logical datatype identities, independent of tensor/image storage and schema.
enum class DataType {
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
    Fraction,
    String,
    Bytes,
    Object,
    Tensor,
    Image,
};

DataType parse_data_type(std::string_view);
std::string_view data_type_name(DataType);

using Scalar = std::variant<bool, std::int8_t, std::int16_t, std::int32_t, std::int64_t,
                            std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t, float,
                            double, std::string, Buffer, utils::Fraction>;

struct ScalarSpec {
    explicit ScalarSpec(DataType dtype) : type(dtype) {}

    DataType type;
    std::optional<Object> user_data;

    static ScalarSpec parse(const nlohmann::ordered_json&);
    nlohmann::ordered_json serialize() const;
    void validate() const;

    bool operator==(const ScalarSpec&) const = default;
};

} // namespace mpds
