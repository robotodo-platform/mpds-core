// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/object.hpp"
#include "mpds/datatypes/scalar.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <compare>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace mpds {

using DataSpec = std::variant<ScalarSpec, TensorSpec, ImageSpec>;

inline DataType data_type(const DataSpec& spec) {
    return std::visit([](const auto& value) { return value.type; }, spec);
}

using CoordsSpec = std::variant<ScalarSpec>;

struct DatasetVersion {
    unsigned major = 2;
    unsigned minor = 0;
    unsigned patch = 0;

    static DatasetVersion parse(std::string_view);
    std::string serialize() const;
    operator std::string() const;
    auto operator<=>(const DatasetVersion&) const = default;
};

// Logical schema with the source format version.
struct DatasetSpec {
    DatasetVersion version{};
    CoordsSpec coords = ScalarSpec{DataType::Fraction};
    std::map<std::string, DataSpec> columns;
    // Original parsed metadata, when created via parse(). Not serialized.
    std::optional<Object> raw_fields = std::nullopt;

    void validate() const;
    Object serialize() const;
    static DatasetSpec parse(const Object&);
    std::optional<DataType> column_type(const std::string& column) const;

};

} // namespace mpds
