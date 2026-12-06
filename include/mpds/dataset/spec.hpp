// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/object.hpp"
#include "mpds/datatypes/scalar.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <compare>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace mpds {

using DataSpec = std::variant<ScalarSpec, TensorSpec, ImageSpec>;

inline DataType data_type(const DataSpec& spec) {
    return std::visit([](const auto& value) { return value.type; }, spec);
}

enum class IndexType { Fraction, Int, Datetime, Timedelta };

struct IndexSpec {
    IndexType type = IndexType::Fraction;
    std::optional<std::string> precision;

    static IndexSpec parse(const nlohmann::ordered_json&);
    nlohmann::ordered_json serialize() const;
    void validate() const;

    bool operator==(const IndexSpec&) const = default;
};

struct DatasetVersion {
    unsigned major = 2;
    unsigned minor = 0;
    unsigned patch = 0;

    static DatasetVersion parse(std::string_view);
    std::string to_string() const;
    auto operator<=>(const DatasetVersion&) const = default;
};

// Legacy bindings do not depend on the Dataset runtime.
struct LegacyColumnOptions {
    std::size_t track_index;
    std::optional<std::string> codec_uri;
};

struct DatasetSpec;

// V1 metadata is retained for explicit, read-only import.
struct DatasetSpecV1 {
    nlohmann::ordered_json fields = nlohmann::ordered_json::object();

    DatasetSpec to_v2() const;
    std::map<std::string, LegacyColumnOptions> resolve_legacy_column_options() const;
};

// Canonical V2 column descriptions. Runtime codec configuration is separate.
struct DatasetSpec {
    DatasetVersion version{};
    IndexSpec index;
    std::map<std::string, DataSpec> columns;

    void validate() const;
    Object serialize() const;
    static DatasetSpec parse(const Object&);
    std::optional<DataType> column_type(const std::string& column) const;
};

} // namespace mpds
