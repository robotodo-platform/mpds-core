#pragma once

#include "mpds/datatypes/array.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/scalar.hpp"
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace mpds {

using DType = std::variant<DataType, ArraySpec, ImageSpec>;

// Named columns retain declaration order. Only logical data descriptions
// belong here, never container track details or codec runtime configuration.
struct DatasetSpec {
    DataType index = DataType::Fraction;
    std::vector<std::pair<std::string, DType>> columns;

    void validate() const;
    std::string serialize() const;
    static DatasetSpec parse(std::string_view json);
};

} // namespace mpds
