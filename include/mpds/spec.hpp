#pragma once

#include "mpds/datatypes/dtype.hpp"
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mpds {

// Named columns retain declaration order. Only logical data descriptions
// belong here, never container track details or codec runtime configuration.
struct DatasetSpec {
    DataType index = DataType::Fraction;
    std::vector<std::pair<std::string, DType>> columns;

    std::string serialize() const;
    static DatasetSpec parse(std::string_view json);
};

} // namespace mpds
