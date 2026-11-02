#pragma once

#include "mpds/datatypes/dtype.hpp"
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mpds {

enum class IndexType { Fraction };

struct IndexSpec {
    IndexType type = IndexType::Fraction;
};

// Named columns retain declaration order. Only logical data descriptions
// belong here, never container track details or codec runtime configuration.
struct DatasetSpec {
    IndexSpec index;
    std::vector<std::pair<std::string, DType>> columns;

    std::string serialize() const;
    static DatasetSpec parse(std::string_view json);
};

} // namespace mpds
