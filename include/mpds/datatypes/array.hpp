#pragma once

#include "mpds/datatypes/scalar.hpp"
#include <cstddef>
#include <vector>

namespace mpds {

// Homogeneous, fixed-shape array descriptor (runtime arrays are not yet a
// Dataset value type).
struct ArraySpec {
    std::vector<std::size_t> shape;
    DataType dtype;

    bool operator==(const ArraySpec&) const = default;
};

} // namespace mpds
