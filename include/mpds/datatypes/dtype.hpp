#pragma once

#include "mpds/datatypes/array.hpp"
#include "mpds/datatypes/image.hpp"
#include <variant>

namespace mpds {

// One logical type descriptor for primitive and parameterized values.
using DType = std::variant<DataType, ArraySpec, ImageSpec>;

} // namespace mpds
