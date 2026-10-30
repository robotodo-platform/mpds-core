#pragma once

#include "mpds/datatypes/image.hpp"

#include <cstdint>
#include <variant>
#include <vector>

namespace mpds {

using Bytes = std::vector<std::uint8_t>;

// Typed data codecs are deferred. Dataset currently accepts only Bytes;
// Image and Tensor remain value types for the planned codec interface.
using Value = std::variant<Bytes, Image, Tensor>;

} // namespace mpds
