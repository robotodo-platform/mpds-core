#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/object.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <any>
#include <memory>
#include <variant>

namespace mpds {

// One runtime transport type for Dataset and all codecs.
// Extension values are opaque to mpds-core and interpreted only by their codec.
using Value = std::variant<Scalar, Tensor, std::shared_ptr<const Image>, Object, std::any>;

} // namespace mpds
