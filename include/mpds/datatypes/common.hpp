// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/object.hpp"
#include "mpds/datatypes/scalar.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <any>
#include <cstddef>
#include <jsoncons/json.hpp>
#include <memory>
#include <variant>
#include <vector>

namespace mpds {

// Shape serialization is shared by TensorSpec and ImageSpec.
std::vector<std::size_t> parse_shape(const jsoncons::ojson&);
jsoncons::ojson serialize_shape(const std::vector<std::size_t>&);

// Dataset/codec runtime transport. Tensor and Image are abstract contracts.
using Value = std::variant<Scalar, std::shared_ptr<const Tensor>, std::shared_ptr<const Image>,
                           Object, std::any>;

Value cast_value(DataType type, Value value);

} // namespace mpds
