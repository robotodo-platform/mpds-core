#pragma once

#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/tensor.hpp"
#include "mpds/utils/fraction.hpp"
#include <cstdint>
#include <jsoncons/json.hpp>
#include <memory>
#include <string>
#include <variant>

namespace mpds {

// Logical values, independent of their eventual on-disk representation.
// Object uses the existing JSON-compatible native DOM, not a Python object.
using Scalar = std::variant<bool, std::int8_t, std::int16_t, std::int32_t, std::int64_t,
                            std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t, float,
                            double, std::string, Buffer, utils::Fraction>;
using Object = jsoncons::ojson;
using DataValue = std::variant<Scalar, Tensor, Object>;
using DatasetValue = std::variant<std::shared_ptr<const Image>, Object>;

} // namespace mpds
