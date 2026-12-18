// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/common.hpp"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace mpds {

std::vector<std::size_t> parse_shape(const nlohmann::ordered_json& value) {
    if (!value.is_array())
        throw std::invalid_argument("MPDS shape must be an array: " +
                                    std::string(value.type_name()));
    std::vector<std::size_t> shape;
    for (const auto& dimension : value) {
        if (!dimension.is_number_integer())
            throw std::invalid_argument("MPDS shape dimensions must be integers: " +
                                        dimension.dump());
        if (!dimension.is_number_unsigned() && dimension.get<std::int64_t>() < 0)
            throw std::invalid_argument("MPDS shape dimensions must be nonnegative: " +
                                        std::to_string(dimension.get<std::int64_t>()));
        const auto number = dimension.get<std::uint64_t>();
        if (number > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("MPDS shape dimension exceeds size_t: " +
                                        std::to_string(number));
        shape.push_back(static_cast<std::size_t>(number));
    }
    return shape;
}

nlohmann::ordered_json serialize_shape(const std::vector<std::size_t>& shape) {
    auto result = nlohmann::ordered_json::array();
    for (const auto dimension : shape)
        result.push_back(static_cast<std::uint64_t>(dimension));
    return result;
}

Value cast_value(DataType type, Value value) {
    if (type == DataType::Image) {
        if (const auto* tensor = std::get_if<std::shared_ptr<const Tensor>>(&value))
            return Image::from_tensor(*tensor);
    } else if (type == DataType::Tensor) {
        if (const auto* image = std::get_if<std::shared_ptr<const Image>>(&value)) {
            if (!*image)
                throw std::invalid_argument("cannot convert null Image to Tensor");
            return (*image)->to_tensor();
        }
    }
    return value;
}

} // namespace mpds
