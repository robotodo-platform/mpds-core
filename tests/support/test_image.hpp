// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/dataset.hpp"
#include "mpds/datatypes/image.hpp"
#include <memory>

namespace mpds::test {

inline Bytes image_bytes(const Image& image) {
    const auto buffer = image.to_buffer();
    const auto bytes = buffer.bytes();
    return {bytes.begin(), bytes.end()};
}

inline Bytes image_bytes(const std::shared_ptr<const Image>& image) {
    return image_bytes(*image);
}

inline Bytes image_bytes(const Value& value) {
    return image_bytes(std::get<std::shared_ptr<const Image>>(value));
}

} // namespace mpds::test
