// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/dataset.hpp"
#include "mpds/datatypes/image.hpp"
#include <cstring>
#include <memory>
#include <stdexcept>

namespace mpds::test {

inline Bytes image_bytes(const Image& image) {
    const auto width = static_cast<std::size_t>(image.width());
    const auto height = static_cast<std::size_t>(image.height());
    const auto format = image.format();
    if (format == ImageFormat::YUV420P || format == ImageFormat::NV12)
        throw std::invalid_argument("planar images require codec conversion for pixel inspection");
    const auto channels = format == ImageFormat::RGB24 ? 3u : 1u;
    const auto tensor = image.tensor()->to_cpu();
    const auto& view = tensor->view();
    if (view.device.device_type != kDLCPU || view.dtype.code != kDLUInt ||
        view.dtype.bits != 8 || view.dtype.lanes != 1)
        throw std::runtime_error("test image requires CPU uint8 tensor");
    Bytes result(width * height * channels);
    const auto* first = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
    const auto pitch =
        view.strides ? view.strides[0] : static_cast<std::int64_t>(width * channels);
    for (std::size_t row = 0; row < height; ++row)
        std::memcpy(result.data() + row * width * channels,
                    first + static_cast<std::size_t>(pitch) * row, width * channels);
    return result;
}

inline Bytes image_bytes(const std::shared_ptr<const Image>& image) {
    return image_bytes(*image);
}

inline Bytes image_bytes(const Value& value) {
    return image_bytes(std::get<std::shared_ptr<const Image>>(value));
}

} // namespace mpds::test
