// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/dataset.hpp"
#include "test_image.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mpds::test {

inline constexpr std::uint32_t video_width = 64;
inline constexpr std::uint32_t video_height = 64;

template <class F> inline void rejects(F&& fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}

inline std::shared_ptr<const Image> video_frame(std::uint8_t luma) {
    return std::make_shared<TensorImage>(
        video_width, video_height, ImageFormat::L,
        Buffer::from_vector(Bytes(video_width * video_height, luma)));
}

inline std::uint8_t pixel(const std::shared_ptr<const Image>& image) {
    return image_bytes(image).front();
}

inline std::uint8_t pixel(const Value& value) {
    return pixel(std::get<std::shared_ptr<const Image>>(value));
}

inline void check_pixel(const Value& image, std::uint8_t expected, int tolerance = 12) {
    assert(std::abs(int(pixel(image)) - int(expected)) <= tolerance);
}

inline ImageSpec video_image_spec() {
    return ImageSpec{.shape = std::vector<std::size_t>{video_height, video_width},
                     .format = ImageFormat::L};
}

inline DatasetSpec video_schema(std::initializer_list<std::string> columns) {
    DatasetSpec spec;
    for (const auto& name : columns)
        spec.v2().columns.emplace(name, video_image_spec());
    return spec;
}

inline CreateOptions video_create_options() {
    return {};
}

inline std::unique_ptr<Dataset> create_dataset(std::shared_ptr<utils::FileIO> file,
                                               CreateOptions options) {
    return Dataset::create(std::move(file), std::move(options)).get();
}

inline std::unique_ptr<Dataset> open_dataset(std::shared_ptr<utils::FileIO> file,
                                             OpenOptions options = {}) {
    return Dataset::open(std::move(file), std::move(options)).get();
}

} // namespace mpds::test
