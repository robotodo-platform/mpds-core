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
    const auto& decoded = std::get<std::shared_ptr<const Image>>(image);
    assert(decoded->width() == video_width && decoded->height() == video_height);
    assert(std::abs(int(pixel(image)) - int(expected)) <= tolerance);
}

inline ImageSpec video_image_spec() {
    // TODO: Remove the explicit format once implicit GRAY8-to-RGB decoding
    // preserves pixel values across backends (currently fails on Orin).
    // See todos/devnotes/todos/persist-image-format.md.
    return ImageSpec{.format = ImageFormat::L};
}

inline DatasetSpec video_schema(std::initializer_list<std::string> columns) {
    DatasetSpec spec;
    for (const auto& name : columns)
        spec.columns.emplace(name, video_image_spec());
    return spec;
}

inline std::unique_ptr<Dataset> create_dataset(std::shared_ptr<utils::FileIO> file,
                                               CreateOptions options) {
    return Dataset::create(std::move(file), std::move(options)).get();
}

inline std::unique_ptr<Dataset> open_dataset(std::shared_ptr<utils::FileIO> file,
                                             OpenOptions options = {}) {
    return Dataset::open(std::move(file), std::move(options)).get();
}

// Collect a point selection for assertions involving multiple columns.
inline std::map<std::string, Value> read_at(
    Dataset& dataset, Timestamp coord,
    std::optional<std::vector<std::string>> keys = {}) {
    std::map<std::string, Value> result;
    auto samples = dataset.read_samples({.coords = std::vector<Timestamp>{coord},
                                         .keys = std::move(keys)});
    while (auto sample = samples.next().get())
        result.emplace(std::move(sample->key), std::move(sample->value));
    return result;
}

inline std::vector<SampleCoord> collect_coords(Dataset& dataset, Selection selection = {}) {
    std::vector<SampleCoord> result;
    auto coords = dataset.read_coords(std::move(selection));
    while (auto coord = coords.next().get())
        result.push_back(std::move(*coord));
    return result;
}

} // namespace mpds::test
