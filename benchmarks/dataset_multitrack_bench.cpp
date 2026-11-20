// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t width = 1280;
constexpr std::uint32_t height = 720;
constexpr std::int64_t fps = 25;
constexpr std::size_t frame_count = 96;
constexpr std::size_t warm_frames = 16;
constexpr int repetitions = 5;

using Image = std::shared_ptr<const mpds::Image>;

std::vector<std::vector<Image>> make_frames(std::size_t tracks) {
    std::vector<std::vector<Image>> result(tracks);
    for (std::size_t track = 0; track < tracks; ++track) {
        result[track].reserve(warm_frames);
        for (std::size_t frame = 0; frame < warm_frames; ++frame) {
            mpds::Bytes pixels(static_cast<std::size_t>(width) * height * 3);
            for (std::uint32_t y = 0; y < height; ++y)
                for (std::uint32_t x = 0; x < width; ++x)
                    std::fill_n(pixels.data() + (static_cast<std::size_t>(y) * width + x) * 3, 3,
                                static_cast<std::uint8_t>(
                                    20 + (x / 8 + y / 16 + frame * 7 + track * 31) % 205));
            result[track].push_back(
                std::make_shared<mpds::TensorImage>(width, height, mpds::PixelFormat::RGB24,
                                                    mpds::Buffer::from_vector(std::move(pixels))));
        }
    }
    return result;
}

double run_once(std::size_t tracks, int bframes) {
    auto frames = make_frames(tracks);
    auto file = std::make_shared<mpds::utils::MemoryFile>();

    mpds::CreateOptions options;
    std::map<std::string, std::string> encoder_options{
        {"threads", "1"}, {"speed-preset", "1"}, {"bframes", std::to_string(bframes)},
        {"key-int-max", "16"}};
    for (std::size_t track = 0; track < tracks; ++track) {
        const auto name = "camera" + std::to_string(track);
        options.spec.v2().columns.emplace(
            name, mpds::ImageSpec{.shape = std::vector<std::size_t>{height, width, 3},
                                  .pixel_format = mpds::PixelFormat::RGB});
        options.column_options.emplace(
            name, mpds::ColumnCreateOptions{.encoder = "gstreamer:x264enc",
                                            .encoder_options = encoder_options,
                                            .timescale = static_cast<std::uint32_t>(fps)});
    }

    auto dataset = mpds::Dataset::create(file, std::move(options)).get();
    const auto begin = Clock::now();
    for (std::size_t frame = 0; frame < frame_count; ++frame) {
        mpds::Row row;
        for (std::size_t track = 0; track < tracks; ++track)
            row.emplace("camera" + std::to_string(track), frames[track][frame % warm_frames]);
        dataset->write(mpds::Timestamp(static_cast<std::int64_t>(frame), fps), std::move(row))
            .get();
    }
    dataset->close().get();
    const auto elapsed = std::chrono::duration<double>(Clock::now() - begin).count();

    return elapsed;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}
} // namespace

int main() {
    for (const int bframes : {0, 2}) {
        for (const std::size_t tracks : {1, 2, 4}) {
            std::vector<double> elapsed;
            for (int repetition = 0; repetition < repetitions; ++repetition)
                elapsed.push_back(run_once(tracks, bframes));
            const auto seconds = median(std::move(elapsed));
            const auto samples = tracks * frame_count;
            std::cout << "tracks=" << tracks << " bframes=" << bframes
                      << " median_ms=" << seconds * 1000.0 << " aggregate_fps=" << samples / seconds
                      << " per_track_fps=" << frame_count / seconds << '\n';
        }
    }
}
