#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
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
        options.spec.columns.emplace(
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

    // Verify per-track sample counts, presentation clocks and payload identity
    // after the complete multi-track MP4 has been finalized.
    {
        mpds::container::MP4Container storage(file);
        for (std::size_t track = 0; track < tracks; ++track) {
            const auto name = "camera" + std::to_string(track);
            const auto index = storage.find_track_by_title(name);
            if (!index || storage.count_samples(*index) != frame_count)
                throw std::runtime_error("multi-track encoder lost MP4 samples: " + name);
            for (std::size_t frame = 0; frame < frame_count; ++frame)
                if (storage.presentation_time_at(*index, frame) !=
                    mpds::Timestamp(static_cast<std::int64_t>(frame), fps))
                    throw std::runtime_error("multi-track encoder changed PTS: " + name);
        }
    }
    auto reader = mpds::Dataset::open(file).get();
    for (std::size_t track = 0; track < tracks; ++track) {
        const auto name = "camera" + std::to_string(track);
        const std::array<std::string, 1> selected{name};
        for (const auto frame : {std::size_t{0}, frame_count / 2, frame_count - 1}) {
            const auto row = reader
                                 ->read(mpds::Timestamp(static_cast<std::int64_t>(frame), fps),
                                        std::span<const std::string>(selected))
                                 .get();
            const auto tensor =
                std::get<std::shared_ptr<const mpds::Image>>(row.at(name))->tensor();
            const auto& view = tensor.view();
            const auto source_frame = frame % warm_frames;
            const auto expected = static_cast<int>(20 + (source_frame * 7 + track * 31) % 205);
            if (view.device.device_type != kDLCPU || !view.data || view.ndim != 3 ||
                view.dtype.code != kDLUInt || view.dtype.bits != 8 ||
                view.shape[0] != static_cast<std::int64_t>(height) ||
                view.shape[1] != static_cast<std::int64_t>(width) || view.shape[2] != 3 ||
                std::abs(static_cast<int>(
                             *(static_cast<const std::uint8_t*>(view.data) + view.byte_offset)) -
                         expected) > 35)
                throw std::runtime_error("multi-track decoded payload mismatch: " + name);
        }
    }
    reader->close().get();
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
