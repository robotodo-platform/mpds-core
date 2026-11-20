// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace mpds;
using utils::Fraction;
using namespace mpds::test;

namespace {

using ExpectedFrames = std::map<Fraction, std::uint8_t>;

constexpr int frame_count = 32;

Fraction a_time(int i) {
    // Fractional-rate video with a two-frame origin and a non-unit numerator.
    return Fraction(1001 * (i + 2), 30000);
}

Fraction b_time(int i) {
    // Another rational clock: irregular gaps, earlier origin, and B-frames.
    return Fraction(7 * (2 * i + i / 6 + 1), 150);
}

std::uint8_t a_pixel(int i) {
    return static_cast<std::uint8_t>(32 + 6 * i);
}

std::uint8_t b_pixel(int i) {
    return static_cast<std::uint8_t>(218 - 6 * i);
}

void require(bool condition, std::string_view message) {
    if (!condition)
        throw std::runtime_error(std::string(message));
}

void check_frame(const Value& value, std::uint8_t expected) {
    const auto image = std::get<std::shared_ptr<const Image>>(value);
    const auto bytes = image_bytes(image);
    require(!bytes.empty(), "Dataset returned an empty image");
    // The input is spatially uniform GRAY8; all three positions must retain
    // the submitted frame identity despite lossy H.264 compression.
    for (const auto index : {std::size_t{0}, bytes.size() / 2, bytes.size() - 1})
        require(std::abs(int(bytes[index]) - int(expected)) <= 4,
                "Dataset returned the wrong or corrupted frame");
}

template <class Map> auto previous_sample(const Map& samples, Fraction timestamp) {
    const auto after = samples.upper_bound(timestamp);
    return after == samples.begin() ? samples.end() : std::prev(after);
}

void check_row(const Row& row, Fraction timestamp, ReadMode mode, const ExpectedFrames& a,
               const ExpectedFrames& b) {
    std::size_t expected_columns = 0;
    const auto check = [&](const char* name, const ExpectedFrames& frames) {
        const auto found =
            mode == ReadMode::Exact ? frames.find(timestamp) : previous_sample(frames, timestamp);
        require(row.contains(name) == (found != frames.end()),
                "Dataset returned a missing or spurious column");
        if (found != frames.end()) {
            ++expected_columns;
            const auto& [timestamp, expected_frame] = *found;
            check_frame(row.at(name), expected_frame);
        }
    };
    check("a", a);
    check("b", b);
    require(row.size() == expected_columns, "Dataset returned unexpected columns");
}

} // namespace

void test_main(int, char**) {
    // One canonical adversarial fixture, written using only the public Dataset
    // API. No FFmpeg/FFprobe, external MP4, codec mock or test-only writer path.
    auto file = std::make_shared<utils::MemoryFile>();
    ExpectedFrames a, b;
    {
        auto options = video_create_options();
        options.spec = video_schema({"a", "b"});
        options.column_options["a"].encoder = "gstreamer:x264enc";
        options.column_options["a"].encoder_options = {
            {"bframes", "0"}, {"key-int-max", "5"}, {"pixel_format", "I420"}};
        options.column_options["a"].time_base = Fraction(1001, 30000);

        options.column_options["b"].encoder = "gstreamer:x264enc";
        options.column_options["b"].encoder_options = {
            {"bframes", "2"}, {"key-int-max", "9"}, {"option-string", "open-gop=1:scenecut=0"}};
        options.column_options["b"].time_base = Fraction(7, 150);

        auto writer = create_dataset(file, std::move(options));
        for (int i = 0; i < frame_count; ++i) {
            const auto ta = a_time(i);
            const auto tb = b_time(i);
            a.emplace(ta, a_pixel(i));
            b.emplace(tb, b_pixel(i));
            writer->write(ta, {{"a", video_frame(a_pixel(i))}}).get();
            writer->write(tb, {{"b", video_frame(b_pixel(i))}}).get();
        }
        writer->close().get();
    }

    // Assert decoded frames and their timestamps, not MP4 packets, GOP
    // selection or decoder internals.
    auto reader = open_dataset(file);
    const auto origins = reader->get_coord_range();
    require(origins.at("a").first == a_time(0) && origins.at("b").first == b_time(0) &&
                origins.at("a").first > Fraction{} && origins.at("b").first > Fraction{} &&
                origins.at("a").first != origins.at("b").first,
            "Dataset did not preserve distinct nonzero column origins");
    std::vector<Fraction> queries;
    for (const auto& [timestamp, value] : a)
        queries.push_back(timestamp);
    for (const auto& [timestamp, value] : b)
        queries.push_back(timestamp);
    queries.push_back(Fraction(1, 100));                      // Before both tracks.
    queries.push_back(b_time(0) + Fraction(1, 1000));         // Between track B frames.
    queries.push_back(a_time(0) - Fraction(1, 100));          // Before A, after B.
    const auto& [last_a, last_a_value] = *a.rbegin();
    const auto& [last_b, last_b_value] = *b.rbegin();
    queries.push_back(last_a + Fraction(1, 100)); // Missing exact sample.
    queries.push_back(std::max(last_a, last_b) + Fraction(1, 25)); // Beyond both tracks.
    for (int i = 0; i < frame_count; ++i)
        queries.push_back(b_time(i) + Fraction(1, 100)); // Interior gaps.
    std::sort(queries.begin(), queries.end());
    queries.erase(std::unique(queries.begin(), queries.end()), queries.end());

    std::mt19937 rng(784);
    for (int repeat = 0; repeat < 2; ++repeat) {
        std::shuffle(queries.begin(), queries.end(), rng);
        for (const auto timestamp : queries) {
            for (const auto mode : {ReadMode::Exact, ReadMode::Previous})
                check_row(reader->read(timestamp, std::nullopt, mode).get(), timestamp, mode, a, b);
        }
    }

    // Batch preserves request order and repeated timestamps, unlike read_range
    // which yields actual stored samples in presentation order.
    const std::vector<Fraction> batch_times{
        b_time(frame_count - 1), a_time(0), b_time(8), a_time(18), b_time(8), Fraction(1, 100),
        a_time(frame_count - 1)};
    for (const auto mode : {ReadMode::Exact, ReadMode::Previous}) {
        const auto batch = reader->read_batch(batch_times, std::nullopt, mode).get();
        require(batch.size() == batch_times.size(), "Dataset read_batch size changed");
        for (std::size_t i = 0; i < batch.size(); ++i)
            check_row(batch[i], batch_times[i], mode, a, b);
        require(batch[2].size() == batch[4].size(),
                "Repeated batch timestamp returned different columns");
        for (const auto& [name, value] : batch[2])
            require(image_bytes(value) == image_bytes(batch[4].at(name)),
                    "Repeated batch timestamp returned different frames");
    }

    struct ExpectedSample {
        Fraction timestamp;
        std::string column;
        std::uint8_t value;
    };

    std::vector<ExpectedSample> expected_samples;
    for (const auto& [timestamp, value] : a)
        expected_samples.push_back({
            .timestamp = timestamp,
            .column = "a",
            .value = value,
        });
    for (const auto& [timestamp, value] : b)
        expected_samples.push_back({
            .timestamp = timestamp,
            .column = "b",
            .value = value,
        });
    std::sort(expected_samples.begin(), expected_samples.end(),
              [](const auto& lhs, const auto& rhs) {
                  if (lhs.timestamp != rhs.timestamp)
                      return lhs.timestamp < rhs.timestamp;
                  return lhs.column < rhs.column;
              });

    auto range = reader->read_range();
    for (const auto& expected : expected_samples) {
        const auto sample = range.next().get();
        require(sample.has_value(), "Dataset range ended before the last frame");
        require(sample->timestamp == expected.timestamp && sample->key == expected.column,
                "Dataset range returned a misplaced frame");
        check_frame(sample->value, expected.value);
    }
    require(!range.next().get(), "Dataset range yielded duplicate or unexpected samples");
    reader->close().get();

    // A fresh decoder session must not depend on state from earlier reads.
    auto reopened = open_dataset(file);
    for (const auto timestamp : {a_time(0), b_time(31), b_time(0), a_time(31), b_time(16)})
        check_row(reopened->read(timestamp).get(), timestamp, ReadMode::Exact, a, b);
    reopened->close().get();
}
