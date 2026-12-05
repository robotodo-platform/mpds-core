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
    // Another rational clock: irregular gaps and an earlier origin.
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

void check_row(const std::map<std::string, Value>& row, Fraction timestamp,
               const ExpectedFrames& a, const ExpectedFrames& b) {
    std::size_t expected_columns = 0;
    const auto check = [&](const char* name, const ExpectedFrames& frames) {
        const auto found = frames.find(timestamp);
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
    // Write two sparse image columns on distinct clocks.
    auto file = std::make_shared<utils::MemoryFile>();
    ExpectedFrames a, b;
    {
        CreateOptions options;
        options.spec = video_schema({"a", "b"});
        options.column_options["a"].time_base = Fraction(1001, 30000);

        options.column_options["b"].time_base = Fraction(7, 150);

        auto writer = create_dataset(file, std::move(options));
        for (int i = 0; i < frame_count; ++i) {
            const auto ta = a_time(i);
            const auto tb = b_time(i);
            a.emplace(ta, a_pixel(i));
            b.emplace(tb, b_pixel(i));
            writer->write_sample({ta, "a", video_frame(a_pixel(i))}).get();
            writer->write_sample({tb, "b", video_frame(b_pixel(i))}).get();
        }
        writer->close().get();
    }

    // Verify decoded frames and their timestamps.
    auto reader = open_dataset(file);
    const auto positions = collect_coords(*reader);
    require(positions.size() == 2 * frame_count &&
                positions.front().coord == std::min(a_time(0), b_time(0)),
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
        for (const auto timestamp : queries)
            check_row(read_at(*reader, timestamp), timestamp, a, b);
    }

    // Discrete selection returns existing positions in chronological order, once.
    const std::vector<Fraction> batch_times{
        b_time(frame_count - 1), a_time(0), b_time(8), a_time(18), b_time(8), Fraction(1, 100),
        a_time(frame_count - 1)};
    auto discrete = reader->read_samples({.coords = batch_times});
    auto unique_times = batch_times;
    std::sort(unique_times.begin(), unique_times.end());
    unique_times.erase(std::unique(unique_times.begin(), unique_times.end()), unique_times.end());
    for (const auto& time : unique_times) {
        for (const auto& [name, frames] :
             std::vector<std::pair<std::string, const ExpectedFrames*>>{{"a", &a}, {"b", &b}}) {
            if (const auto it = frames->find(time); it != frames->end()) {
                auto sample = discrete.next().get();
                require(sample && sample->coord == time && sample->key == name,
                        "Discrete selection returned a misplaced frame");
                check_frame(sample->value, it->second);
            }
        }
    }
    require(!discrete.next().get(), "Discrete selection yielded duplicate samples");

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

    auto range = reader->read_samples();
    for (const auto& expected : expected_samples) {
        const auto sample = range.next().get();
        require(sample.has_value(), "Dataset range ended before the last frame");
        require(sample->coord == expected.timestamp && sample->key == expected.column,
                "Dataset range returned a misplaced frame");
        check_frame(sample->value, expected.value);
    }
    require(!range.next().get(), "Dataset range yielded duplicate or unexpected samples");
    reader->close().get();

    // A fresh decoder session must not depend on state from earlier reads.
    auto reopened = open_dataset(file);
    for (const auto timestamp : {a_time(0), b_time(31), b_time(0), a_time(31), b_time(16)})
        check_row(read_at(*reopened, timestamp), timestamp, a, b);
    reopened->close().get();
}
