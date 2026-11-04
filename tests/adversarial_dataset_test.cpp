#include "dataset_test_support.hpp"
#include "mpds/codecs/gstreamer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace mpds;
using utils::Fraction;
using namespace mpds::test;

namespace {
void check_pixel(const std::shared_ptr<const mpds::Image>& image, std::uint8_t expected) {
    assert(std::abs(int(pixel(image)) - int(expected)) <= 4);
}

template <class Map> auto previous_sample(const Map& samples, Fraction timestamp) {
    auto after = samples.upper_bound(timestamp);
    return after == samples.begin() ? samples.end() : std::prev(after);
}
} // namespace

int main() {
    auto file = std::make_shared<utils::MemoryFile>();
    std::map<Fraction, std::uint8_t> a, b;
    {
        auto spec = video_schema({"a", "b"});
        auto options = video_create_options();
        for (const auto* name : {"a", "b"}) {
            options.columns[name].encoder = "gstreamer:x264enc";
            options.columns[name].encoder_options =
                av::GStreamerEncoderOptions{.properties = {{"bframes", 2}, {"key-int-max", 4}}};
        }
        options.columns["a"].timescale = 25;
        options.columns["b"].timescale = 50;
        options.spec = spec;
        auto writer = create_dataset(file, std::move(options));

        for (unsigned i = 0; i < 16; ++i) {
            const auto ta = Fraction(i, 25);
            const auto tb = Fraction(i, 50);
            a.emplace(ta, static_cast<std::uint8_t>(32 + i));
            b.emplace(tb, static_cast<std::uint8_t>(112 + i));
            writer->write(ta, {{"a", video_frame(a.at(ta))}}).get();
            writer->write(tb, {{"b", video_frame(b.at(tb))}}).get();
        }
        writer->close().get();
    }

    auto reader = open_dataset(file);
    std::vector<Fraction> queries;
    for (const auto& [timestamp, value] : a)
        queries.push_back(timestamp);
    for (const auto& [timestamp, value] : b)
        queries.push_back(timestamp);
    std::sort(queries.begin(), queries.end());
    queries.erase(std::unique(queries.begin(), queries.end()), queries.end());

    std::mt19937 rng(784);
    for (int repeat = 0; repeat < 3; ++repeat) {
        std::shuffle(queries.begin(), queries.end(), rng);
        for (const auto timestamp : queries) {
            for (const auto mode : {ReadMode::Exact, ReadMode::Previous}) {
                const auto row = reader->read(timestamp, std::nullopt, mode).get();
                auto check = [&](const char* name, const auto& samples) {
                    auto found = mode == ReadMode::Exact ? samples.find(timestamp)
                                                         : previous_sample(samples, timestamp);
                    assert(row.contains(name) == (found != samples.end()));
                    if (found != samples.end())
                        check_pixel(row.at(name), found->second);
                };
                check("a", a);
                check("b", b);
            }
        }
    }

    struct ExpectedSample {
        Fraction timestamp;
        std::string column;
        std::uint8_t value;
    };

    std::vector<ExpectedSample> expected_samples;
    for (const auto& [timestamp, value] : a)
        expected_samples.push_back({timestamp, "a", value});
    for (const auto& [timestamp, value] : b)
        expected_samples.push_back({timestamp, "b", value});
    std::sort(expected_samples.begin(), expected_samples.end(),
              [](const auto& lhs, const auto& rhs) {
                  if (lhs.timestamp != rhs.timestamp)
                      return lhs.timestamp < rhs.timestamp;
                  return lhs.column < rhs.column;
              });

    auto iterator = reader->read_range();
    for (const auto& expected : expected_samples) {
        auto sample = iterator.next().get();
        assert(sample);
        assert(sample->timestamp == expected.timestamp);
        assert(sample->column == expected.column);
        check_pixel(sample->value, expected.value);
    }
    assert(!iterator.next().get());
    reader->close().get();
}
