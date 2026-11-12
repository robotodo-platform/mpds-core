#include "../support/dataset_test_support.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/fraction.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

using mpds::utils::Fraction;
using namespace mpds::test;

static_assert(!std::is_convertible_v<std::int64_t, Fraction>);
static_assert(!std::is_convertible_v<double, Fraction>);
static_assert(!std::is_convertible_v<std::chrono::system_clock::time_point, Fraction>);
static_assert(std::is_same_v<mpds::Timestamp, Fraction>);
static_assert(std::is_same_v<decltype(mpds::Packet::timestamp), Fraction>);

namespace {
template <class F> void rejects(F&& fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}

void check_pixel(const mpds::DatasetValue& image, std::uint8_t expected) {
    assert(std::abs(int(pixel(image)) - int(expected)) <= 4);
}
} // namespace

void test_main(int, char**) {
    constexpr Fraction deferred_invalid(1, 0);
    static_assert(noexcept(Fraction(1, 0)));
    rejects([&] { (void)(deferred_invalid == Fraction{}); });
    rejects([&] { (void)deferred_invalid.ticks_exact(1); });
    rejects([&] { (void)(Fraction(1, -2) + Fraction{}); });
    assert(Fraction(2, 6).numerator() == 1);
    assert(Fraction(2, 6).denominator() == 3);
    assert(Fraction(INT64_MIN, 2).numerator() == INT64_MIN / 2);
    assert(Fraction(0, INT64_MAX).denominator() == 1);
    assert(Fraction(2, 6) == Fraction(1, 3));
    assert(Fraction(-2, 6) == Fraction(-1, 3));
    assert(Fraction(0, 99) == Fraction{});
    assert(Fraction(1001, 30000).ticks_exact(30000) == 1001);
    assert(Fraction(-1001, 30000).ticks_exact(30000) == -1001);
    assert(Fraction(3, 2).ticks_floor(1) == 1);
    assert(Fraction(-3, 2).ticks_floor(1) == -2);
    assert(Fraction(1, 3) + Fraction(1, 6) == Fraction(1, 2));
    assert(Fraction(1, 3) - Fraction(2, 3) == Fraction(-1, 3));
    assert(Fraction(1001, 30000) + Fraction(1001, 30000) == Fraction(1001, 15000));
    assert(Fraction(1, 2000000000) < Fraction(1, 1000000000));
    assert(Fraction(2, 69) > Fraction::nanoseconds(28'985'507));
    assert(Fraction::parse("1001/30000") == Fraction(1001, 30000));
    assert(Fraction::parse("0.01") == Fraction(1, 100));
    assert(Fraction::parse("1e-3") == Fraction(1, 1000));
    assert(Fraction::from_double(0.5) == Fraction(1, 2));
    rejects([] { Fraction::parse("1/0"); });
    rejects([] { Fraction::parse("1.2.3"); });
    assert(Fraction::parse("1001/30000") == Fraction(1001, 30000));
    assert(Fraction::parse("0.25") == Fraction(1, 4));
    assert(Fraction::parse("1e-3") == Fraction(1, 1000));
    assert(Fraction::parse("1.25e2") == Fraction(125, 1));
    assert(Fraction::parse("-2.50") == Fraction(-5, 2));
    assert(Fraction::from_double(0.25) == Fraction(1, 4));
    assert(Fraction::from_double(0.1) == Fraction(3602879701896397LL, 36028797018963968LL));
    rejects([] { (void)Fraction::parse("0.1.2"); });
    rejects([] { (void)Fraction::parse("1/2/3"); });
    rejects([] { (void)Fraction::parse("1e100"); });
    rejects([] { (void)Fraction::from_double(std::numeric_limits<double>::infinity()); });
    rejects([] { (void)Fraction(1, 0).numerator(); });
    rejects([] { (void)Fraction(1, -2).denominator(); });
    rejects([] { (void)Fraction(1, 3).ticks_exact(1000000000); });
    rejects([] { (void)Fraction(1, 2000000000).ticks_exact(1000000000); });
    rejects([] { (void)Fraction(1, 3).ticks_floor(0); });
    rejects([] { (void)Fraction(INT64_MAX, 1).ticks_exact(1000000000); });
    rejects([] { (void)(Fraction(INT64_MAX, 1) + Fraction(1, 1)); });
    rejects([] { (void)(Fraction(INT64_MIN, 1) - Fraction(1, 1)); });

    // MP4's 30000 timescale preserves these rational frame timestamps exactly.
    // Nanosecond rounding is rejected.
    auto file = std::make_shared<mpds::utils::MemoryFile>();
    {
        auto options = video_create_options();
        options.column_options["frames"].timescale = 30000;
        options.spec = video_schema({"frames"});
        auto writer = create_dataset(file, std::move(options));
        rejects([&] {
            writer->write(Fraction::nanoseconds(33'366'667), {{"frames", video_frame(200)}}).get();
        });
        writer->write(Fraction(1001, 30000), {{"frames", video_frame(32)}}).get();
        writer->write(Fraction(2002, 30000), {{"frames", video_frame(96)}}).get();
        rejects(
            [&] { writer->write(Fraction(2002, 30000), {{"frames", video_frame(160)}}).get(); });
        writer->close().get();
    }
    {
        auto reader = open_dataset(file);
        check_pixel(reader->read(Fraction(1001, 30000)).get().at("frames"), 32);
        check_pixel(reader->read(Fraction(2002, 30000)).get().at("frames"), 96);
        assert(reader->read(Fraction::nanoseconds(33'366'667)).get().empty());
        check_pixel(reader->read(Fraction(1001, 30000), std::nullopt, mpds::ReadMode::Previous)
                        .get()
                        .at("frames"),
                    32);
        auto timeline = reader->read_range();
        auto first = timeline.next().get(), second = timeline.next().get();
        assert(first && first->timestamp == Fraction(1001, 30000) && first->column == "frames");
        assert(second && second->timestamp == Fraction(2002, 30000) && second->column == "frames");
        assert(!timeline.next().get());
        reader->close().get();
    }

    // MP4 itself retains sub-nanosecond timestamps; GStreamer Dataset clocks
    // are nanosecond-based, so this precision is verified at the container layer.
    file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::container::MP4Container writer(file, mpds::container::MP4Container::Mode::Write);
        const auto track = writer.add_track({
            .title = "fraction",
            .kind = mpds::container::TrackKind::Data,
            .timescale = 2'000'000'000,
        });
        writer.write(track, {
                                .config =
                                    mpds::codecs::DataConfig{
                                        .codec_uri = "urn:ietf:rfc:8259",
                                    },
                                .packet =
                                    mpds::Packet{
                                        .data = mpds::Bytes{1},
                                        .timestamp = Fraction(1, 2'000'000'000),
                                    },
                            });
        writer.write(track, {
                                .packet =
                                    mpds::Packet{
                                        .data = mpds::Bytes{2},
                                        .timestamp = Fraction(1, 1'000'000'000),
                                    },
                            });
        writer.finalize();
    }
    {
        mpds::container::MP4Container reader(file);
        assert(reader.presentation_times(0) ==
               (std::vector<Fraction>{Fraction(1, 2'000'000'000), Fraction(1, 1'000'000'000)}));
        assert(reader.presentation_time_at(0, 0) == Fraction(1, 2'000'000'000));
        assert(reader.presentation_time_at(0, 1) == Fraction(1, 1'000'000'000));
    }

    // Dataset columns have independent clocks and preserve their nonzero origins.
    file = std::make_shared<mpds::utils::MemoryFile>();
    {
        auto options = video_create_options();
        options.column_options["a"].timescale = 1000;
        options.column_options["b"].timescale = 30000;
        options.spec = video_schema({"a", "b"});
        auto writer = create_dataset(file, std::move(options));
        writer->write(Fraction(1, 25), {{"a", video_frame(32)}}).get();
        writer->write(Fraction(2, 25), {{"b", video_frame(80)}}).get();
        writer->write(Fraction(2, 25), {{"a", video_frame(128)}}).get();
        writer->close().get();
    }
    {
        auto storage = std::make_shared<mpds::container::MP4Container>(file);
        auto reader = open_dataset(file);
        assert(storage->presentation_times(0) ==
               (std::vector<Fraction>{Fraction(1, 25), Fraction(2, 25)}));
        assert(storage->presentation_times(1) == (std::vector<Fraction>{Fraction(2, 25)}));
        assert(reader->read(Fraction(0, 1)).get().empty());
        assert(reader->read(Fraction(0, 1), std::nullopt, mpds::ReadMode::Previous).get().empty());
        check_pixel(reader->read(Fraction(1, 25)).get().at("a"), 32);
        assert(!reader->read(Fraction(1, 25)).get().contains("b"));
        assert(reader->read(Fraction(3, 50)).get().empty());
        const auto at_two = reader->read(Fraction(2, 25)).get();
        assert(at_two.size() == 2);
        check_pixel(at_two.at("a"), 128);
        check_pixel(at_two.at("b"), 80);
        const auto previous =
            reader->read(Fraction(3, 25), std::nullopt, mpds::ReadMode::Previous).get();
        assert(previous.size() == 2);
        check_pixel(previous.at("a"), 128);
        check_pixel(previous.at("b"), 80);
        const std::vector<std::pair<mpds::Timestamp, std::string>> expected{
            {Fraction(1, 25), "a"}, {Fraction(2, 25), "a"}, {Fraction(2, 25), "b"}};
        auto iterator = reader->read_range();
        for (const auto& [timestamp, column] : expected) {
            auto item = iterator.next().get();
            assert(item && item->timestamp == timestamp && item->column == column);
        }
        assert(!iterator.next().get());
        reader->close().get();
    }
}
