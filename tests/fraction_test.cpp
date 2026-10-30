#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "mpds/utils/fraction.hpp"
#include "test_executor.hpp"
#include <cassert>
#include <cstdint>
#include <limits>
#include <type_traits>

using mpds::utils::Fraction;
static_assert(!std::is_convertible_v<std::int64_t, Fraction>);
static_assert(!std::is_convertible_v<double, Fraction>);
static_assert(!std::is_convertible_v<std::chrono::system_clock::time_point, Fraction>);
static_assert(std::is_same_v<mpds::Timestamp, Fraction>);
static_assert(std::is_same_v<decltype(mpds::av::EncodedVideoChunk::timestamp), Fraction>);

namespace {
mpds::Bytes opaque(std::string_view text) {
    return {text.begin(), text.end()};
}

std::int64_t number(const mpds::Row& row, const char* feature) {
    const auto& bytes = std::get<mpds::Bytes>(row.at(feature));
    return std::stoll(std::string(bytes.begin(), bytes.end()));
}

template <class F> void rejects(F&& fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}
} // namespace

int main() {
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

    // MPDS metadata 1001/30000 can be represented without rounding by an MP4
    // timescale of 30000. A nanosecond approximation must be rejected.
    auto file = std::make_shared<mpds::utils::MemoryFile>();
    {
        auto writer = mpds::Dataset::create(
            file,
            mpds::Metadata::parse(
                R"({"features":{"frames":{"type":"application/json","time_base":"1001/30000"}}})"),
            test_schedule());

        rejects([&] {
            writer->write(Fraction::nanoseconds(33'366'667), {{"frames", opaque("99")}}).get();
        });
        writer->write(Fraction(1001, 30000), {{"frames", opaque("1")}}).get();
        writer->write(Fraction(2002, 30000), {{"frames", opaque("2")}}).get();
        rejects([&] { writer->write(Fraction(2002, 30000), {{"frames", opaque("3")}}).get(); });
        writer->close().get();
    }
    {
        auto storage = std::make_shared<mpds::av::MP4Container>(file);
        auto reader = mpds::Dataset::open(file, test_schedule());
        assert(number(reader->read(Fraction(1001, 30000)).get(), "frames") == 1);
        assert(number(reader->read(Fraction(2002, 30000)).get(), "frames") == 2);
        assert(reader->read(Fraction::nanoseconds(33'366'667)).get().empty());
        assert(number(reader->read(Fraction(1001, 30000), mpds::ReadMode::Previous).get(),
                      "frames") == 1);
        auto timeline = reader->iterate();
        auto first = timeline.next().get(), second = timeline.next().get();
        assert(first && first->first == Fraction(1001, 30000));
        assert(second && second->first == Fraction(2002, 30000));
        assert(!timeline.next().get());
        reader->close().get();
    }

    // MP4 can represent two samples closer together than one nanosecond.
    // Dataset must not merge them when enumerating or querying timestamps.
    file = std::make_shared<mpds::utils::MemoryFile>();
    {
        auto writer = mpds::Dataset::create(
            file,
            mpds::Metadata::parse(
                R"({"features":{"x":{"type":"application/json","time_base":"1/2000000000"}}})"),
            test_schedule());
        writer->write(Fraction(1, 2000000000), {{"x", opaque("1")}}).get();
        writer->write(Fraction(1, 1000000000), {{"x", opaque("2")}}).get();
        writer->close().get();
    }
    {
        auto storage = std::make_shared<mpds::av::MP4Container>(file);
        auto reader = mpds::Dataset::open(file, test_schedule());
        auto it = reader->iterate();
        auto first = it.next().get(), second = it.next().get();
        assert(first && first->first == Fraction(1, 2000000000));
        assert(second && second->first == Fraction(1, 1000000000));
        assert(!it.next().get());
        assert(reader->read(Fraction::nanoseconds(0)).get().empty());
        assert(number(reader->read(Fraction(1, 2000000000)).get(), "x") == 1);
        assert(reader->read(Fraction(INT64_MAX, 1)).get().empty());
        assert(reader->read(Fraction(INT64_MIN, 1), mpds::ReadMode::Previous).get().empty());
        assert(number(reader->read(Fraction(INT64_MAX, 1), mpds::ReadMode::Previous).get(), "x") ==
               2);
        reader->close().get();
    }

    // MPDS feature clocks are independent: the first sample is not
    // implicitly rebased to zero when the file is reopened.
    file = std::make_shared<mpds::utils::MemoryFile>();
    {
        auto writer = mpds::Dataset::create(
            file,
            mpds::Metadata::parse(
                R"({"features":{"a":{"type":"application/json","time_base":"1/1000"},"b":{"type":"application/json","time_base":"1001/30000"}}})"),
            test_schedule());
        writer->write(Fraction(7, 2), {{"a", opaque("11")}}).get();
        writer->write(Fraction(10, 1), {{"b", opaque("22")}}).get();
        writer->write(Fraction(11, 1), {{"a", opaque("33")}}).get();
        writer->close().get();
    }
    {
        auto storage = std::make_shared<mpds::av::MP4Container>(file);
        auto reader = mpds::Dataset::open(file, test_schedule());
        assert(storage->timestamps(0) == (std::vector<mpds::av::Timestamp>{3500, 11000}));
        assert(storage->timestamps(1) == (std::vector<mpds::av::Timestamp>{300000}));
        assert(reader->read(Fraction(3, 1)).get().empty());
        assert(reader->read(Fraction(3, 1), mpds::ReadMode::Previous).get().empty());
        assert(number(reader->read(Fraction(7, 2)).get(), "a") == 11);
        assert(!reader->read(Fraction(7, 2)).get().contains("b"));
        assert(reader->read(Fraction(9, 1)).get().empty());
        const auto at_ten = reader->read(Fraction(10, 1)).get();
        assert(at_ten.size() == 1 && at_ten.contains("b"));
        assert(number(at_ten, "b") == 22);
        const auto previous = reader->read(Fraction(21, 2), mpds::ReadMode::Previous).get();
        assert(previous.size() == 2);
        assert(number(previous, "a") == 11);
        assert(number(previous, "b") == 22);
        const std::vector<mpds::Timestamp> expected{Fraction(7, 2), Fraction(10, 1),
                                                    Fraction(11, 1)};
        auto iterator = reader->iterate();
        for (auto t : expected) {
            auto item = iterator.next().get();
            assert(item && item->first == t && item->second.size() == 1);
        }
        assert(!iterator.next().get());
        reader->close().get();
    }
}
