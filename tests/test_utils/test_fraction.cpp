// SPDX-License-Identifier: Apache-2.0
#include "mpds/container/common.hpp"
#include "mpds/dataset.hpp"
#include "mpds/utils/fraction.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

using mpds::utils::Fraction;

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
} // namespace

void test_main(int, char**) {
    constexpr Fraction deferred_invalid(1, 0);
    static_assert(noexcept(Fraction(1, 0)));
    rejects([&] { (void)(deferred_invalid == Fraction{}); });
    rejects([&] { (void)(Fraction(1, -2) + Fraction{}); });
    assert(Fraction(2, 6).numerator() == 1);
    assert(Fraction(2, 6).denominator() == 3);
    assert(Fraction(INT64_MIN, 2).numerator() == INT64_MIN / 2);
    assert(Fraction(0, INT64_MAX).denominator() == 1);
    assert(Fraction(2, 6) == Fraction(1, 3));
    assert(Fraction(-2, 6) == Fraction(-1, 3));
    assert(Fraction(0, 99) == Fraction{});
    assert(Fraction(1, 3) + Fraction(1, 6) == Fraction(1, 2));
    assert(Fraction(1, 3) - Fraction(2, 3) == Fraction(-1, 3));
    assert(Fraction(1001, 30000) + Fraction(1001, 30000) == Fraction(1001, 15000));
    assert(Fraction(1, 2000000000) < Fraction(1, 1000000000));
    assert(Fraction(2, 69) > Fraction(28'985'507, 1'000'000'000));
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
    rejects([] { (void)(Fraction(INT64_MAX, 1) + Fraction(1, 1)); });
    rejects([] { (void)(Fraction(INT64_MIN, 1) - Fraction(1, 1)); });
}
