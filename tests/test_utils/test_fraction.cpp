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
    assert(Fraction(2, 6).numerator() == 2);
    assert(Fraction(2, 6).denominator() == 6);
    assert(Fraction(2, 6).reduce().numerator() == 1);
    assert(Fraction(2, 6).reduce().denominator() == 3);
    assert(Fraction(INT64_MIN, 2).reduce().numerator() == INT64_MIN / 2);
    assert(Fraction(0, INT64_MAX).reduce().denominator() == 1);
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

    // Generic integer types (signed and unsigned).
    using F32 = mpds::utils::BasicFraction<std::int32_t>;
    static_assert(!std::is_convertible_v<std::int32_t, F32>);
    assert(F32(6, 9).numerator() == 6);
    assert(F32(6, 9).denominator() == 9);
    assert(F32(6, 9).reduce().numerator() == 2);
    assert(F32(6, 9).reduce().denominator() == 3);
    assert(F32(1, 3) + F32(1, 6) == F32(1, 2));
    assert(F32::parse("-2.5") == F32(-5, 2));
    assert(F32::from_double(0.25) == F32(1, 4));
    rejects([] { (void)(F32(INT32_MAX, 1) + F32(1, 1)); });

    using U32 = mpds::utils::BasicFraction<std::uint32_t>;
    assert(U32(4, 8).numerator() == 4);
    assert(U32(4, 8).reduce().numerator() == 1);
    assert(U32(4, 8).reduce().denominator() == 2);
    assert(U32(1, 2) + U32(1, 3) == U32(5, 6));
    assert(U32(5, 6) - U32(1, 3) == U32(1, 2));
    assert(U32::parse("0.25") == U32(1, 4));
    assert(U32::from_double(0.5) == U32(1, 2));
    rejects([] { (void)(U32(1, 3) - U32(1, 2)); });
    rejects([] { (void)U32::parse("-1/2"); });
    rejects([] { (void)U32::from_double(-0.5); });
    rejects([] { (void)U32(1, 0).numerator(); });

    using U64 = mpds::utils::BasicFraction<std::uint64_t>;
    assert(U64(UINT64_MAX - 1, UINT64_MAX) < U64(1, 1));
    assert(U64(2, 4).reduce() == U64(1, 2));
}
