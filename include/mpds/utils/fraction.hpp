// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>
#include <charconv>
#include <cmath>
#include <compare>
#include <concepts>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace mpds::utils {

namespace detail {
#if defined(__SIZEOF_INT128__)
__extension__ using FractionInt128 = __int128;
__extension__ using FractionUInt128 = unsigned __int128;
#endif

template <class T>
concept FractionIntegral = std::integral<T> && !std::same_as<std::remove_cv_t<T>, bool> &&
                           (sizeof(T) <= 8);
} // namespace detail

// Exact rational number over any integer type; components are stored unreduced
// unless reduce() is called.
template <detail::FractionIntegral T = std::int64_t> class BasicFraction {
  public:
    using value_type = T;

    constexpr BasicFraction() noexcept = default;

    // Store components only; invalid denominators are rejected on use.
    constexpr BasicFraction(T numerator, T denominator) noexcept
        : numerator_(numerator), denominator_(denominator) {}

    // Parse integer, rational, or decimal/scientific notation exactly.
    static BasicFraction parse(std::string_view value) {
        const auto original = value;
        const auto slash = value.find('/');
        if (slash != value.npos) {
            if (value.find('/', slash + 1) != value.npos)
                throw std::invalid_argument("invalid rational: " + std::string(original));
            T n = 0, d = 0;
            const auto left = value.substr(0, slash), right = value.substr(slash + 1);
            const auto [np, ne] = std::from_chars(left.data(), left.data() + left.size(), n);
            const auto [dp, de] = std::from_chars(right.data(), right.data() + right.size(), d);
            if (ne != std::errc{} || de != std::errc{} || np != left.data() + left.size() ||
                dp != right.data() + right.size())
                throw std::invalid_argument("invalid rational: " + std::string(original));
            if (d <= 0)
                throw std::invalid_argument("fraction denominator must be positive: " +
                                            std::string(original));
            return {n, d};
        }
        bool negative = false, have_digit = false, dot = false;
        if (!value.empty() && (value.front() == '-' || value.front() == '+')) {
            negative = value.front() == '-';
            value.remove_prefix(1);
        }
        if constexpr (std::unsigned_integral<T>) {
            if (negative)
                throw std::invalid_argument("negative fraction for unsigned type: " +
                                            std::string(original));
        }
        Wide digits = 0;
        int decimal_places = 0;
        std::size_t pos = 0;
        for (; pos < value.size(); ++pos) {
            const char c = value[pos];
            if (c == 'e' || c == 'E')
                break;
            if (c == '.') {
                if (dot)
                    throw std::invalid_argument("invalid fraction decimal: " +
                                                std::string(original));
                dot = true;
                continue;
            }
            if (c < '0' || c > '9')
                throw std::invalid_argument("invalid fraction decimal: " + std::string(original));
            have_digit = true;
            digits = digits * 10 + (c - '0');
            if (digits > static_cast<Wide>(std::numeric_limits<T>::max()) +
                             (std::signed_integral<T> && negative ? 1 : 0))
                throw std::overflow_error("fraction exceeds integer bounds: " +
                                          std::string(original));
            if (dot)
                ++decimal_places;
        }
        if (!have_digit)
            throw std::invalid_argument("invalid fraction decimal: " + std::string(original));
        int exponent = 0;
        if (pos < value.size()) {
            auto exp = value.substr(pos + 1);
            if (!exp.empty() && exp.front() == '+')
                exp.remove_prefix(1);
            const auto [end, error] =
                std::from_chars(exp.data(), exp.data() + exp.size(), exponent);
            if (error != std::errc{} || end != exp.data() + exp.size())
                throw std::invalid_argument("invalid fraction exponent: " + std::string(original));
        }
        if (digits == 0)
            return {0, 1};
        while (decimal_places && digits % 10 == 0) {
            digits /= 10;
            --decimal_places;
        }
        const auto scale = static_cast<std::int64_t>(decimal_places) - exponent;
        if (scale < -19 || scale > 19)
            throw std::overflow_error("fraction exceeds integer bounds: " + std::string(original));
        Wide n = digits;
        Wide d = 1;
        if (scale > 0) {
            for (int i = 0; i < scale; ++i)
                d = checked_wide(d * 10, original);
        } else {
            for (int i = 0; i < -scale; ++i)
                n = checked_wide(n * 10, original);
        }
        if constexpr (std::signed_integral<T>) {
            return {checked(negative ? -n : n), checked(d)};
        } else {
            return {checked(n), checked(d)};
        }
    }

    // Convert an IEEE-754 floating-point value without decimal approximation.
    static BasicFraction from_double(double value) {
        if (!std::isfinite(value))
            throw std::invalid_argument("non-finite fraction: " + std::to_string(value));
        const auto bits = std::bit_cast<std::uint64_t>(value);
        std::uint64_t mantissa = bits & ((std::uint64_t{1} << 52) - 1);
        const int biased = static_cast<int>((bits >> 52) & 0x7ff);
        if (mantissa == 0 && biased == 0)
            return {0, 1};
        const bool negative = (bits >> 63) != 0;
        if constexpr (std::unsigned_integral<T>) {
            if (negative)
                throw std::invalid_argument("negative fraction for unsigned type: " +
                                            std::to_string(value));
        }
        int power = (biased ? biased - 1023 : -1022) - 52;
        if (biased)
            mantissa |= std::uint64_t{1} << 52;
        while (power < 0 && mantissa % 2 == 0) {
            mantissa >>= 1;
            ++power;
        }
        if (power > 63 || power < -63)
            throw std::overflow_error("floating-point fraction exceeds integer bounds: " +
                                      std::to_string(value));
        const Wide mag = power >= 0 ? (static_cast<Wide>(mantissa) << power)
                                    : static_cast<Wide>(mantissa);
        const Wide den = power < 0 ? (static_cast<Wide>(1) << -power) : static_cast<Wide>(1);
        if constexpr (std::signed_integral<T>) {
            return {checked(negative ? -mag : mag), checked(den)};
        } else {
            return {checked(mag), checked(den)};
        }
    }

    T numerator() const {
        validate();
        return numerator_;
    }

    T denominator() const {
        validate();
        return denominator_;
    }

    BasicFraction reduce() const {
        validate();
        using U = std::make_unsigned_t<T>;
        const U g = std::gcd(magnitude(numerator_), static_cast<U>(denominator_));
        if constexpr (std::signed_integral<T>) {
            return BasicFraction(static_cast<T>(static_cast<Wide>(numerator_) / g),
                                 static_cast<T>(static_cast<U>(denominator_) / g));
        } else {
            return BasicFraction(static_cast<T>(numerator_ / g), static_cast<T>(denominator_ / g));
        }
    }

    std::strong_ordering operator<=>(const BasicFraction& other) const {
        validate();
        other.validate();
        const Wide a = static_cast<Wide>(numerator_) * other.denominator_;
        const Wide b = static_cast<Wide>(other.numerator_) * denominator_;
        return a < b   ? std::strong_ordering::less
               : a > b ? std::strong_ordering::greater
                       : std::strong_ordering::equal;
    }

    bool operator==(const BasicFraction& other) const {
        return (*this <=> other) == std::strong_ordering::equal;
    }

    BasicFraction operator+(const BasicFraction& other) const {
        validate();
        other.validate();
        return combine(numerator_, denominator_, other.numerator_, other.denominator_, false);
    }

    BasicFraction operator-(const BasicFraction& other) const {
        validate();
        other.validate();
        return combine(numerator_, denominator_, other.numerator_, other.denominator_, true);
    }

    BasicFraction& operator+=(const BasicFraction& other) {
        return *this = *this + other;
    }

    BasicFraction& operator-=(const BasicFraction& other) {
        return *this = *this - other;
    }

  private:
    using Wide = std::conditional_t<std::signed_integral<T>, detail::FractionInt128,
                                    detail::FractionUInt128>;
    using UWide = detail::FractionUInt128;

    void validate() const {
        if constexpr (std::signed_integral<T>) {
            if (denominator_ <= 0)
                throw std::invalid_argument("fraction denominator must be positive: " +
                                            std::to_string(denominator_));
        } else {
            if (denominator_ == 0)
                throw std::invalid_argument("fraction denominator must be positive: 0");
        }
    }

    static std::make_unsigned_t<T> magnitude(T n) noexcept {
        using U = std::make_unsigned_t<T>;
        if constexpr (std::signed_integral<T>)
            return n >= 0 ? static_cast<U>(n) : static_cast<U>(-(n + 1)) + 1;
        else
            return n;
    }

    static T checked(Wide n) {
        if (n > static_cast<Wide>(std::numeric_limits<T>::max()) ||
            n < static_cast<Wide>(std::numeric_limits<T>::min()))
            throw std::overflow_error("fraction exceeds integer bounds");
        return static_cast<T>(n);
    }

    static Wide checked_wide(Wide n, std::string_view original) {
        if (n > static_cast<Wide>(std::numeric_limits<T>::max()) +
                    (std::signed_integral<T> ? 1 : 0))
            throw std::overflow_error("fraction exceeds integer bounds: " + std::string(original));
        return n;
    }

    static UWide wide_gcd(UWide a, UWide b) noexcept {
        while (b) {
            const auto r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    static BasicFraction combine(T xn, T xd, T yn, T yd, bool subtraction) {
        Wide n = static_cast<Wide>(xn) * yd;
        const Wide other = static_cast<Wide>(yn) * xd;
        if constexpr (std::unsigned_integral<T>) {
            if (subtraction) {
                if (n < other)
                    throw std::overflow_error("unsigned fraction subtraction underflow");
                n -= other;
            } else {
                if (n > std::numeric_limits<UWide>::max() - other)
                    throw std::overflow_error("fraction exceeds integer bounds");
                n += other;
            }
            const Wide d = static_cast<Wide>(xd) * yd;
            const UWide g = wide_gcd(n, d);
            return BasicFraction(checked(n / g), checked(d / g));
        } else {
            n += subtraction ? -other : other;
            const Wide d = static_cast<Wide>(xd) * yd;
            const UWide a = n < 0 ? static_cast<UWide>(-n) : static_cast<UWide>(n);
            const UWide g = wide_gcd(a, static_cast<UWide>(d));
            return BasicFraction(checked(n / static_cast<Wide>(g)),
                                 checked(d / static_cast<Wide>(g)));
        }
    }

    T numerator_ = 0;
    T denominator_ = 1;
};

using Fraction = BasicFraction<std::int64_t>;

} // namespace mpds::utils
