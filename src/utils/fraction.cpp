#include "mpds/utils/fraction.hpp"
#include <bit>
#include <charconv>
#include <climits>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace mpds::utils {
namespace {
std::int64_t checked(__int128 n) {
    if (n > INT64_MAX || n < INT64_MIN)
        throw std::overflow_error("fraction exceeds int64 bounds");
    return static_cast<std::int64_t>(n);
}

std::uint64_t magnitude(std::int64_t n) {
    return n >= 0 ? std::uint64_t(n) : std::uint64_t(-(n + 1)) + 1;
}

Fraction combine(std::int64_t xn, std::int64_t xd, std::int64_t yn, std::int64_t yd,
                 bool subtraction) {
    __int128 n = static_cast<__int128>(xn) * yd;
    const __int128 other = static_cast<__int128>(yn) * xd;
    n += subtraction ? -other : other;
    __int128 d = static_cast<__int128>(xd) * yd;
    __int128 a = n < 0 ? -n : n;
    __int128 b = d;
    while (b) {
        auto r = a % b;
        a = b;
        b = r;
    }
    return Fraction(checked(n / a), checked(d / a));
}
} // namespace

void Fraction::validate() const {
    if (denominator_ <= 0)
        throw std::invalid_argument("fraction denominator must be positive");
}

std::int64_t Fraction::numerator() const {
    validate();
    const auto gcd = std::gcd(magnitude(numerator_), std::uint64_t(denominator_));
    return static_cast<std::int64_t>(static_cast<__int128>(numerator_) / gcd);
}

std::int64_t Fraction::denominator() const {
    validate();
    const auto gcd = std::gcd(magnitude(numerator_), std::uint64_t(denominator_));
    return static_cast<std::int64_t>(std::uint64_t(denominator_) / gcd);
}

Fraction Fraction::parse(std::string_view value) {
    const auto slash = value.find('/');
    if (slash != value.npos) {
        if (value.find('/', slash + 1) != value.npos)
            throw std::invalid_argument("invalid rational");
        std::int64_t n = 0, d = 0;
        const auto left = value.substr(0, slash), right = value.substr(slash + 1);
        const auto [np, ne] = std::from_chars(left.data(), left.data() + left.size(), n);
        const auto [dp, de] = std::from_chars(right.data(), right.data() + right.size(), d);
        if (ne != std::errc{} || de != std::errc{} || np != left.data() + left.size() ||
            dp != right.data() + right.size())
            throw std::invalid_argument("invalid rational");
        if (d <= 0)
            throw std::invalid_argument("fraction denominator must be positive");
        return {n, d};
    }
    bool negative = false, have_digit = false, dot = false;
    if (!value.empty() && (value.front() == '-' || value.front() == '+')) {
        negative = value.front() == '-';
        value.remove_prefix(1);
    }
    std::int64_t digits = 0;
    int decimal_places = 0;
    std::size_t pos = 0;
    for (; pos < value.size(); ++pos) {
        const char c = value[pos];
        if (c == 'e' || c == 'E')
            break;
        if (c == '.') {
            if (dot)
                throw std::invalid_argument("invalid fraction decimal");
            dot = true;
            continue;
        }
        if (c < '0' || c > '9')
            throw std::invalid_argument("invalid fraction decimal");
        have_digit = true;
        digits = checked(static_cast<__int128>(digits) * 10 + (c - '0'));
        if (dot)
            ++decimal_places;
    }
    if (!have_digit)
        throw std::invalid_argument("invalid fraction decimal");
    int exponent = 0;
    if (pos < value.size()) {
        auto exp = value.substr(pos + 1);
        if (!exp.empty() && exp.front() == '+')
            exp.remove_prefix(1);
        const auto [end, error] = std::from_chars(exp.data(), exp.data() + exp.size(), exponent);
        if (error != std::errc{} || end != exp.data() + exp.size())
            throw std::invalid_argument("invalid fraction exponent");
    }
    if (digits == 0)
        return {0, 1};
    while (decimal_places && digits % 10 == 0) {
        digits /= 10;
        --decimal_places;
    }
    const auto scale = static_cast<std::int64_t>(decimal_places) - exponent;
    std::int64_t n = digits, d = 1;
    if (scale < -18 || scale > 18)
        throw std::overflow_error("fraction exceeds int64 bounds");
    if (scale > 0) {
        for (int i = 0; i < scale; ++i)
            d = checked(static_cast<__int128>(d) * 10);
    } else {
        for (int i = 0; i < -scale; ++i)
            n = checked(static_cast<__int128>(n) * 10);
    }
    return {negative ? -n : n, d};
}

Fraction Fraction::from_double(double value) {
    if (!std::isfinite(value))
        throw std::invalid_argument("non-finite fraction");
    const auto bits = std::bit_cast<std::uint64_t>(value);
    std::uint64_t mantissa = bits & ((std::uint64_t{1} << 52) - 1);
    const int biased = static_cast<int>((bits >> 52) & 0x7ff);
    if (mantissa == 0 && biased == 0)
        return {0, 1};
    int power = (biased ? biased - 1023 : -1022) - 52;
    if (biased)
        mantissa |= std::uint64_t{1} << 52;
    while (power < 0 && mantissa % 2 == 0) {
        mantissa >>= 1;
        ++power;
    }
    if (power > 62 || power < -62)
        throw std::overflow_error("floating-point fraction exceeds int64 bounds");
    const auto n = checked(power >= 0 ? static_cast<__int128>(mantissa) << power
                                      : static_cast<__int128>(mantissa));
    const auto d = power < 0 ? std::int64_t{1} << -power : 1;
    return {(bits >> 63) ? -n : n, d};
}

std::int64_t Fraction::ticks_exact(std::int64_t scale) const {
    validate();
    if (scale <= 0)
        throw std::invalid_argument("timescale must be positive");
    const __int128 n = static_cast<__int128>(numerator_) * scale;
    if (n % denominator_)
        throw std::invalid_argument("timestamp is not exactly representable on target timebase");
    return checked(n / denominator_);
}

std::int64_t Fraction::ticks_floor(std::int64_t scale) const {
    validate();
    if (scale <= 0)
        throw std::invalid_argument("timescale must be positive");
    const __int128 n = static_cast<__int128>(numerator_) * scale;
    __int128 result = n / denominator_;
    if (n % denominator_ < 0)
        --result;
    return checked(result);
}

std::strong_ordering Fraction::operator<=>(const Fraction& other) const {
    validate();
    other.validate();
    const __int128 a = static_cast<__int128>(numerator_) * other.denominator_;
    const __int128 b = static_cast<__int128>(other.numerator_) * denominator_;
    return a < b   ? std::strong_ordering::less
           : a > b ? std::strong_ordering::greater
                   : std::strong_ordering::equal;
}

bool Fraction::operator==(const Fraction& other) const {
    return (*this <=> other) == std::strong_ordering::equal;
}

Fraction Fraction::operator+(const Fraction& other) const {
    validate();
    other.validate();
    return combine(numerator_, denominator_, other.numerator_, other.denominator_, false);
}

Fraction Fraction::operator-(const Fraction& other) const {
    validate();
    other.validate();
    return combine(numerator_, denominator_, other.numerator_, other.denominator_, true);
}
} // namespace mpds::utils
