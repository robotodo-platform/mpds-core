#pragma once

#include <compare>
#include <cstdint>
#include <string_view>

namespace mpds::utils {

// Exact rational seconds, reduced only when components are requested. No implicit int, datetime or
// floating timestamp conversions are provided at the Dataset boundary.
class Fraction {
  public:
    constexpr Fraction() noexcept = default;

    // Store components only; invalid denominators are rejected on use.
    constexpr Fraction(std::int64_t numerator, std::int64_t denominator) noexcept
        : numerator_(numerator), denominator_(denominator) {}

    // Parse integer, rational, or decimal/scientific notation exactly.
    static Fraction parse(std::string_view value);
    // Convert an IEEE-754 floating-point value without decimal approximation.
    static Fraction from_double(double value);

    std::int64_t numerator() const;

    std::int64_t denominator() const;

    static Fraction from_ticks(std::int64_t ticks, std::int64_t timescale) {
        return Fraction(ticks, timescale);
    }

    static Fraction nanoseconds(std::int64_t ticks) {
        return Fraction(ticks, 1'000'000'000);
    }

    // Throws if the rational time is not exactly representable on this clock.
    std::int64_t ticks_exact(std::int64_t timescale) const;
    // Exact floor for lookup, not rounding the stored/query coordinate.
    std::int64_t ticks_floor(std::int64_t timescale) const;

    std::strong_ordering operator<=>(const Fraction& other) const;
    bool operator==(const Fraction& other) const;
    Fraction operator+(const Fraction& other) const;
    Fraction operator-(const Fraction& other) const;

    Fraction& operator+=(const Fraction& other) {
        return *this = *this + other;
    }

  private:
    void validate() const;

    std::int64_t numerator_ = 0;
    std::int64_t denominator_ = 1;
};

} // namespace mpds::utils
