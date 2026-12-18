// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/utils/fraction.hpp"
#include <gst/gst.h>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace mpds::codecs::detail {

inline GstClockTime to_gst(std::optional<utils::Fraction> t) {
    if (!t)
        return GST_CLOCK_TIME_NONE;
    if (t->numerator() < 0)
        throw std::invalid_argument("negative timestamps are not representable in GstClockTime: " +
                                    std::to_string(t->numerator()) + "/" +
                                    std::to_string(t->denominator()));
    // Only the transport clock is rounded. Preserve the original rational
    // timestamps separately when mapping frames through the pipeline.
    const auto scaled = static_cast<__int128_t>(t->numerator()) * GST_SECOND;
    const auto rounded = (scaled + t->denominator() / 2) / t->denominator();
    if (rounded > std::numeric_limits<std::int64_t>::max())
        throw std::overflow_error("GStreamer timestamp exceeds signed range: " +
                                  std::to_string(t->numerator()) + "/" +
                                  std::to_string(t->denominator()));
    return static_cast<GstClockTime>(rounded);
}

inline std::optional<utils::Fraction> from_gst(GstClockTime t) {
    if (!GST_CLOCK_TIME_IS_VALID(t))
        return std::nullopt;
    if (t > INT64_MAX)
        throw std::overflow_error("GStreamer timestamp exceeds signed range: " + std::to_string(t));
    return utils::Fraction(static_cast<std::int64_t>(t), GST_SECOND);
}

inline std::optional<utils::Fraction> stream_timestamp(const GstSegment* segment, GstClockTime t) {
    if (!GST_CLOCK_TIME_IS_VALID(t))
        return std::nullopt;
    if (!segment || segment->format != GST_FORMAT_TIME)
        throw std::runtime_error(
            "GStreamer output has no time segment" +
            (segment ? ": format=" + std::to_string(static_cast<int>(segment->format))
                     : std::string{}));
    guint64 magnitude = 0;
    const gint sign = gst_segment_to_stream_time_full(segment, GST_FORMAT_TIME, t, &magnitude);
    if (!sign)
        throw std::runtime_error("GStreamer timestamp cannot be converted to stream time: " +
                                 std::to_string(t));
    if (magnitude > INT64_MAX)
        throw std::overflow_error("GStreamer stream time exceeds signed range: " +
                                  std::to_string(magnitude));
    const auto ticks = static_cast<std::int64_t>(magnitude);
    return utils::Fraction(sign < 0 ? -ticks : ticks, GST_SECOND);
}

} // namespace mpds::codecs::detail
