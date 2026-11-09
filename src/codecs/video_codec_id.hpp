#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace mpds::codecs::detail {

enum class VideoSampleEntry { Avc1, Avc3, Hvc1, Hev1, Av01, Mp4v };

struct VideoCodecIdentifier {
    VideoSampleEntry sample_entry;
    std::string_view parameters;
};

inline std::optional<VideoCodecIdentifier>
parse_video_codec_identifier(std::string_view value) noexcept {
    const auto separator = value.find('.');
    const auto sample_entry = value.substr(0, separator);
    const auto parameters =
        separator == std::string_view::npos ? std::string_view{} : value.substr(separator + 1);
    if (separator != std::string_view::npos && parameters.empty())
        return std::nullopt;

    if (sample_entry == "avc1")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Avc1,
            .parameters = parameters,
        };
    if (sample_entry == "avc3")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Avc3,
            .parameters = parameters,
        };
    if (sample_entry == "hvc1")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Hvc1,
            .parameters = parameters,
        };
    if (sample_entry == "hev1")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Hev1,
            .parameters = parameters,
        };
    if (sample_entry == "av01")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Av01,
            .parameters = parameters,
        };
    if (sample_entry == "mp4v" && parameters == "6C")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Mp4v,
            .parameters = parameters,
        };
    return std::nullopt;
}

inline std::string format_video_codec_identifier(VideoSampleEntry sample_entry,
                                                 std::string_view parameters) {
    std::string result;
    switch (sample_entry) {
    case VideoSampleEntry::Avc1:
        result = "avc1";
        break;
    case VideoSampleEntry::Avc3:
        result = "avc3";
        break;
    case VideoSampleEntry::Hvc1:
        result = "hvc1";
        break;
    case VideoSampleEntry::Hev1:
        result = "hev1";
        break;
    case VideoSampleEntry::Av01:
        result = "av01";
        break;
    case VideoSampleEntry::Mp4v:
        result = "mp4v";
        break;
    }
    if (!parameters.empty()) {
        result.push_back('.');
        result.append(parameters);
    }
    return result;
}

inline bool is_avc(VideoSampleEntry entry) noexcept {
    return entry == VideoSampleEntry::Avc1 || entry == VideoSampleEntry::Avc3;
}

inline bool is_hevc(VideoSampleEntry entry) noexcept {
    return entry == VideoSampleEntry::Hvc1 || entry == VideoSampleEntry::Hev1;
}

} // namespace mpds::codecs::detail
