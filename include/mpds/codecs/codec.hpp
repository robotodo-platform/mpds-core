#pragma once

#include "mpds/codecs/packet.hpp"
#include "mpds/datatypes/image.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <variant>

namespace mpds::av {
class VideoEncoder;
class VideoDecoder;
} // namespace mpds::av

namespace mpds::codecs {

class DataEncoder;
class DataDecoder;
using Encoder = std::variant<std::unique_ptr<av::VideoEncoder>, std::unique_ptr<DataEncoder>>;
using Decoder = std::variant<std::unique_ptr<av::VideoDecoder>, std::unique_ptr<DataDecoder>>;

enum class CodecState { Unconfigured, Configured, Closed };

struct VideoConfig {
    std::string codec_id{};
    Bytes codec_privdata{};
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    PixelFormat input_pixel_format = PixelFormat::RGB24;
    bool operator==(const VideoConfig&) const = default;
};

struct DataConfig {
    std::string codec_uri{};
    Bytes codec_privdata{};
    bool operator==(const DataConfig&) const = default;
};

using CodecConfig = std::variant<VideoConfig, DataConfig>;
using EncodedSample = ::mpds::EncodedSample<CodecConfig>;
using VideoSample = ::mpds::EncodedSample<VideoConfig>;
using DataSample = ::mpds::EncodedSample<DataConfig>;

} // namespace mpds::codecs
