#pragma once

#include "mpds/codecs/av_codec.hpp"
#include <span>

namespace mpds::av {

// Backend-neutral description exchanged between a codec and an MP4 bridge.
// "extradata" holds the codec-specific configuration (e.g., avcC/hvcC/av1C).
enum class CodecId { Unknown, MJPEG, H264, H265, AV1, Data };
enum class BitstreamFormat { Opaque, JPEG, LengthPrefixedNAL, AnnexB, AV1OBU };

struct CodecParameters {
    CodecId codec = CodecId::Unknown;
    Bytes extradata;
    BitstreamFormat bitstream_format = BitstreamFormat::Opaque;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

// Explicit bridge between a persisted bitstream description and the public
// WebCodecs-style decoder configuration. Container clocks stay in the container.
VideoDecoderConfig decoder_config(const CodecParameters& parameters);
CodecParameters codec_parameters(const VideoDecoderConfig& config);

Bytes convert_codec_packet(const CodecParameters& source, const CodecParameters& target,
                           std::span<const std::uint8_t> packet);
Bytes convert_codec_packet(const CodecParameters& source, const CodecParameters& target,
                           Bytes&& packet);

} // namespace mpds::av
