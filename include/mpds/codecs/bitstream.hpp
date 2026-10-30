#pragma once

#include "mpds/codecs/av_codec.hpp"

namespace mpds::av {

// MP4 sample-description representation and native caps adapter data.
// The codec driver uses VideoDecoderConfig directly; this structure is not
// part of codec transport. "extradata" holds avcC/hvcC/av1C, etc.
enum class CodecId { Unknown, MJPEG, H264, H265, AV1, Data };
enum class BitstreamFormat { Opaque, JPEG, LengthPrefixedNAL, AnnexB, AV1OBU };

struct CodecParameters {
    CodecId codec = CodecId::Unknown;
    Bytes extradata;
    BitstreamFormat bitstream_format = BitstreamFormat::Opaque;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

// MP4/native format boundary, not an intermediate step in codec transport.
VideoDecoderConfig decoder_config(const CodecParameters& parameters);
CodecParameters codec_parameters(const VideoDecoderConfig& config);

} // namespace mpds::av
