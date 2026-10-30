#include "mpds/codecs/bitstream.hpp"
#include <stdexcept>
#include <string>

namespace mpds::av {

namespace {

std::string codec_string(const CodecParameters& input) {
    if (input.codec == CodecId::MJPEG)
        return "mjpeg";
    if (input.codec == CodecId::H265) {
        if (input.bitstream_format != BitstreamFormat::LengthPrefixedNAL ||
            input.extradata.size() < 23 || input.extradata[0] != 1)
            throw std::invalid_argument("browser HEVC decoder requires valid hvcC");
        const auto& hvc = input.extradata;
        const auto space = (hvc[1] >> 6) & 3;
        const auto profile = hvc[1] & 31;
        std::uint32_t compatibility = (std::uint32_t(hvc[2]) << 24) |
                                      (std::uint32_t(hvc[3]) << 16) | (std::uint32_t(hvc[4]) << 8) |
                                      std::uint32_t(hvc[5]);
        // RFC 6381 / ISO BMFF HEVC compatibility flags use reversed bit
        // order in codec strings (e.g. 0x60000000 -> "6").
        std::uint32_t reversed = 0;
        for (int bit = 0; bit < 32; ++bit) {
            reversed = (reversed << 1) | (compatibility & 1);
            compatibility >>= 1;
        }
        std::string result = "hvc1.";
        if (space)
            result.push_back(" ABC"[space]);
        result += std::to_string(profile) + ".";
        constexpr char hex[] = "0123456789ABCDEF";
        auto make_hex = [&](std::uint32_t value) {
            std::string out;
            do {
                out.insert(out.begin(), hex[value & 15]);
                value >>= 4;
            } while (value);
            return out;
        };
        result += make_hex(reversed);
        result += (hvc[1] & 0x20) ? ".H" : ".L";
        result += std::to_string(hvc[12]);
        // Omit trailing zero constraint bytes but retain all meaningful
        // bytes in the original ISO-defined order.
        int last = 11;
        while (last >= 6 && hvc[last] == 0)
            --last;
        for (int i = 6; i <= last; ++i) {
            result.push_back('.');
            const auto byte = hvc[i];
            result.push_back(hex[byte >> 4]);
            result.push_back(hex[byte & 15]);
        }
        return result;
    }
    if (input.codec == CodecId::AV1) {
        if (input.bitstream_format != BitstreamFormat::AV1OBU || input.extradata.size() < 4 ||
            input.extradata[0] != 0x81)
            throw std::invalid_argument("browser AV1 decoder requires AV1OBU and valid av1C");
        const auto profile = (input.extradata[1] >> 5) & 7;
        const auto level = input.extradata[1] & 31;
        const auto tier = (input.extradata[2] & 0x80) ? 'H' : 'M';
        const auto depth = (input.extradata[2] & 0x20) ? 12 : (input.extradata[2] & 0x40) ? 10 : 8;
        if (profile > 2 || (depth == 12 && !(input.extradata[2] & 0x40)))
            throw std::invalid_argument("invalid AV1 profile/bit-depth configuration");
        auto two = [](unsigned value) {
            return std::string(value < 10 ? "0" : "") + std::to_string(value);
        };
        return "av01." + std::to_string(profile) + "." + two(level) + tier + "." + two(depth);
    }
    if (input.codec != CodecId::H264 ||
        input.bitstream_format != BitstreamFormat::LengthPrefixedNAL ||
        input.extradata.size() < 7 || input.extradata[0] != 1)
        throw std::invalid_argument("browser decoder requires H.264 avcC, HEVC hvcC or AV1 av1C");
    constexpr char digits[] = "0123456789abcdef";
    std::string result = "avc1.";
    for (int i = 1; i <= 3; ++i) {
        const auto byte = input.extradata[i];
        result.push_back(digits[byte >> 4]);
        result.push_back(digits[byte & 15]);
    }
    return result;
}

} // namespace

VideoDecoderConfig decoder_config(const CodecParameters& parameters) {
    auto normalized = parameters;
    if ((normalized.codec == CodecId::H264 || normalized.codec == CodecId::H265) &&
        !normalized.extradata.empty())
        normalized.bitstream_format = BitstreamFormat::LengthPrefixedNAL;
    return {codec_string(normalized), parameters.extradata, parameters.width, parameters.height};
}

CodecParameters codec_parameters(const VideoDecoderConfig& config) {
    CodecParameters result;
    result.width = config.coded_width;
    result.height = config.coded_height;
    result.extradata = config.description;
    if (config.codec.starts_with("avc1.") || config.codec.starts_with("avc3.")) {
        result.codec = CodecId::H264;
        result.bitstream_format = config.description.empty() ? BitstreamFormat::AnnexB
                                                             : BitstreamFormat::LengthPrefixedNAL;
    } else if (config.codec.starts_with("hvc1.") || config.codec.starts_with("hev1.")) {
        result.codec = CodecId::H265;
        result.bitstream_format = config.description.empty() ? BitstreamFormat::AnnexB
                                                             : BitstreamFormat::LengthPrefixedNAL;
    } else if (config.codec.starts_with("av01.")) {
        result.codec = CodecId::AV1;
        result.bitstream_format = BitstreamFormat::AV1OBU;
    } else if (config.codec == "mjpeg") {
        result.codec = CodecId::MJPEG;
        result.bitstream_format = BitstreamFormat::JPEG;
    } else {
        throw std::invalid_argument("unsupported video codec string: " + config.codec);
    }
    return result;
}

} // namespace mpds::av
