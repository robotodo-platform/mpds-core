#include "../codec_collector.hpp"
#include "../test_image.hpp"
#include "mpds/codecs/webcodecs.hpp"
// Browser Emscripten integration fixture. Executes the *real* C++
// typed video codec, calls real browser VideoDecoder, then validates the returned
// C++ callback outputs. No codec mocks or simulated native callbacks.
#include "mpds/codecs/av_codec.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/utils/io.hpp"
#include <cstdint>
#include <cstdio>
#include <emscripten.h>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
std::unique_ptr<mpds::test::CodecCollector> codec;
std::vector<std::int64_t> decoded_pts;
std::unique_ptr<mpds::test::CodecCollector> encoder;
std::vector<mpds::test::MediaBuffer> encoded_packets;
std::optional<mpds::av::VideoDecoderConfig> encoded_parameters;
std::optional<mpds::av::VideoDecoderConfig> decoder_parameters;
std::unordered_map<std::int64_t, mpds::av::Bytes> expected_frames;
std::set<std::int64_t> decoded_seen;
std::set<std::int64_t> encoded_seen;
std::optional<mpds::utils::Fraction> last_encoded_dts;
std::size_t encoder_input_count = 0;
int total_resets = 0;
int allowed_mae = 15;
std::uint32_t expected_width = 64, expected_height = 64;

std::size_t expected_i420_bytes() {
    const auto w = static_cast<std::size_t>(expected_width);
    const auto h = static_cast<std::size_t>(expected_height);
    return w * h + 2 * ((w + 1) / 2) * ((h + 1) / 2);
}

int fail(const char* operation, const std::exception& e) {
    std::fprintf(stderr, "MPDS WASM WebCodecs %s: %s\n", operation, e.what());
    return -1;
}

std::int64_t pts_microseconds(const mpds::utils::Fraction& t) {
    const auto count = static_cast<__int128>(t.numerator()) * 1'000'000;
    if (count % t.denominator() != 0)
        throw std::runtime_error("decoded PTS is not an exact microsecond");
    return static_cast<std::int64_t>(count / t.denominator());
}
} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int mpds_wasm_open(const std::uint8_t* avcc, int size,
                                        const char* codec_string, int width, int height) {
    try {
        if (!avcc || size < 7 || !codec_string || !*codec_string || width < 1 || height < 1)
            throw std::invalid_argument("bad browser AVC configuration");
        mpds::av::VideoDecoderConfig parameters{codec_string,
                                                {avcc, avcc + size},
                                                static_cast<std::uint32_t>(width),
                                                static_cast<std::uint32_t>(height)};
        codec = mpds::test::make_browser_webcodecs_decoder();
        codec->configure(parameters);
        expected_width = static_cast<std::uint32_t>(width);
        expected_height = static_cast<std::uint32_t>(height);
        decoder_parameters = parameters;
        decoded_pts.clear();
        decoded_seen.clear();
        expected_frames.clear();
        total_resets = 0;
        allowed_mae = 15;
        return 0;
    } catch (const std::exception& e) {
        codec.reset();
        return fail("open", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_open_image(const std::uint8_t* avcc, int size,
                                              const char* codec_string, int width, int height) {
    if (mpds_wasm_open(avcc, size, codec_string, width, height) != 0)
        return -1;
    try {
        codec = mpds::test::make_browser_webcodecs_decoder(true);
        codec->configure(*decoder_parameters);
        return 0;
    } catch (const std::exception& e) {
        codec.reset();
        return fail("open typed Image", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_open_av1(const std::uint8_t* av1c, int size,
                                            const char* codec_string, int width, int height) {
    try {
        if (!av1c || size < 4 || av1c[0] != 0x81 || !codec_string || !*codec_string || width < 1 ||
            height < 1)
            throw std::invalid_argument("invalid AV1 decoder description");
        mpds::av::VideoDecoderConfig params{codec_string,
                                            {av1c, av1c + size},
                                            static_cast<std::uint32_t>(width),
                                            static_cast<std::uint32_t>(height)};
        codec = mpds::test::make_browser_webcodecs_decoder(true);
        codec->configure(params);
        expected_width = static_cast<std::uint32_t>(width);
        expected_height = static_cast<std::uint32_t>(height);
        decoder_parameters = params;
        decoded_pts.clear();
        decoded_seen.clear();
        expected_frames.clear();
        total_resets = 0;
        allowed_mae = 15;
        return 0;
    } catch (const std::exception& e) {
        codec.reset();
        return fail("open AV1", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_open_hevc(const std::uint8_t* hvcc, int size,
                                             const char* codec_string, int width, int height) {
    try {
        if (!hvcc || size < 23 || hvcc[0] != 1 || !codec_string || !*codec_string || width < 1 ||
            height < 1)
            throw std::invalid_argument("invalid HEVC decoder description");
        mpds::av::VideoDecoderConfig params{codec_string,
                                            {hvcc, hvcc + size},
                                            static_cast<std::uint32_t>(width),
                                            static_cast<std::uint32_t>(height)};
        codec = mpds::test::make_browser_webcodecs_decoder(true);
        codec->configure(params);
        expected_width = static_cast<std::uint32_t>(width);
        expected_height = static_cast<std::uint32_t>(height);
        decoder_parameters = params;
        decoded_pts.clear();
        decoded_seen.clear();
        expected_frames.clear();
        total_resets = 0;
        allowed_mae = 15;
        return 0;
    } catch (const std::exception& e) {
        codec.reset();
        return fail("open HEVC", e);
    }
}

// Use the same GPAC sample-description helper as MP4Container::video_config().
EMSCRIPTEN_KEEPALIVE const char* mpds_wasm_mp4_codec_string(const std::uint8_t* data, int size) {
    static std::string result;
    try {
        if (!data || size <= 0)
            throw std::invalid_argument("invalid MP4 for codec-string lookup");
        auto file = std::make_shared<mpds::utils::MemoryFile>();
        file->write_at(0, std::span<const std::uint8_t>(data, static_cast<std::size_t>(size)));
        mpds::av::MP4Container container(file);
        result = container.video_config(0).codec_id;
        return result.c_str();
    } catch (const std::exception& e) {
        fail("MP4 codec string", e);
        return nullptr;
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_submit(const std::uint8_t* data, int size, int pts_us, int key) {
    try {
        if (!codec || !data || size <= 0)
            throw std::logic_error("invalid browser decoder packet");
        codec->submit(mpds::test::MediaBuffer{{data, data + size},
                                              mpds::utils::Fraction(pts_us, 1'000'000),
                                              std::nullopt,
                                              std::nullopt,
                                              key != 0});
        return 0;
    } catch (const std::exception& e) {
        return fail("submit", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_finish() {
    try {
        if (!codec)
            throw std::logic_error("decoder not started");
        codec->finish();
        return 0;
    } catch (const std::exception& e) {
        return fail("finish", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_drain() {
    try {
        if (!codec)
            throw std::logic_error("decoder not started");
        while (auto frame = codec->drain()) {
            auto pixels = frame->image ? mpds::test::image_bytes(frame->image) : frame->data;
            if (frame->image) {
                if (frame->image->width() != expected_width ||
                    frame->image->height() != expected_height ||
                    frame->image->pixel_format() != mpds::PixelFormat::RGB || !frame->data.empty())
                    throw std::runtime_error("typed decoded output is not an RGB Image");
            }
            if (pixels.size() != static_cast<std::size_t>(expected_width) * expected_height * 3)
                throw std::runtime_error("unexpected decoded RGB buffer size");
            const auto pts = pts_microseconds(frame->pts);
            if (!decoded_seen.insert(pts).second)
                throw std::runtime_error("duplicate decoded picture PTS");
            if (auto it = expected_frames.find(pts); it != expected_frames.end()) {
                const auto count = static_cast<std::size_t>(expected_width) * expected_height;
                if (it->second.size() != expected_i420_bytes())
                    throw std::runtime_error("independent YUV reference has wrong dimensions");
                std::uint64_t error = 0;
                for (std::size_t i = 0; i < count; ++i) {
                    const auto* rgb = pixels.data() + 3 * i;
                    const int full_luma = (54 * rgb[0] + 183 * rgb[1] + 19 * rgb[2] + 128) >> 8;
                    const int limited_luma = 16 + (219 * full_luma + 127) / 255;
                    error += std::abs(limited_luma - static_cast<int>(it->second[i]));
                }
                if (error > static_cast<std::uint64_t>(allowed_mae + 5) * count)
                    throw std::runtime_error("decoded RGB luminance differs from independent reference");
            }
            decoded_pts.push_back(pts);
        }
        return static_cast<int>(decoded_pts.size());
    } catch (const std::exception& e) {
        return fail("drain", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_pts(int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= decoded_pts.size())
        return -1;
    return static_cast<int>(decoded_pts[index]);
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_drained() {
    try {
        return codec && codec->drained() ? 1 : 0;
    } catch (const std::exception& e) {
        return fail("drained", e);
    }
}

EMSCRIPTEN_KEEPALIVE void mpds_wasm_close() {
    codec.reset();
    decoded_pts.clear();
    expected_frames.clear();
    decoded_seen.clear();
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_expect(const std::uint8_t* data, int size, int pts_us) {
    try {
        if (!data || size < 0 || static_cast<std::size_t>(size) != expected_i420_bytes())
            throw std::invalid_argument("expected frame has incorrect I420 size");
        if (!expected_frames.emplace(pts_us, mpds::av::Bytes(data, data + size)).second)
            throw std::invalid_argument("duplicate expected frame PTS");
        return 0;
    } catch (const std::exception& e) {
        return fail("expect", e);
    }
}

EMSCRIPTEN_KEEPALIVE void mpds_wasm_set_mae_tolerance(int tolerance) {
    allowed_mae = tolerance;
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_reset_decoder() {
    try {
        if (!codec || !decoder_parameters)
            throw std::logic_error("decoder not configured");
        codec->reset();
        codec->configure(*decoder_parameters);
        decoded_pts.clear();
        decoded_seen.clear();
        ++total_resets;
        return 0;
    } catch (const std::exception& e) {
        return fail("reset", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_reconfigure(const std::uint8_t* avcc, int size,
                                               const char* codec_string, int width, int height) {
    try {
        if (!codec || !avcc || size < 7 || !codec_string || !*codec_string || width <= 0 ||
            height <= 0)
            throw std::invalid_argument("invalid decoder reconfiguration");
        const mpds::av::VideoDecoderConfig updated{codec_string,
                                                   {avcc, avcc + size},
                                                   static_cast<std::uint32_t>(width),
                                                   static_cast<std::uint32_t>(height)};
        if (decoder_parameters && updated.codec_privdata == decoder_parameters->codec_privdata)
            throw std::runtime_error("test reconfiguration did not change codec parameters");
        codec->reset();
        codec->configure(updated);
        decoder_parameters = updated;
        expected_width = static_cast<std::uint32_t>(width);
        expected_height = static_cast<std::uint32_t>(height);
        decoded_pts.clear();
        decoded_seen.clear();
        expected_frames.clear();
        ++total_resets;
        return 0;
    } catch (const std::exception& e) {
        return fail("reconfigure", e);
    }
}

// The malformed sample reaches the queued browser transport. Poll the error
// callback before reconstructing the codec; never assume synchronous failure.
EMSCRIPTEN_KEEPALIVE int mpds_wasm_submit_malformed_avc() {
    try {
        if (!codec || !decoder_parameters ||
            !(decoder_parameters->codec_id.starts_with("avc1.") ||
              decoder_parameters->codec_id.starts_with("avc3.")))
            throw std::logic_error("malformed AVC test requires configured H.264 decoder");
        codec->submit(
            {{0, 0, 0, 50, 0x65}, mpds::utils::Fraction(97, 25), std::nullopt, std::nullopt, true});
        return 0;
    } catch (const std::exception& e) {
        return fail("malformed AVC", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_check_failed() {
    try {
        if (!codec)
            throw std::logic_error("no decoder");
        (void)codec->drain();
        return 0;
    } catch (const std::exception& e) {
        // Verify the failure came from the actual WebCodecs transport, not
        // from an unrelated fixture error or a particular exception wording.
        return std::string(e.what()).find("WebCodecs") != std::string::npos
                   ? 1
                   : fail("unexpected decoder failure", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_verify_decoder(int count, int resets) {
    try {
        if (!codec || !codec->drained() || static_cast<int>(decoded_seen.size()) != count ||
            static_cast<int>(expected_frames.size()) != count || total_resets != resets)
            throw std::runtime_error("frame loss, stale output or wrong reset count");
        for (const auto& [timestamp, _] : expected_frames)
            if (!decoded_seen.contains(timestamp))
                throw std::runtime_error("missing expected picture");
        return 0;
    } catch (const std::exception& e) {
        return fail("verify decoder", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_open(int width, int height, int bitrate, int fps) {
    try {
        encoder = mpds::test::make_browser_webcodecs_encoder(
            {static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
             static_cast<std::uint32_t>(bitrate), static_cast<std::uint32_t>(fps), 30});
        encoded_packets.clear();
        encoded_parameters.reset();
        encoded_seen.clear();
        encoder_input_count = 0;
        last_encoded_dts.reset();
        return 0;
    } catch (const std::exception& e) {
        encoder.reset();
        return fail("encoder open", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_submit(const std::uint8_t* data, int size, int pts_us,
                                                  int key) {
    try {
        if (!encoder || !data || size <= 0)
            throw std::logic_error("encoder not initialized");
        encoder->submit(mpds::test::MediaBuffer{{data, data + size},
                                                mpds::utils::Fraction(pts_us, 1'000'000),
                                                std::nullopt,
                                                std::nullopt,
                                                key != 0});
        ++encoder_input_count;
        return 0;
    } catch (const std::exception& e) {
        return fail("encoder submit", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_submit_image(const std::uint8_t* data, int size,
                                                        int pts_us, int key) {
    try {
        if (!encoder || !data || size != 64 * 64 * 3 / 2)
            throw std::invalid_argument("typed encoder fixture requires 64x64 input reference");
        mpds::test::MediaBuffer input;
        input.image = mpds::test::image_from_luma(64, 64, mpds::av::Bytes(data, data + size));
        input.pts = mpds::utils::Fraction(pts_us, 1'000'000);
        input.keyframe = key != 0;
        encoder->submit(std::move(input));
        ++encoder_input_count;
        return 0;
    } catch (const std::exception& e) {
        return fail("encoder submit typed Image", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_finish() {
    try {
        if (!encoder)
            throw std::logic_error("encoder not initialized");
        encoder->finish();
        return 0;
    } catch (const std::exception& e) {
        return fail("encoder finish", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_drain() {
    // Output may span more than one encoder configuration.
    try {
        if (!encoder)
            throw std::logic_error("encoder not initialized");
        while (auto packet = encoder->drain()) {
            if (!packet->dts)
                throw std::runtime_error("missing encoder DTS");
            const auto timestamp = pts_microseconds(packet->pts);
            if (!encoded_seen.insert(timestamp).second)
                throw std::runtime_error("duplicate encoder output PTS");
            if (last_encoded_dts && *packet->dts <= *last_encoded_dts)
                throw std::runtime_error("encoder DTS is not increasing in decode order");
            last_encoded_dts = *packet->dts;
            encoded_packets.push_back(std::move(*packet));
        }
        if (encoder->decoder_config_updates() != 0)
            encoded_parameters = encoder->output_config();
        return static_cast<int>(encoded_packets.size());
    } catch (const std::exception& e) {
        return fail("encoder drain", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_reconfigure(int bitrate) {
    try {
        if (!encoder || bitrate <= 0)
            throw std::logic_error("encoder reconfiguration requires an active encoder");
        encoder->reconfigure_encoder(
            {"avc1.4d001f", 64, 64, static_cast<std::uint64_t>(bitrate), 25.0});
        return 0;
    } catch (const std::exception& e) {
        return fail("encoder reconfigure", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_config_updates() {
    return encoder ? static_cast<int>(encoder->decoder_config_updates()) : -1;
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_drained() {
    try {
        if (!encoder || !encoder->drained())
            return 0;
        if (encoded_packets.size() != encoder_input_count ||
            encoded_seen.size() != encoder_input_count)
            throw std::runtime_error("encoder output lost or duplicated frames");
        return 1;
    } catch (const std::exception& e) {
        return fail("encoder drained", e);
    }
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_avcc_size() {
    return encoded_parameters ? static_cast<int>(encoded_parameters->codec_privdata.size()) : 0;
}

EMSCRIPTEN_KEEPALIVE const char* mpds_wasm_encoder_codec_string() {
    return encoded_parameters ? encoded_parameters->codec_id.c_str() : nullptr;
}

EMSCRIPTEN_KEEPALIVE const std::uint8_t* mpds_wasm_encoder_avcc_ptr() {
    return encoded_parameters ? encoded_parameters->codec_privdata.data() : nullptr;
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_packet_size(int index) {
    return index >= 0 && static_cast<std::size_t>(index) < encoded_packets.size()
               ? static_cast<int>(encoded_packets[index].data.size())
               : -1;
}

EMSCRIPTEN_KEEPALIVE const std::uint8_t* mpds_wasm_encoder_packet_ptr(int index) {
    return index >= 0 && static_cast<std::size_t>(index) < encoded_packets.size()
               ? encoded_packets[index].data.data()
               : nullptr;
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_packet_pts(int index) {
    return index >= 0 && static_cast<std::size_t>(index) < encoded_packets.size()
               ? static_cast<int>(pts_microseconds(encoded_packets[index].pts))
               : -1;
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_packet_dts(int index) {
    return index >= 0 && static_cast<std::size_t>(index) < encoded_packets.size() &&
                   encoded_packets[index].dts
               ? static_cast<int>(pts_microseconds(*encoded_packets[index].dts))
               : -1;
}

EMSCRIPTEN_KEEPALIVE int mpds_wasm_encoder_packet_key(int index) {
    return index >= 0 && static_cast<std::size_t>(index) < encoded_packets.size()
               ? encoded_packets[index].keyframe
               : -1;
}

EMSCRIPTEN_KEEPALIVE void mpds_wasm_encoder_close() {
    encoder.reset();
    encoded_packets.clear();
    encoded_parameters.reset();
    encoded_seen.clear();
    last_encoded_dts.reset();
}

} // extern "C"
