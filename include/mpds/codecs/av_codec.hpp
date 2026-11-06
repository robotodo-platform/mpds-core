#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/device.hpp"
#include "mpds/utils/fraction.hpp"
#include "mpds/utils/task.hpp"
#include <any>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mpds::av {
using Bytes = std::vector<std::uint8_t>;

// Rational seconds, including signed presentation timestamps. Microsecond
// quantization belongs only to the browser transport, never the public API.
enum class CodecState { Unconfigured, Configured, Closed };
enum class PacketType { Key, Delta };

struct Packet {
    Bytes data;
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
    PacketType type = PacketType::Key;
    // Native/container extension: WebCodecs itself does not expose DTS.
    std::optional<utils::Fraction> decode_timestamp;
};

struct VideoFrame {
    std::shared_ptr<const Image> image;
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
};

struct VideoDecoderConfig {
    std::string codec_id; // RFC 6381 / WebCodecs codec string
    Bytes codec_privdata; // avcC, hvcC, av1C, etc., when required by the codec
    std::uint32_t coded_width = 0;
    std::uint32_t coded_height = 0;
    bool operator==(const VideoDecoderConfig&) const = default;
};

struct VideoEncoderConfig {
    // Nonempty codec_id is a required RFC 6381 identity, not a hint: the backend
    // must reject unsupported requests and fail if negotiated output differs.
    // Empty codec_id delegates the choice to the backend.
    std::string codec_id;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    PixelFormat input_pixel_format = PixelFormat::RGB24;
};

struct VideoEncoderEncodeOptions {
    bool key_frame = false;
};

// An encoder may provide configuration before its first packet, or with the
// first packet that needs a changed configuration. Apply config before packet.
struct VideoSample {
    std::optional<VideoDecoderConfig> config;
    std::optional<Packet> packet;
};

// The caller owns the serial dispatcher used by the backend factories.
// Output is retrieved asynchronously rather than delivered via callbacks.
class VideoDecoder {
  public:
    virtual ~VideoDecoder() = default;
    virtual CodecState state() const noexcept = 0;
    // Pending inputs awaiting backend dispatch; synchronous submission has no
    // dispatch queue and returns zero.
    virtual std::size_t decode_queue_size() const noexcept = 0;
    // A sample's configuration is applied before its packet. A config-only
    // sample starts/reconfigures the decoder without submitting a packet.
    virtual void decode(VideoSample sample) = 0;
    virtual std::optional<VideoFrame> try_receive() = 0;
    // Suspend until output, a flush transition, or an error; never busy-poll.
    virtual utils::Task<void> wait_for_output() = 0;
    // Completes after preceding inputs and all their outputs are queued.
    virtual utils::Task<void> flush() = 0;
    // Abort queued work and pending flushes; return to Unconfigured.
    virtual void reset() = 0;
    // Final and idempotent. Cancel pending work and discard queued output.
    virtual void close() noexcept = 0;

    // Native seek optimization: decode references normally but discard earlier
    // output before mapping/copying pixels. nullopt restores all output.
    virtual void set_output_timestamp_threshold(std::optional<utils::Fraction> timestamp) = 0;
    virtual void set_output_pixel_format(PixelFormat format) = 0;
};

class VideoEncoder {
  public:
    virtual ~VideoEncoder() = default;
    virtual CodecState state() const noexcept = 0;
    virtual std::size_t encode_queue_size() const noexcept = 0;
    // Every specified setting is a requirement, not a best-effort hint.
    // Reject known unsupported settings here; asynchronous negotiation/output
    // failures must propagate via the codec operations. Reconfiguration is
    // ordered with prior frames and does not discard queued output.
    virtual void configure(VideoEncoderConfig config) = 0;
    virtual void encode(VideoFrame frame, VideoEncoderEncodeOptions options = {}) = 0;
    virtual std::optional<VideoSample> try_receive() = 0;
    virtual utils::Task<void> wait_for_output() = 0;
    // Completes after all preceding encoded video samples are queued.
    // The encoder remains configured and can accept further frames.
    virtual utils::Task<void> flush() = 0;
    virtual void reset() = 0;
    virtual void close() noexcept = 0;
};

// Empty selector selects the platform backend's default. A gstreamer:<plugin>
// selector chooses an explicit native plugin. These factories only construct
// backends; codec defaults, validation and negotiation belong to each backend.
std::unique_ptr<VideoEncoder> make_video_encoder(std::string_view selector, std::any options,
                                                 utils::Schedule schedule);
std::unique_ptr<VideoDecoder> make_video_decoder(std::string_view selector, std::any options,
                                                 utils::Schedule schedule);

} // namespace mpds::av
