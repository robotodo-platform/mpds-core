#pragma once

#include "mpds/datatypes/image.hpp"
#include "mpds/utils/fraction.hpp"
#include "mpds/utils/task.hpp"
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mpds::av {
using Bytes = std::vector<std::uint8_t>;

// Rational seconds, including signed presentation timestamps. Microsecond
// quantization belongs only to the browser transport, never the public API.
enum class CodecState { Unconfigured, Configured, Closed };
enum class EncodedVideoChunkType { Key, Delta };

struct EncodedVideoChunk {
    Bytes data;
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
    EncodedVideoChunkType type = EncodedVideoChunkType::Key;
    // Native/container extension: WebCodecs itself does not expose DTS.
    std::optional<utils::Fraction> decode_timestamp;
};

// Backend-owned frame. Pixel access is explicit and may map/copy native storage.
// A decoded GStreamer frame can retain its GstSample without mapping its planes.
class VideoFrame {
  public:
    VideoFrame(Image image, utils::Fraction timestamp,
               std::optional<utils::Fraction> duration = std::nullopt)
        : timestamp(timestamp), duration(duration), image_(std::move(image)) {}

    VideoFrame(std::function<Image()> materialize, std::uint32_t width, std::uint32_t height,
               utils::Fraction timestamp, std::optional<utils::Fraction> duration = std::nullopt)
        : timestamp(timestamp), duration(duration), materialize_(std::move(materialize)),
          width_(width), height_(height) {
        if (!materialize_ || !width || !height)
            throw std::invalid_argument("invalid native video frame");
    }

    const Image& image() const {
        if (!image_)
            image_.emplace(materialize_());
        return *image_;
    }

    Image into_image() && {
        if (image_)
            return std::move(*image_);
        return materialize_();
    }

    std::uint32_t width() const {
        return image_ ? image_->width() : width_;
    }

    std::uint32_t height() const {
        return image_ ? image_->height() : height_;
    }

    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;

  private:
    mutable std::optional<Image> image_;
    std::function<Image()> materialize_;
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
};

struct VideoDecoderConfig {
    std::string codec; // RFC 6381 / WebCodecs codec string
    Bytes description; // avcC, hvcC, av1C, etc., when required by the codec
    std::uint32_t coded_width = 0;
    std::uint32_t coded_height = 0;
    bool operator==(const VideoDecoderConfig&) const = default;
};

struct VideoEncoderConfig {
    std::string codec;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::optional<std::uint64_t> bitrate;
    std::optional<double> framerate;
};

struct VideoEncoderEncodeOptions {
    bool key_frame = false;
};

struct EncodedVideoChunkMetadata {
    std::optional<VideoDecoderConfig> decoder_config;
};

struct EncodedVideoChunkOutput {
    EncodedVideoChunk chunk;
    EncodedVideoChunkMetadata metadata;
};

// The caller owns a serial dispatcher and keeps it alive through close.
// Output is retrieved asynchronously rather than delivered via callbacks.
struct VideoDecoderInit {
    utils::Schedule schedule;
};

struct VideoEncoderInit {
    utils::Schedule schedule;
};

class VideoDecoder {
  public:
    virtual ~VideoDecoder() = default;
    virtual CodecState state() const noexcept = 0;
    virtual std::size_t decode_queue_size() const noexcept = 0;
    virtual void configure(VideoDecoderConfig config) = 0;
    virtual void decode(EncodedVideoChunk chunk) = 0;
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
};

class VideoEncoder {
  public:
    virtual ~VideoEncoder() = default;
    virtual CodecState state() const noexcept = 0;
    virtual std::size_t encode_queue_size() const noexcept = 0;
    virtual void configure(VideoEncoderConfig config) = 0;
    virtual void encode(VideoFrame frame, VideoEncoderEncodeOptions options = {}) = 0;
    virtual std::optional<EncodedVideoChunkOutput> try_receive() = 0;
    virtual utils::Task<void> wait_for_output() = 0;
    // Completes after all preceding encoded chunks and metadata are queued.
    // The encoder remains configured and can accept further frames.
    virtual utils::Task<void> flush() = 0;
    virtual void reset() = 0;
    virtual void close() noexcept = 0;
};

} // namespace mpds::av
