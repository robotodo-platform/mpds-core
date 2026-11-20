// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/container/common.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/utils/task.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>

namespace mpds::codecs {

// Shared codec configuration and frame/sample contracts.
enum class CodecState { Unconfigured, Configured, Closed };

struct VideoConfig {
    std::string codec_id{};
    Bytes codec_privdata{};
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    ImageFormat input_format = ImageFormat::RGB24;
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
using EncodedDataSample = ::mpds::EncodedSample<DataConfig>;

struct VideoFrame {
    std::shared_ptr<const Image> image;
    // Presentation timing; duration is optional and independent of framerate.
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
};

struct DataSample {
    Value value;
    // Presentation timing; duration is optional.
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
};

// Backend-independent encoder and decoder contracts.
class VideoEncoder;
class VideoDecoder;

class DataEncoder;
class DataDecoder;
using Encoder = std::variant<std::unique_ptr<VideoEncoder>, std::unique_ptr<DataEncoder>>;
using Decoder = std::variant<std::unique_ptr<VideoDecoder>, std::unique_ptr<DataDecoder>>;

// An encoder may provide configuration before its first packet, or with the
// first packet that needs a changed configuration. Apply config before packet.

// Each backend owns its dispatch context; factories construct unconfigured codecs.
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
    // Suspend until backend activity (queued input dispatch, output, flush or
    // error); never busy-poll. A wakeup does not guarantee a complete frame.
    virtual utils::Task<void> wait_for_output() = 0;
    // Completes after preceding inputs and all their outputs are queued.
    virtual utils::Task<void> flush() = 0;
    // Abort queued work and pending operations; return to Unconfigured.
    // Closed codecs cannot be reset.
    virtual void reset() = 0;
    // Final and idempotent. Cancel pending work and discard queued output.
    virtual void close() noexcept = 0;

    // Native seek optimization: decode references normally but discard earlier
    // output before mapping/copying pixels. nullopt restores all output.
    virtual void set_output_timestamp_threshold(std::optional<utils::Fraction> timestamp) = 0;
    virtual void set_output_format(ImageFormat format) = 0;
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
    virtual void configure(VideoConfig config) = 0;
    // Request a keyframe for this input; backend GOP policy still applies.
    virtual void encode(VideoFrame frame, bool key_frame = false) = 0;
    virtual std::optional<VideoSample> try_receive() = 0;
    virtual utils::Task<void> wait_for_output() = 0;
    // Completes after all preceding encoded video samples are queued.
    // The encoder remains configured and can accept further frames.
    virtual utils::Task<void> flush() = 0;
    virtual void reset() = 0;
    virtual void close() noexcept = 0;
};

// Requested encoder identity; the encoder reports its actual decoder
// configuration through EncodedDataSample, just like a video encoder.
// Same submit/receive, configuration, and lifecycle roles as the video
// interfaces. Synchronous codecs can produce output immediately; no pipeline,
// worker, or queue implementation is required by this contract.
class DataEncoder {
  public:
    virtual ~DataEncoder() = default;
    virtual CodecState state() const noexcept = 0;
    virtual void configure() = 0;
    virtual void encode(DataSample frame) = 0;
    virtual std::optional<EncodedDataSample> try_receive() = 0;
    virtual utils::Task<void> flush() = 0;
    virtual void reset() = 0;
    virtual void close() noexcept = 0;
};

class DataDecoder {
  public:
    virtual ~DataDecoder() = default;
    virtual CodecState state() const noexcept = 0;
    virtual void decode(EncodedDataSample sample) = 0;
    virtual std::optional<DataSample> try_receive() = 0;
    virtual utils::Task<void> flush() = 0;
    virtual void reset() = 0;
    virtual void close() noexcept = 0;
};

} // namespace mpds::codecs
