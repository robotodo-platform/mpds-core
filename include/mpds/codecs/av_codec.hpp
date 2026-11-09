#pragma once

#include "mpds/codecs/codec.hpp"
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
using codecs::CodecState;
using codecs::VideoConfig;
using codecs::VideoSample;

struct VideoFrame {
    std::shared_ptr<const Image> image;
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
};

// An encoder may provide configuration before its first packet, or with the
// first packet that needs a changed configuration. Apply config before packet.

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

} // namespace mpds::av
