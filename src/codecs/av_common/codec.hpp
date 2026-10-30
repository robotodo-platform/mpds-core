#pragma once

#include "../../utils/async_event.hpp"

#include "mpds/codecs/bitstream.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>

namespace mpds::av::detail {

// Common transport for frames and access units, independent of container.
// Encoders return access units in the order required for decoding; their
// PTS may be non-monotonic when B-frames are present. DTS, if known or
// soundly inferred by the backend, describes that decode timeline and
// must be monotonic. Decoded pictures generally do not have a DTS.
// No caller-specified B-frame count or reordering policy is required.
struct TransportBuffer {
    Bytes data;
    utils::Fraction pts;
    std::optional<utils::Fraction> dts;
    std::optional<utils::Fraction> duration;
    bool keyframe = true;
    // Set for raw video frames. Image owns its planes/strides/color/device;
    // data remains the encoded-packet (or legacy packed-raw) representation.
    // Encoder configuration belongs to the backend; Image describes this frame.
    // A backend must reject unsupported layouts/devices, never reinterpret
    // arbitrary Image storage as a tightly packed byte stream.
    std::optional<mpds::Image> image = std::nullopt;
    // Native decoded frame; preferred over Image for the typed codec path.
    std::optional<VideoFrame> frame;
};

// Persistent codec session, zero-or-more output buffers per input.
// Reordering, delayed output, keyframe decisions and codec-specific
// timestamps are backend responsibilities, not Dataset or muxer policy.
// A failed transport is discarded; public errors close its owning codec.
class CodecTransport {
  public:
    virtual ~CodecTransport() = default;
    virtual void submit(TransportBuffer input) = 0;
    virtual std::optional<TransportBuffer> drain() = 0;

    // Discard decoded pictures earlier than min_pts while preserving later
    // pictures and normal codec state. Backends may avoid materializing
    // payloads for discarded frames. This is not a seek or decoder reset.
    // Default implementation preserves semantics for custom codecs.
    virtual std::optional<TransportBuffer> drain_at_or_after(utils::Fraction min_pts) {
        while (auto output = drain()) {
            if (output->pts >= min_pts)
                return output;
        }
        return std::nullopt;
    }

    virtual void finish() = 0;
    virtual bool drained() const = 0;

    // Optional in-place reset, including after EOS. A successful reset
    // discards pending output but retains decoder resources. The default
    // keeps backends without reusable sessions on the reconstruction path.
    virtual bool rewind() {
        return false;
    }

    std::uint64_t activity_version() const {
        return activity_->version();
    }

    utils::Task<void> wait_for_activity(std::uint64_t observed, const utils::Schedule& executor) {
        co_await activity_->wait(observed, executor);
    }

    // Wake a private command pump without exposing transport notifications.
    void wake() {
        notify_activity();
    }

    // Configure a decoder from the container's codec description. Return the
    // representation expected by submit(); the bridge adapts encoded samples.
    virtual CodecParameters configure_input(const CodecParameters& source) = 0;

    // Available once an encoder has negotiated its output format/configuration.
    // For decoders, this may remain empty.
    virtual std::optional<CodecParameters> output_parameters() const {
        return std::nullopt;
    }

  protected:
    std::weak_ptr<utils::AsyncEvent> activity_signal() const {
        return activity_;
    }

    void notify_activity() {
        activity_->signal();
    }

  private:
    std::shared_ptr<utils::AsyncEvent> activity_ = std::make_shared<utils::AsyncEvent>();
};

using TransportFactory = std::function<std::unique_ptr<CodecTransport>()>;
using EncoderTransportFactory =
    std::function<std::unique_ptr<CodecTransport>(const VideoEncoderConfig&)>;

std::unique_ptr<VideoDecoder> make_video_decoder(VideoDecoderInit init, TransportFactory factory);
std::unique_ptr<VideoEncoder> make_video_encoder(VideoEncoderInit init,
                                                 EncoderTransportFactory factory);

} // namespace mpds::av::detail
