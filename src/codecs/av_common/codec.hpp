#pragma once

#include "../../utils/async_event.hpp"

#include "mpds/codecs/av_codec.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>

namespace mpds::av::detail {

// Encoder frame options must travel with the frame through the async queue.
struct EncoderInput {
    VideoFrame frame;
    VideoEncoderEncodeOptions options;
};

// Persistent typed codec session, zero-or-more outputs per input.
// Reordering, delayed output, keyframe decisions and codec-specific
// timestamps are backend responsibilities, not Dataset or muxer policy.
// A failed transport is discarded; public errors close its owning codec.
template <class Input, class Output>
class CodecTransport {
  public:
    virtual ~CodecTransport() = default;
    virtual void submit(Input input) = 0;
    virtual std::optional<Output> drain() = 0;

    // Discard decoded pictures earlier than min_pts while preserving later
    // pictures and normal codec state. Backends may avoid materializing
    // payloads for discarded frames. This is not a seek or decoder reset.
    // Default implementation preserves semantics for custom codecs.
    virtual std::optional<Output> drain_at_or_after(utils::Fraction min_pts) {
        while (auto output = drain()) {
            if (output->timestamp >= min_pts)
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

    // Configure the decoder using the same config as the typed codec API.
    // Bitstream representation follows the codec-specific WebCodecs rules.
    virtual void configure_input(const VideoDecoderConfig& source) = 0;

    // Available once an encoder has negotiated its output format/configuration.
    // For decoders, this may remain empty.
    virtual std::optional<VideoDecoderConfig> output_parameters() const {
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

using DecoderTransport = CodecTransport<EncodedVideoChunk, VideoFrame>;
using EncoderTransport = CodecTransport<EncoderInput, EncodedVideoChunk>;
using TransportFactory = std::function<std::unique_ptr<DecoderTransport>()>;
using EncoderTransportFactory =
    std::function<std::unique_ptr<EncoderTransport>(const VideoEncoderConfig&)>;

std::unique_ptr<VideoDecoder> make_video_decoder(VideoDecoderInit init, TransportFactory factory);
std::unique_ptr<VideoEncoder> make_video_encoder(VideoEncoderInit init,
                                                 EncoderTransportFactory factory);

} // namespace mpds::av::detail
