#pragma once

#include "../../utils/async_event.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "pipeline.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <type_traits>

namespace mpds::av::gstreamer_detail {

struct EncoderInput {
    VideoFrame frame;
    VideoEncoderEncodeOptions options;
};

// Concrete GStreamer session. The public VideoEncoder/VideoDecoder contracts
// are implemented by the owning GStreamer codec, not by another transport API.
template <bool Encoding> class Backend final {
    using Input = std::conditional_t<Encoding, EncoderInput, Packet>;
    using Output = std::conditional_t<Encoding, Packet, VideoFrame>;

  public:
    explicit Backend(detail::GStreamerPipeline config, std::string encoder_codec = {});
    ~Backend();
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    void submit(Input input);
    std::optional<Output> drain();
    std::optional<Output> drain_at_or_after(utils::Fraction min_pts);
    void finish();
    bool drained() const;
    bool rewind();
    std::optional<VideoDecoderConfig> output_config() const;
    void configure_input(const VideoDecoderConfig& source);
    // Decoder-only: let GStreamer clip pre-roll before RGB conversion.
    void set_output_timestamp_threshold(std::optional<utils::Fraction> timestamp);

    std::uint64_t activity_version() const {
        return activity_->version();
    }

    utils::Task<void> wait_for_activity(std::uint64_t observed, const utils::Schedule& schedule) {
        co_await activity_->wait(observed, schedule);
    }

    void wake() {
        activity_->signal();
    }

    void notify_activity() {
        activity_->signal();
    }

  private:
    std::optional<Output> drain_filtered(std::optional<utils::Fraction> min_pts);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::shared_ptr<utils::AsyncEvent> activity_ = std::make_shared<utils::AsyncEvent>();
};

using DecoderBackend = Backend<false>;
using EncoderBackend = Backend<true>;

std::unique_ptr<VideoDecoder>
make_decoder(utils::Schedule schedule,
             std::function<std::unique_ptr<DecoderBackend>(const VideoDecoderConfig&, PixelFormat)> factory);
std::unique_ptr<VideoEncoder>
make_encoder(utils::Schedule schedule,
             std::function<std::unique_ptr<EncoderBackend>(const VideoEncoderConfig&)> factory);

} // namespace mpds::av::gstreamer_detail
