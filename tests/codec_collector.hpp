#pragma once

// Fixture-only collection of the public typed codec callbacks. This preserves
// existing reference assertions without installing a polling codec API.
#include "../src/utils/async_event.hpp"
#include "mpds/codecs/gstreamer.hpp"
#include "mpds/codecs/utils.hpp"
#include "mpds/codecs/webcodecs.hpp"
#include <deque>
#include <mutex>
#include <utility>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#else
#include "test_executor.hpp"
#endif

namespace mpds::test {
struct MediaBuffer {
    av::Bytes data;
    utils::Fraction pts;
    std::optional<utils::Fraction> dts;
    std::optional<utils::Fraction> duration;
    bool keyframe = true;
    std::optional<Image> image;
};

using DecoderFactory = std::function<std::unique_ptr<av::VideoDecoder>(av::VideoDecoderInit)>;
using EncoderFactory = std::function<std::unique_ptr<av::VideoEncoder>(av::VideoEncoderInit)>;

inline utils::Schedule codec_schedule() {
#ifdef __EMSCRIPTEN__
    return [](std::function<void()> callback) {
        auto* deferred = new std::function<void()>(std::move(callback));
        emscripten_async_call(
            [](void* data) {
                std::unique_ptr<std::function<void()>> callback(
                    static_cast<std::function<void()>*>(data));
                (*callback)();
            },
            deferred, 0);
    };
#else
    return test_schedule();
#endif
}

struct Pipeline : av::GStreamerPipeline {
    bool image_output = false;
    Pipeline() = default;

    Pipeline(av::GStreamerPipeline pipeline) : av::GStreamerPipeline(std::move(pipeline)) {}

    Pipeline(av::GStreamerCaps input, std::vector<av::GStreamerElement> elements,
             std::optional<av::GStreamerCaps> output = {},
             av::GStreamerInputMode mode = av::GStreamerInputMode::Queued,
             std::shared_ptr<av::GStreamerCudaContext> cuda = {})
        : av::GStreamerPipeline{std::move(input), std::move(elements), std::move(output), mode,
                                std::move(cuda)} {}
};

class CodecCollector {
    struct State {
        std::mutex mutex;
        std::deque<MediaBuffer> outputs;
        std::optional<av::CodecParameters> parameters;
        std::optional<av::VideoDecoderConfig> configuration;
        std::exception_ptr error;
        bool flushed = false;
        std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    };

  public:
    CodecCollector(DecoderFactory factory, bool images = false)
        : decoder_factory_(std::move(factory)), images_(images) {
        initialize();
    }

    CodecCollector(EncoderFactory factory, av::VideoEncoderConfig config,
                   PixelFormat input_format = PixelFormat::YUV420P)
        : encoder_factory_(std::move(factory)), config_(std::move(config)),
          input_format_(input_format) {
        initialize();
    }

    ~CodecCollector() {
        close();
    }

    void submit(MediaBuffer input) {
        check();
        if (decoder_) {
            decoder_->decode(
                {std::move(input.data), input.pts, input.duration,
                 input.keyframe ? av::EncodedVideoChunkType::Key : av::EncodedVideoChunkType::Delta,
                 input.dts});
        } else {
            ensure_encoder();
            auto image =
                input.image ? std::move(*input.image) : image_from_bytes(std::move(input.data));
            // The original fixture packet flag described encoded input, not a raw-frame request.
            encoder_->encode({std::move(image), input.pts, input.duration});
        }
    }

    Image image_from_bytes(av::Bytes pixels) const {
        if (input_format_ != PixelFormat::NV12)
            return av::image_from_i420(config_.width, config_.height, std::move(pixels));
        const auto w = static_cast<std::size_t>(config_.width);
        const auto h = static_cast<std::size_t>(config_.height);
        const auto cw = (w + 1) / 2, ch = (h + 1) / 2;
        if (pixels.size() != w * h + 2 * cw * ch)
            throw std::invalid_argument("invalid packed NV12 test frame size");
        auto storage = Buffer::from_vector(std::move(pixels));
        std::vector<Tensor> planes;
        planes.emplace_back(storage, "|u1", std::vector<std::size_t>{h, w});
        planes.emplace_back(storage, "|u1", std::vector<std::size_t>{ch, cw, 2},
                            std::vector<std::ptrdiff_t>{static_cast<std::ptrdiff_t>(2 * cw), 2, 1},
                            w * h);
        return Image(config_.width, config_.height, PixelFormat::NV12, std::move(planes));
    }

    std::optional<MediaBuffer> drain() {
        check();
        std::lock_guard lock(state_->mutex);
        if (state_->outputs.empty())
            return {};
        auto result = std::move(state_->outputs.front());
        state_->outputs.pop_front();
        return result;
    }

    std::optional<MediaBuffer> drain_at_or_after(utils::Fraction timestamp) {
        if (decoder_)
            decoder_->set_output_timestamp_threshold(timestamp);
        while (auto output = drain())
            if (output->pts >= timestamp)
                return output;
        return {};
    }

    void finish() {
        check();
        if (flush_)
            return;
        if (!decoder_)
            ensure_encoder();
        auto task = decoder_ ? decoder_->flush() : encoder_->flush();
        flush_ = std::make_unique<utils::Task<void>>(observe(std::move(task), state_));
        flush_->start();
    }

    bool drained() const {
        check();
        std::lock_guard lock(state_->mutex);
        return state_->flushed && state_->outputs.empty();
    }

    void reset() {
        close();
        initialize();
        if (decoder_ && input_)
            decoder_->configure(*input_);
    }

    av::CodecParameters configure_input(const av::CodecParameters& config) {
        configure(av::decoder_config(config));
        return config;
    }

    void configure(av::VideoDecoderConfig config) {
        input_ = config;
        decoder_->configure(std::move(config));
    }

    av::VideoDecoderConfig output_config() const {
        check();
        std::lock_guard lock(state_->mutex);
        if (!state_->configuration)
            throw std::logic_error("encoder configuration unavailable");
        return *state_->configuration;
    }

    std::optional<av::CodecParameters> output_parameters() const {
        check();
        std::lock_guard lock(state_->mutex);
        return state_->parameters;
    }

    std::uint64_t activity_version() const {
        return state_->changed->version();
    }

    utils::Task<void> wait_for_activity(std::uint64_t observed, const utils::Schedule& executor) {
        co_await state_->changed->wait(observed, executor);
    }

    std::unique_ptr<av::VideoDecoder> decoder(av::VideoDecoderInit init) {
        if (!decoder_factory_)
            throw std::logic_error("fixture has no decoder factory");
        close();
        return decoder_factory_(std::move(init));
    }

    std::unique_ptr<av::VideoEncoder> encoder(av::VideoEncoderInit init) {
        if (!encoder_factory_)
            throw std::logic_error("fixture has no encoder factory");
        close();
        auto codec = encoder_factory_(std::move(init));
        codec->configure(config_);
        return codec;
    }

    const av::VideoEncoderConfig& config() const {
        return config_;
    }

  private:
    static utils::Task<void> observe(utils::Task<void> flush, std::shared_ptr<State> state) {
        try {
            co_await flush;
        } catch (...) {
            std::lock_guard lock(state->mutex);
            state->error = std::current_exception();
        }
        {
            std::lock_guard lock(state->mutex);
            state->flushed = true;
        }
        state->changed->signal();
    }

    void check() const {
        std::exception_ptr error;
        {
            std::lock_guard lock(state_->mutex);
            error = state_->error;
        }
        if (error) {
            try {
                std::rethrow_exception(error);
            } catch (const std::exception& failure) {
                throw std::runtime_error(std::string("codec failed: ") + failure.what());
            }
        }
    }

    void close() {
        flush_.reset();
        if (decoder_)
            decoder_->close();
        if (encoder_)
            encoder_->close();
        decoder_.reset();
        encoder_.reset();
    }

    void initialize() {
        state_ = std::make_shared<State>();
        std::weak_ptr<State> weak = state_;
        auto error = [weak](std::exception_ptr error) {
            if (auto state = weak.lock()) {
                {
                    std::lock_guard lock(state->mutex);
                    state->error = error;
                }
                state->changed->signal();
            }
        };
        if (decoder_factory_) {
            decoder_ = decoder_factory_({codec_schedule(),
                                         [weak, images = images_](av::VideoFrame frame) {
                                             if (auto state = weak.lock()) {
                                                 MediaBuffer output{
                                                     {}, frame.timestamp, {}, frame.duration};
                                                 if (images)
                                                     output.image = std::move(frame).into_image();
                                                 else
                                                     output.data = av::pack_i420(frame.image());
                                                 {
                                                     std::lock_guard lock(state->mutex);
                                                     state->outputs.push_back(std::move(output));
                                                 }
                                                 state->changed->signal();
                                             }
                                         },
                                         error});
        }
    }

    void ensure_encoder() {
        if (encoder_)
            return;
        std::weak_ptr<State> weak = state_;
        auto error = [weak](std::exception_ptr error) {
            if (auto state = weak.lock()) {
                {
                    std::lock_guard lock(state->mutex);
                    state->error = error;
                }
                state->changed->signal();
            }
        };
        encoder_ = encoder_factory_(
            {codec_schedule(),
             [weak](av::EncodedVideoChunk chunk, av::EncodedVideoChunkMetadata metadata) {
                 if (auto state = weak.lock()) {
                     {
                         std::lock_guard lock(state->mutex);
                         if (metadata.decoder_config) {
                             state->configuration = metadata.decoder_config;
                             state->parameters = av::codec_parameters(*metadata.decoder_config);
                         }
                         state->outputs.push_back({std::move(chunk.data), chunk.timestamp,
                                                   chunk.decode_timestamp, chunk.duration,
                                                   chunk.type == av::EncodedVideoChunkType::Key});
                     }
                     state->changed->signal();
                 }
             },
             error});
        encoder_->configure(config_);
    }

    DecoderFactory decoder_factory_;
    EncoderFactory encoder_factory_;
    av::VideoEncoderConfig config_;
    PixelFormat input_format_ = PixelFormat::YUV420P;
    bool images_ = false;
    std::shared_ptr<State> state_;
    std::optional<av::VideoDecoderConfig> input_;
    std::unique_ptr<av::VideoDecoder> decoder_;
    std::unique_ptr<av::VideoEncoder> encoder_;
    std::unique_ptr<utils::Task<void>> flush_;
};

#ifndef __EMSCRIPTEN__
inline std::unique_ptr<CodecCollector> make_gstreamer_codec(Pipeline pipeline) {
    if (pipeline.input_caps.media_type != "video/x-raw") {
        const bool images = pipeline.image_output;
        return std::make_unique<CodecCollector>(
            [pipeline](av::VideoDecoderInit init) {
                return av::make_gstreamer_decoder(pipeline, std::move(init));
            },
            images);
    }
    av::VideoEncoderConfig config{"avc1.4d001f"};
    for (const auto& [key, value] : pipeline.input_caps.integers) {
        if (key == "width")
            config.width = value;
        if (key == "height")
            config.height = value;
    }
    if (pipeline.input_caps.framerate)
        config.framerate =
            double(pipeline.input_caps.framerate->first) / pipeline.input_caps.framerate->second;
    PixelFormat input_format = PixelFormat::YUV420P;
    for (const auto& [key, value] : pipeline.input_caps.strings)
        if (key == "format" && value == "NV12")
            input_format = PixelFormat::NV12;
    return std::make_unique<CodecCollector>(
        [pipeline](av::VideoEncoderInit init) {
            return av::make_gstreamer_encoder(pipeline, std::move(init));
        },
        config, input_format);
}
#else
inline std::unique_ptr<CodecCollector> make_browser_webcodecs_decoder(bool images = false) {
    return std::make_unique<CodecCollector>(
        [](av::VideoDecoderInit init) { return av::make_webcodecs_decoder(std::move(init)); },
        images);
}

struct BrowserH264EncoderConfig {
    std::uint32_t width, height, bitrate = 1'000'000, framerate = 30, keyframe_interval = 30;
};

inline std::unique_ptr<CodecCollector>
make_browser_webcodecs_encoder(BrowserH264EncoderConfig config) {
    return std::make_unique<CodecCollector>(
        [config](av::VideoEncoderInit init) {
            return av::make_webcodecs_encoder(std::move(init), {config.keyframe_interval});
        },
        av::VideoEncoderConfig{"avc1.4d001f", config.width, config.height, config.bitrate,
                               double(config.framerate)});
}
#endif
} // namespace mpds::test
