// SPDX-License-Identifier: Apache-2.0
#pragma once

// Fixture-only collection of the public typed codec outputs.
#include "../../src/codecs/av_gstreamer/pipeline.hpp"
#include "../../src/utils/async_event.hpp"
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/codecs/av_webcodecs.hpp"
#include "test_image.hpp"
#include <deque>
#include <map>
#include <mutex>
#include <utility>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#else
#include "test_executor.hpp"
#endif

namespace mpds::test {
struct MediaBuffer {
    mpds::Bytes data;
    utils::Fraction pts;
    std::optional<utils::Fraction> dts;
    std::optional<utils::Fraction> duration;
    bool keyframe = true;
    std::shared_ptr<const Image> image;
};

using DecoderFactory = std::function<std::unique_ptr<codecs::VideoDecoder>(utils::Schedule)>;
using EncoderFactory =
    std::function<std::unique_ptr<codecs::VideoEncoder>(codecs::VideoConfig, utils::Schedule)>;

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

class Pipeline : public codecs::detail::GStreamerPipeline {
  public:
    bool image_output = false;
    Pipeline() = default;

    Pipeline(codecs::detail::GStreamerPipeline pipeline)
        : codecs::detail::GStreamerPipeline(std::move(pipeline)) {}

    Pipeline(codecs::detail::GStreamerCaps input, std::vector<codecs::detail::GStreamerElement> elements,
             std::optional<codecs::detail::GStreamerCaps> output = {},
             std::shared_ptr<codecs::GStreamerCudaContext> cuda = {})
        : codecs::detail::GStreamerPipeline{.input_caps = std::move(input),
                                        .elements = std::move(elements),
                                        .output_caps = std::move(output),
                                        .cuda_context = std::move(cuda)} {}
};

class CodecCollector {
    struct State {
        std::mutex mutex;
        std::deque<MediaBuffer> outputs;
        std::optional<codecs::VideoConfig> configuration;
        std::size_t config_updates = 0;
        std::exception_ptr error;
        bool flushed = false;
        std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    };

  public:
    CodecCollector(DecoderFactory factory, bool images = false,
                   ImageFormat output_format = ImageFormat::RGB)
        : decoder_factory_(std::move(factory)), images_(images),
          output_format_(output_format) {
        initialize();
    }

    CodecCollector(EncoderFactory factory, codecs::VideoConfig config,
                   ImageFormat input_format = ImageFormat::RGB)
        : encoder_factory_(std::move(factory)), config_(std::move(config)),
          input_format_(input_format) {
        config_.input_format = input_format_;
        initialize();
    }

    ~CodecCollector() {
        close();
    }

    void submit(MediaBuffer input) {
        check();
        if (decoder_) {
            codecs::VideoSample sample;
            if (input_ && (pending_config_ || decoder_->state() == codecs::CodecState::Unconfigured)) {
                sample.config = *input_;
                pending_config_ = false;
            }
            sample.packet =
                mpds::Packet{.data = std::move(input.data),
                           .timestamp = input.pts,
                           .duration = input.duration,
                           .type = input.keyframe ? mpds::PacketType::Key : mpds::PacketType::Delta,
                           .decode_timestamp = input.dts};
            decoder_->decode(std::move(sample));
        } else {
            ensure_encoder();
            auto image =
                input.image ? std::move(input.image) : image_from_bytes(std::move(input.data));
            // The original fixture packet flag described encoded input, not a raw-frame request.
            encoder_->encode({
                .image = std::move(image),
                .timestamp = input.pts,
                .duration = input.duration,
            });
        }
    }

    std::shared_ptr<const Image> image_from_bytes(mpds::Bytes pixels) const {
        const auto size = static_cast<std::size_t>(config_.width) * config_.height;
        if (pixels.size() < size)
            throw std::invalid_argument("invalid video fixture bytes");
        const auto rgb = input_format_ == ImageFormat::RGB;
        mpds::Bytes expanded(size * (rgb ? 3u : 1u));
        for (std::size_t i = 0; i < size; ++i) {
            if (rgb)
                std::fill_n(expanded.data() + 3 * i, 3, pixels[i]);
            else
                expanded[i] = pixels[i];
        }
        return std::make_shared<TensorImage>(config_.width, config_.height, input_format_,
                                             Buffer::from_vector(std::move(expanded)));
    }

    std::optional<MediaBuffer> drain() {
        check();
        collect_outputs();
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
        const_cast<CodecCollector*>(this)->collect_outputs();
        std::lock_guard lock(state_->mutex);
        return state_->flushed && state_->outputs.empty();
    }

    void reset() {
        close();
        initialize();
        if (decoder_ && input_)
            decoder_->decode({.config = *input_, .packet = std::nullopt});
    }

    void configure(codecs::VideoConfig config) {
        input_ = config;
        if (decoder_)
            decoder_->decode({.config = std::move(config), .packet = std::nullopt});
        pending_config_ = false;
    }

    codecs::VideoConfig output_config() const {
        check();
        std::lock_guard lock(state_->mutex);
        if (!state_->configuration)
            throw std::logic_error("encoder configuration unavailable");
        return *state_->configuration;
    }

    void reconfigure_encoder(codecs::VideoConfig config) {
        if (!encoder_)
            ensure_encoder();
        encoder_->configure(config);
        config_ = std::move(config);
    }

    std::size_t decoder_config_updates() const {
        std::lock_guard lock(state_->mutex);
        return state_->config_updates;
    }

    std::uint64_t activity_version() const {
        return state_->changed->version();
    }

    utils::Task<void> wait_for_activity(std::uint64_t observed, const utils::Schedule& executor) {
        if (state_->changed->version() != observed)
            co_return;
        if (decoder_)
            co_await decoder_->wait_for_output();
        else if (encoder_)
            co_await encoder_->wait_for_output();
        else
            co_await state_->changed->wait(observed, executor);
    }

    std::unique_ptr<codecs::VideoDecoder> decoder(utils::Schedule init) {
        if (!decoder_factory_)
            throw std::logic_error("fixture has no decoder factory");
        close();
        return decoder_factory_(std::move(init));
    }

    std::unique_ptr<codecs::VideoEncoder> encoder(utils::Schedule init) {
        if (!encoder_factory_)
            throw std::logic_error("fixture has no encoder factory");
        close();
        auto codec = encoder_factory_(config_, std::move(init));
        codec->configure(config_);
        return codec;
    }

    const codecs::VideoConfig& config() const {
        return config_;
    }

    ImageFormat input_format() const noexcept {
        return input_format_;
    }

    const std::string& dataset_selector() const noexcept {
        return dataset_selector_;
    }

    const std::map<std::string, std::string>& dataset_properties() const noexcept {
        return dataset_properties_;
    }

    void set_dataset_selection(std::string selector,
                               std::map<std::string, std::string> properties = {}) {
        dataset_selector_ = std::move(selector);
        dataset_properties_ = std::move(properties);
    }

  private:
    void collect_outputs() {
        if (decoder_) {
            while (auto frame = decoder_->try_receive()) {
                MediaBuffer output{
                    .pts = frame->timestamp,
                    .duration = frame->duration,
                };
                if (images_)
                    output.image = std::move(frame->image);
                else
                    output.data = image_bytes(frame->image);
                std::lock_guard lock(state_->mutex);
                state_->outputs.push_back(std::move(output));
            }
        } else if (encoder_) {
            while (auto output = encoder_->try_receive()) {
                std::lock_guard lock(state_->mutex);
                if (output->config) {
                    ++state_->config_updates;
                    state_->configuration = output->config;
                }
                if (output->packet) {
                    auto& chunk = *output->packet;
                    state_->outputs.push_back({
                        .data = std::move(chunk.data),
                        .pts = chunk.timestamp,
                        .dts = chunk.decode_timestamp,
                        .duration = chunk.duration,
                        .keyframe = chunk.type == mpds::PacketType::Key,
                    });
                }
            }
        }
    }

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
        if (decoder_factory_) {
            decoder_ = decoder_factory_(codec_schedule());
            decoder_->set_output_format(output_format_);
        }
    }

    void ensure_encoder() {
        if (encoder_)
            return;
        encoder_ = encoder_factory_(config_, codec_schedule());
        encoder_->configure(config_);
    }

    DecoderFactory decoder_factory_;
    EncoderFactory encoder_factory_;
    codecs::VideoConfig config_;
    std::string dataset_selector_;
    std::map<std::string, std::string> dataset_properties_;
    ImageFormat input_format_ = ImageFormat::RGB;
    bool images_ = false;
    ImageFormat output_format_ = ImageFormat::RGB;
    std::shared_ptr<State> state_;
    std::optional<codecs::VideoConfig> input_;
    bool pending_config_ = false;
    std::unique_ptr<codecs::VideoDecoder> decoder_;
    std::unique_ptr<codecs::VideoEncoder> encoder_;
    std::unique_ptr<utils::Task<void>> flush_;
};

#ifndef __EMSCRIPTEN__
inline std::unique_ptr<CodecCollector> make_gstreamer_codec(Pipeline pipeline) {
    if (pipeline.input_caps.media_type != "video/x-raw") {
        const bool images = pipeline.image_output;
        const bool gray = pipeline.output_caps &&
                          std::any_of(pipeline.output_caps->strings.begin(),
                                      pipeline.output_caps->strings.end(), [](const auto& entry) {
                                          const auto& [key, value] = entry;
                                          return key == "format" && value == "GRAY8";
                                      });
        auto codec = std::make_unique<CodecCollector>(
            [pipeline](utils::Schedule init) {
                return codecs::detail::make_gstreamer_decoder(pipeline, std::move(init));
            },
            images, gray ? ImageFormat::L : ImageFormat::RGB);
        for (const auto& element : pipeline.elements)
            if (element.factory.starts_with("avdec_") || element.factory.ends_with("dec") ||
                element.factory == "nvv4l2decoder") {
                codec->set_dataset_selection("gstreamer:" + element.factory, element.properties);
            }
        return codec;
    }
    codecs::VideoConfig config{.codec_id = ""};
    for (const auto& [key, value] : pipeline.input_caps.integers) {
        if (key == "width")
            config.width = value;
        if (key == "height")
            config.height = value;
    }
    ImageFormat input_format = ImageFormat::RGB;
    for (const auto& [key, value] : pipeline.input_caps.strings)
        if (key == "format" && value == "GRAY8")
            input_format = ImageFormat::L;
    auto codec = std::make_unique<CodecCollector>(
        [pipeline](codecs::VideoConfig, utils::Schedule init) {
            return codecs::detail::make_gstreamer_encoder(pipeline, std::move(init));
        },
        config, input_format);
    for (const auto& element : pipeline.elements)
        if (element.factory.ends_with("enc")) {
            auto properties = element.properties;
            if (pipeline.input_caps.framerate) {
                const auto [num, den] = *pipeline.input_caps.framerate;
                properties.emplace("framerate", std::to_string(num) + "/" + std::to_string(den));
            }
            codec->set_dataset_selection("gstreamer:" + element.factory, std::move(properties));
        }
    return codec;
}
#else
inline std::unique_ptr<CodecCollector> make_browser_webcodecs_decoder(bool images = false) {
    auto codec = std::make_unique<CodecCollector>(
        [](utils::Schedule init) { return codecs::make_webcodecs_decoder({}, {}, std::move(init)); },
        images);
    return codec;
}

struct BrowserH264EncoderConfig {
    std::uint32_t width, height, keyframe_interval = 30;
};

inline std::unique_ptr<CodecCollector>
make_browser_webcodecs_encoder(BrowserH264EncoderConfig config) {
    return std::make_unique<CodecCollector>(
        [config](codecs::VideoConfig, utils::Schedule init) {
            return codecs::make_webcodecs_encoder(
                {}, {{"key_frame_interval", std::to_string(config.keyframe_interval)}},
                std::move(init));
        },
        // Browsers negotiate the actual AVC profile/level; this fixture tests
        // round-tripping the reported configuration, not an exact codec request.
        codecs::VideoConfig{.width = config.width, .height = config.height});
}
#endif
} // namespace mpds::test
