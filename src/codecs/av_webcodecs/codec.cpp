// SPDX-License-Identifier: Apache-2.0
#include "../../utils/async_event.hpp"
#include "mpds/codecs/av_webcodecs.hpp"
#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include "mpds/errors.hpp"

#ifdef __EMSCRIPTEN__
#include "decode_order_clock.hpp"
#include "image.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <climits>
#include <cmath>
#include <deque>
#include <emscripten.h>
#include <functional>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>

namespace mpds::codecs {
using detail::WebCodecsImage;

std::shared_ptr<const Tensor> detail::WebCodecsImage::to_tensor() const {
    const auto count = static_cast<std::size_t>(width_) * height_;
    if (format_ == ImageFormat::RGB24) {
        std::vector<std::uint8_t> rgb(count * 3);
        for (std::size_t i = 0; i < count; ++i)
            std::copy_n(pixels_->data() + i * 4, 3, rgb.data() + i * 3);
        return Tensor::from_buffer(Buffer::from_vector(std::move(rgb)),
                                   {TensorDTypeCode::UInt, 8, 1}, {height_, width_, 3});
    }
    if (format_ == ImageFormat::GRAY8) {
        std::vector<std::uint8_t> gray(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* pixel = pixels_->data() + i * 4;
            gray[i] = static_cast<std::uint8_t>(
                (54u * pixel[0] + 183u * pixel[1] + 19u * pixel[2] + 128u) >> 8);
        }
        return Tensor::from_buffer(Buffer::from_vector(std::move(gray)),
                                   {TensorDTypeCode::UInt, 8, 1}, {height_, width_});
    }
    throw std::logic_error("tensor() supports RGB24 and GRAY8 only: format=" +
                           std::to_string(static_cast<int>(format_)));
}

std::shared_ptr<const Image> detail::WebCodecsImage::reformat(ImageFormat target) const {
    if (target == ImageFormat::RGB24 || target == ImageFormat::GRAY8)
        return std::make_shared<WebCodecsImage>(pixels_, width_, height_, target);
    return Image::reformat(target);
}

struct EncoderInput {
    VideoFrame frame;
    bool key_frame = false;
};

namespace {

utils::Schedule webcodecs_schedule() {
    return [](std::function<void()> callback) {
        auto* work = new std::function<void()>(std::move(callback));
        emscripten_async_call(
            [](void* data) {
                std::unique_ptr<std::function<void()>> callback(
                    static_cast<std::function<void()>*>(data));
                (*callback)();
            },
            work, 0);
    };
}

template <class Output> using CodecOutput = std::variant<Output, VideoConfig>;

template <class Input, class Output> struct WebCodecsHost {
    std::function<void(const Input&, std::function<void(CodecOutput<Output>)>)> submit;
    std::function<void(std::function<void()>)> flush;
    std::function<void(const VideoConfig&)> configure_input;
    std::function<void(std::function<void(std::string)>)> on_error;
};

template <class Input, class Output> class WebCodecsCodecBackend final {
  public:
    struct Result {
        Output buffer;
        std::optional<VideoConfig> parameters;
    };

  public:
    explicit WebCodecsCodecBackend(WebCodecsHost<Input, Output> host) : host_(std::move(host)) {
        if (!host_.submit || !host_.flush)
            throw std::invalid_argument("incomplete WebCodecs host");
        attach_error_handler();
    }

    void submit(Input input) {
        check_failed();
        if (finishing_)
            throw std::logic_error("submit after finish");
        std::weak_ptr<State> weak = state_;
        auto activity = std::weak_ptr<utils::AsyncEvent>(activity_);
        auto external = external_link_;
        try {
            host_.submit(input, [weak, activity, external](CodecOutput<Output> output) {
                if (auto state = weak.lock()) {
                    {
                        std::lock_guard lock(state->mutex);
                        if (auto* packet = std::get_if<Output>(&output))
                            state->outputs.push_back({
                                .buffer = std::move(*packet),
                                .parameters = state->description,
                            });
                        else
                            state->description = std::move(std::get<VideoConfig>(output));
                    }
                    if (auto signal = activity.lock())
                        signal->signal();
                    if (auto signal = external->lock())
                        signal->signal();
                }
            });
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

    std::optional<Result> drain() {
        check_failed();
        std::lock_guard lock(state_->mutex);
        if (state_->outputs.empty())
            return std::nullopt;
        auto result = std::move(state_->outputs.front());
        state_->outputs.pop_front();
        return result;
    }

    void finish() {
        check_failed();
        if (finishing_)
            return;
        finishing_ = true;
        std::weak_ptr<State> weak = state_;
        auto activity = std::weak_ptr<utils::AsyncEvent>(activity_);
        auto external = external_link_;
        try {
            host_.flush([weak, activity, external] {
                if (auto state = weak.lock()) {
                    {
                        std::lock_guard lock(state->mutex);
                        state->flushed = true;
                    }
                    if (auto signal = activity.lock())
                        signal->signal();
                    if (auto signal = external->lock())
                        signal->signal();
                }
            });
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

    void configure_input(const VideoConfig& source) {
        check_failed();
        if (!host_.configure_input)
            throw std::logic_error("encoder transport cannot configure a decoder");
        try {
            host_.configure_input(source);
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

  private:
    struct State {
        std::mutex mutex;
        std::deque<Result> outputs;
        bool flushed = false;
        std::optional<VideoConfig> description;
        std::optional<std::string> error;
    };

    void check_failed() const {
        if (failed_)
            throw std::logic_error("WebCodecs session failed; reset required");
        std::lock_guard lock(state_->mutex);
        if (state_->error)
            throw std::runtime_error("WebCodecs: " + *state_->error);
    }

    void attach_error_handler() {
        if (!host_.on_error)
            return;
        std::weak_ptr<State> weak = state_;
        auto activity = std::weak_ptr<utils::AsyncEvent>(activity_);
        auto external = external_link_;
        host_.on_error([weak, activity, external](std::string error) {
            if (auto state = weak.lock()) {
                {
                    std::lock_guard lock(state->mutex);
                    state->error = std::move(error);
                }
                if (auto signal = activity.lock())
                    signal->signal();
                if (auto signal = external->lock())
                    signal->signal();
            }
        });
    }

  public:
    void set_activity(std::shared_ptr<utils::AsyncEvent> event) {
        *external_link_ = std::move(event);
    }

    void interrupt() {
        failed_ = true;
        activity_->signal();
        if (auto event = external_link_->lock())
            event->signal();
    }

    bool has_output() const {
        check_failed();
        std::lock_guard lock(state_->mutex);
        return !state_->outputs.empty();
    }

    std::uint64_t activity_version() const {
        return activity_->version();
    }

    auto wait_for_activity(std::uint64_t observed, const utils::Schedule& schedule) {
        return activity_->wait(observed, schedule);
    }

    bool finished() const {
        check_failed();
        std::lock_guard lock(state_->mutex);
        return finishing_ && state_->flushed;
    }

    void resume() {
        check_failed();
        finishing_ = false;
        std::lock_guard lock(state_->mutex);
        state_->flushed = false;
    }

  private:
    WebCodecsHost<Input, Output> host_;
    std::shared_ptr<State> state_ = std::make_shared<State>();
    std::shared_ptr<utils::AsyncEvent> activity_ = std::make_shared<utils::AsyncEvent>();
    std::shared_ptr<std::weak_ptr<utils::AsyncEvent>> external_link_ =
        std::make_shared<std::weak_ptr<utils::AsyncEvent>>();
    bool finishing_ = false;
    bool failed_ = false;
};

} // namespace

// Browser host callbacks and the session live in this one
// Emscripten-only backend. No native WebCodecs surrogate exists.
namespace {

EM_JS(int, wc_create, (unsigned id), {
    if (!Module.mpdsWebCodecs || !Module.mpdsWebCodecs.create)
        return 0;
    try {
        Module.mpdsWebCodecs.create(id);
        return 1;
    } catch (e) {
        console.error(e);
        return 0;
    }
});
EM_JS(int, wc_configure,
      (unsigned id, const char* codec, const void* desc, int size, unsigned width, unsigned height),
      {
          try {
              Module.mpdsWebCodecs.configure(id, UTF8ToString(codec),
                                             HEAPU8.slice(desc, desc + size), width, height);
              return 1;
          } catch (e) {
              Module.mpdsWebCodecs.reportError(id, String(e));
              return 0;
          }
      });
EM_JS(int, wc_decode, (unsigned id, const void* data, int size, double timestamp, int key), {
    try {
        Module.mpdsWebCodecs.decode(id, HEAPU8.slice(data, data + size), timestamp, !!key);
        return 1;
    } catch (e) {
        Module.mpdsWebCodecs.reportError(id, String(e));
        return 0;
    }
});
EM_JS(void, wc_flush, (unsigned id), { Module.mpdsWebCodecs.flush(id); });
EM_JS(void, wc_destroy, (unsigned id), {
    if (Module.mpdsWebCodecs)
        Module.mpdsWebCodecs.destroy(id);
});
EM_JS(int, wc_encoder_create,
      (unsigned id, unsigned width, unsigned height, unsigned keyframe_interval, const char* codec),
      {
    if (!Module.mpdsWebCodecs?.createEncoder)
        return 0;
    try {
        Module.mpdsWebCodecs.createEncoder(id, width, height, keyframe_interval,
                                           UTF8ToString(codec));
        return 1;
    } catch (e) {
        console.error(e);
        return 0;
    }
      });
EM_JS(int, wc_encoder_submit, (unsigned id, const void* data, int size, double timestamp, int key),
      {
          try {
              Module.mpdsWebCodecs.encode(id, HEAPU8.slice(data, data + size), timestamp, !!key);
              return 1;
          } catch (e) {
              Module.mpdsWebCodecs.reportError(id, String(e));
              return 0;
          }
      });

struct PresentationTiming {
    utils::Fraction timestamp;
    std::optional<utils::Fraction> duration;
};

class WebCodecsDecoderState {
  public:
    ImageFormat output_format = ImageFormat::RGB;
    unsigned id = 0;
    std::unordered_map<std::int64_t, PresentationTiming> submitted;
    std::function<void(CodecOutput<VideoFrame>)> emit;
    std::function<void()> flush_done;
    std::function<void(std::string)> on_error;

    ~WebCodecsDecoderState();

    void error(std::string message) {
        if (on_error)
            on_error(std::move(message));
    }
};

struct WebCodecsEncoderConfig {
    std::uint32_t width = 0, height = 0;
    std::uint32_t keyframe_interval = 30;
    std::string codec_id;
    std::string requested_codec;
};

class WebCodecsEncoderState {
  public:
    unsigned id = 0;
    WebCodecsEncoderConfig config;
    std::unordered_map<std::int64_t, PresentationTiming> submitted;
    std::function<void(CodecOutput<Packet>)> emit;
    std::function<void()> flush_done;
    std::function<void(std::string)> on_error;
    std::optional<std::int64_t> last_input_pts;
    detail::DecodeOrderTimestampAssigner decoding_clock;
    std::uint64_t frames_submitted = 0;
    bool configured = false;
    ~WebCodecsEncoderState();

    void error(std::string message) {
        if (on_error)
            on_error(std::move(message));
    }
};

// Emscripten's main-thread WebCodecs callbacks and native codec calls run on
// the same JS event loop. The map holds weak ownership so an async callback
// never extends the lifetime of a destroyed session.
std::unordered_map<unsigned, std::weak_ptr<WebCodecsDecoderState>> registry;
std::unordered_map<unsigned, std::weak_ptr<WebCodecsEncoderState>> encoder_registry;
std::atomic<unsigned> next_id{1};

WebCodecsDecoderState::~WebCodecsDecoderState() {
    registry.erase(id);
    wc_destroy(id);
}

WebCodecsEncoderState::~WebCodecsEncoderState() {
    encoder_registry.erase(id);
    wc_destroy(id);
}

std::shared_ptr<WebCodecsDecoderState> lookup(unsigned id) {
    const auto it = registry.find(id);
    if (it == registry.end())
        return nullptr;
    const auto& [identifier, state] = *it;
    return state.lock();
}

std::shared_ptr<WebCodecsEncoderState> lookup_encoder(unsigned id) {
    const auto it = encoder_registry.find(id);
    if (it == encoder_registry.end())
        return nullptr;
    const auto& [identifier, state] = *it;
    return state.lock();
}

std::int64_t to_microseconds(utils::Fraction timestamp) {
    const auto scaled = static_cast<__int128>(timestamp.numerator()) * 1'000'000;
    const auto half = static_cast<__int128>(timestamp.denominator()) / 2;
    const auto rounded = scaled < 0 ? -((-scaled + half) / timestamp.denominator())
                                    : (scaled + half) / timestamp.denominator();
    // JS Number cannot represent integer values beyond 2^53 exactly.
    if (rounded > 9'007'199'254'740'991LL || rounded < -9'007'199'254'740'991LL)
        throw std::overflow_error("WebCodecs timestamp exceeds JS safe integer: " +
                                  std::to_string(timestamp.numerator()) + "/" +
                                  std::to_string(timestamp.denominator()));
    return static_cast<std::int64_t>(rounded);
}

} // namespace

extern "C" {
EMSCRIPTEN_KEEPALIVE void mpds_wc_decoded(unsigned id, const std::uint8_t* bytes, int size,
                                          double timestamp, int width, int height) {
    auto state = lookup(id);
    if (!state)
        return;
    try {
        if (!std::isfinite(timestamp) || std::trunc(timestamp) != timestamp ||
            std::abs(timestamp) > 9'007'199'254'740'991.0 || width <= 0 || height <= 0)
            throw std::runtime_error("invalid WebCodecs decoded frame: " + std::to_string(width) +
                                     "x" + std::to_string(height) +
                                     ", timestamp=" + std::to_string(timestamp));
        const auto expected = static_cast<std::uint64_t>(width) * height * 4;
        if (!bytes || size < 0 || expected > INT32_MAX ||
            expected != static_cast<std::uint64_t>(size))
            throw std::invalid_argument("invalid browser RGBA frame payload: size=" +
                                        std::to_string(size) +
                                        ", expected=" + std::to_string(expected));
        const auto time = static_cast<std::int64_t>(timestamp);
        const auto it = state->submitted.find(time);
        if (it == state->submitted.end())
            throw std::runtime_error(
                "decoded picture timestamp has no matching MPDS input: timestamp=" +
                std::to_string(time));
        const auto timing = it->second;
        state->submitted.erase(it);
        if (state->emit) {
            auto owned = std::make_shared<std::vector<std::uint8_t>>(bytes, bytes + size);
            state->emit(VideoFrame{.image = std::make_shared<WebCodecsImage>(
                                       std::move(owned), width, height, state->output_format),
                                   .timestamp = timing.timestamp,
                                   .duration = timing.duration});
        }
    } catch (const std::exception& e) {
        state->error(e.what());
    }
}

EMSCRIPTEN_KEEPALIVE void mpds_wc_flushed(unsigned id) {
    if (auto state = lookup(id)) {
        auto done = std::move(state->flush_done);
        if (done)
            done();
    }
}

EMSCRIPTEN_KEEPALIVE void mpds_wc_error(unsigned id, const char* error) {
    if (auto state = lookup(id))
        state->error(error ? error : "unknown WebCodecs decoder failure");
    else if (auto state = lookup_encoder(id))
        state->error(error ? error : "unknown WebCodecs encoder failure");
}

EMSCRIPTEN_KEEPALIVE void mpds_wc_encoded_config(unsigned id, const std::uint8_t* avcc, int size) {
    auto state = lookup_encoder(id);
    if (!state)
        return;
    try {
        if (!avcc || size < 7 || avcc[0] != 1)
            throw std::runtime_error("WebCodecs encoder did not return valid avcC: size=" +
                                     std::to_string(size));
        // WebCodecs publishes the actual profile/level alongside encoded chunks.
        if (state->emit) {
            constexpr char hex[] = "0123456789abcdef";
            std::string codec = "avc1.";
            for (int i = 1; i <= 3; ++i) {
                codec.push_back(hex[avcc[i] >> 4]);
                codec.push_back(hex[avcc[i] & 15]);
            }
            if (!state->config.requested_codec.empty() && codec != state->config.requested_codec)
                throw std::runtime_error("WebCodecs encoder did not satisfy requested codec " +
                                         state->config.requested_codec + "; produced " + codec);
            state->emit(VideoConfig{
                .codec_id = std::move(codec),
                .codec_privdata = std::vector<std::uint8_t>(avcc, avcc + size),
                .width = state->config.width,
                .height = state->config.height,
            });
        }
        state->configured = true;
    } catch (const std::exception& e) {
        state->error(e.what());
    }
}

EMSCRIPTEN_KEEPALIVE void mpds_wc_encoded(unsigned id, const std::uint8_t* bytes, int size,
                                          double timestamp, int key) {
    auto state = lookup_encoder(id);
    if (!state)
        return;
    try {
        if (!state->configured)
            throw std::runtime_error("WebCodecs encoder output before avcC configuration");
        if (size <= 0 || !bytes || !std::isfinite(timestamp) ||
            std::trunc(timestamp) != timestamp || std::abs(timestamp) > 9'007'199'254'740'991.0)
            throw std::runtime_error("invalid WebCodecs encoded packet: size=" +
                                     std::to_string(size) +
                                     ", timestamp=" + std::to_string(timestamp));
        const auto time = static_cast<std::int64_t>(timestamp);
        const auto it = state->submitted.find(time);
        if (it == state->submitted.end())
            throw std::runtime_error(
                "WebCodecs encoded packet timestamp has no matching input: timestamp=" +
                std::to_string(time));
        const auto timing = it->second;
        const auto dts = state->decoding_clock.next_dts();
        state->submitted.erase(it);
        if (state->emit)
            state->emit(Packet{.data = std::vector<std::uint8_t>(bytes, bytes + size),
                               .timestamp = timing.timestamp,
                               .duration = timing.duration,
                               .type = key ? PacketType::Key : PacketType::Delta,
                               .decode_timestamp = dts});
    } catch (const std::exception& e) {
        state->error(e.what());
    }
}

EMSCRIPTEN_KEEPALIVE void mpds_wc_encoder_flushed(unsigned id) {
    if (auto state = lookup_encoder(id)) {
        if (!state->submitted.empty()) {
            state->error("WebCodecs encoder omitted submitted frames at EOS");
            return;
        }
        try {
            state->decoding_clock.finish();
        } catch (const std::exception& error) {
            state->error(error.what());
            return;
        }
        auto done = std::move(state->flush_done);
        if (done)
            done();
    }
}
}

static std::shared_ptr<WebCodecsCodecBackend<Packet, VideoFrame>>
make_webcodecs_decoder_session(ImageFormat mode) {
    auto state = std::make_shared<WebCodecsDecoderState>();
    state->output_format = mode;
    state->id = next_id.fetch_add(1);
    if (!wc_create(state->id))
        throw UnsupportedError(
            "WebCodecs unavailable: install web/webcodecs.mjs and use a supported browser");
    registry.emplace(state->id, state);

    WebCodecsHost<Packet, VideoFrame> host;
    host.configure_input = [state](const VideoConfig& input) {
        if (input.codec_privdata.size() > INT32_MAX)
            throw std::overflow_error("WebCodecs decoder configuration is too large: " +
                                      std::to_string(input.codec_privdata.size()) + " bytes");
        if (!wc_configure(state->id, input.codec_id.c_str(), input.codec_privdata.data(),
                          static_cast<int>(input.codec_privdata.size()), input.width, input.height))
            throw std::runtime_error("WebCodecs VideoDecoder.configure failed: " + input.codec_id);
    };
    host.submit = [state](const Packet& input, std::function<void(CodecOutput<VideoFrame>)> emit) {
        if (input.data.size() > INT32_MAX)
            throw std::overflow_error("WebCodecs encoded frame is too large: " +
                                      std::to_string(input.data.size()) + " bytes");
        const auto timestamp = to_microseconds(input.timestamp);
        auto [it, inserted] = state->submitted.emplace(
            timestamp, PresentationTiming{input.timestamp, input.duration});
        if (!inserted)
            throw std::invalid_argument(
                "MPDS presentation timestamps collide at WebCodecs microsecond precision: " +
                std::to_string(timestamp) + " us");
        state->emit = std::move(emit);
        if (!wc_decode(state->id, input.data.data(), static_cast<int>(input.data.size()),
                       static_cast<double>(timestamp), input.type == PacketType::Key)) {
            state->submitted.erase(it);
            throw std::runtime_error("WebCodecs VideoDecoder.decode failed: timestamp=" +
                                     std::to_string(timestamp));
        }
    };
    host.flush = [state](std::function<void()> complete) {
        state->flush_done = std::move(complete);
        wc_flush(state->id);
    };
    host.on_error = [state](std::function<void(std::string)> listener) {
        state->on_error = std::move(listener);
    };
    return std::make_shared<WebCodecsCodecBackend<Packet, VideoFrame>>(std::move(host));
}

static std::shared_ptr<WebCodecsCodecBackend<EncoderInput, Packet>>
make_webcodecs_encoder_session(WebCodecsEncoderConfig config) {
    if (!config.width || !config.height || !config.keyframe_interval || config.width > 16'384 ||
        config.height > 16'384)
        throw std::invalid_argument("invalid WebCodecs encoder configuration: " +
                                    std::to_string(config.width) + "x" +
                                    std::to_string(config.height) + ", keyframe_interval=" +
                                    std::to_string(config.keyframe_interval));
    auto state = std::make_shared<WebCodecsEncoderState>();
    state->id = next_id.fetch_add(1);
    state->config = config;
    if (!wc_encoder_create(state->id, config.width, config.height, config.keyframe_interval,
                           config.codec_id.c_str()))
        throw std::runtime_error("WebCodecs VideoEncoder unavailable or configure failed: " +
                                 config.codec_id + " (" + std::to_string(config.width) + "x" +
                                 std::to_string(config.height) + ")");
    encoder_registry.emplace(state->id, state);

    WebCodecsHost<EncoderInput, Packet> host;
    host.submit = [state](const EncoderInput& input,
                          std::function<void(CodecOutput<Packet>)> emit) {
        const auto width = state->config.width, height = state->config.height;
        const auto length = static_cast<std::uint64_t>(width) * height * 4;
        if (length > INT32_MAX)
            throw std::invalid_argument("WebCodecs encoder frame exceeds byte limit: " +
                                        std::to_string(length) + " bytes");
        if (!input.frame.image || input.frame.image->width() != width ||
            input.frame.image->height() != height)
            throw std::invalid_argument(
                !input.frame.image
                    ? "raw frame image is null"
                    : "raw frame dimensions do not match encoder: got " +
                          std::to_string(input.frame.image->width()) + "x" +
                          std::to_string(input.frame.image->height()) + ", expected " +
                          std::to_string(width) + "x" + std::to_string(height));
        const bool rgb = input.frame.image->format() == ImageFormat::RGB;
        if (!rgb && input.frame.image->format() != ImageFormat::GRAY8)
            throw UnsupportedError("WebCodecs encoder requires RGB24 or GRAY8 input: format=" +
                                   std::to_string(static_cast<int>(input.frame.image->format())));
        std::vector<std::uint8_t> packed;
        std::span<const std::uint8_t> rgba;
        if (const auto* native = dynamic_cast<const WebCodecsImage*>(input.frame.image.get());
            native && rgb) {
            rgba = native->rgba_bytes();
        } else {
            const auto count = static_cast<std::size_t>(width) * height;
            const auto image_buffer = input.frame.image->to_buffer();
            const auto* source = image_buffer.data();
            const auto stride = static_cast<std::size_t>(width) * (rgb ? 3u : 1u);
            const auto channels = rgb ? 3u : 1u;
            packed.resize(count * 4);
            for (std::size_t i = 0; i < count; ++i) {
                auto* pixel = packed.data() + 4 * i;
                const auto* input_pixel = source + (i / width) * stride + (i % width) * channels;
                if (rgb)
                    std::copy_n(input_pixel, 3, pixel);
                else
                    pixel[0] = pixel[1] = pixel[2] = *input_pixel;
                pixel[3] = 255;
            }
            rgba = packed;
        }
        if (rgba.size() != static_cast<std::size_t>(width) * height * 4)
            throw std::invalid_argument("invalid WebCodecs RGBA input: got " +
                                        std::to_string(rgba.size()) + " bytes, expected " +
                                        std::to_string(static_cast<std::size_t>(width) * height * 4));
        const auto time = to_microseconds(input.frame.timestamp);
        if (state->last_input_pts && time <= *state->last_input_pts)
            throw std::invalid_argument("WebCodecs encoder requires increasing PTS: " +
                                        std::to_string(time) +
                                        " <= " + std::to_string(*state->last_input_pts));
        auto [it, inserted] = state->submitted.emplace(
            time, PresentationTiming{input.frame.timestamp, input.frame.duration});
        if (!inserted)
            throw std::invalid_argument("WebCodecs encoder timestamp collision: " +
                                        std::to_string(time) + " us");
        state->decoding_clock.submit(input.frame.timestamp);
        state->emit = std::move(emit);
        const auto keyframe =
            input.key_frame || state->frames_submitted % state->config.keyframe_interval == 0;
        if (!wc_encoder_submit(state->id, rgba.data(), static_cast<int>(rgba.size()),
                               static_cast<double>(time), keyframe)) {
            state->submitted.erase(it);
            throw std::runtime_error("WebCodecs VideoEncoder.encode failed: timestamp=" +
                                     std::to_string(time));
        }
        state->last_input_pts = time;
        ++state->frames_submitted;
    };
    host.flush = [state](std::function<void()> complete) {
        state->flush_done = std::move(complete);
        wc_flush(state->id);
    };
    host.on_error = [state](std::function<void(std::string)> listener) {
        state->on_error = std::move(listener);
    };
    return std::make_shared<WebCodecsCodecBackend<EncoderInput, Packet>>(std::move(host));
}

// Browser callbacks and the browser's codec queue own execution. There is no
// shared codec driver or generic transport in av_common.
namespace {

using DecoderSession = WebCodecsCodecBackend<Packet, VideoFrame>;
using EncoderSession = WebCodecsCodecBackend<EncoderInput, Packet>;

struct WebCodecsEncoderOptions {
    std::uint32_t key_frame_interval = 30;
};

WebCodecsEncoderOptions parse_encoder_options(std::map<std::string, std::string> options) {
    WebCodecsEncoderOptions result;
    if (auto interval = options.find("key_frame_interval"); interval != options.end()) {
        const auto& [name, text] = *interval;
        const auto [end, error] =
            std::from_chars(text.data(), text.data() + text.size(), result.key_frame_interval);
        if (error != std::errc{} || end != text.data() + text.size() ||
            result.key_frame_interval == 0)
            throw std::invalid_argument("invalid WebCodecs key_frame_interval: " + text);
        options.erase(interval);
    }
    if (!options.empty()) {
        const auto& [name, value] = *options.begin();
        throw std::invalid_argument("unknown WebCodecs encoder option: " + name);
    }
    return result;
}

WebCodecsEncoderConfig webcodecs_config(const VideoConfig& config,
                                        WebCodecsEncoderOptions options) {
    if (config.input_format != ImageFormat::RGB24 && config.input_format != ImageFormat::GRAY8)
        throw std::invalid_argument(
            "WebCodecs encoder only accepts RGB24 or GRAY8 images: format=" +
            std::to_string(static_cast<int>(config.input_format)));
    if (config.codec_id.empty())
        throw std::invalid_argument("WebCodecs encoder requires a codec identifier");
    if (!config.width || !config.height)
        throw std::invalid_argument("WebCodecs encoder requires nonzero dimensions: " +
                                    std::to_string(config.width) + "x" +
                                    std::to_string(config.height));
    const auto& codec = config.codec_id;
    return {.width = config.width,
            .height = config.height,
            .keyframe_interval = options.key_frame_interval,
            .codec_id = codec,
            .requested_codec = config.codec_id};
}

class FlushTicket {
  public:
    std::shared_ptr<utils::AsyncEvent> event = std::make_shared<utils::AsyncEvent>();
    bool done = false;
    std::exception_ptr error;

    void complete(std::exception_ptr reason = {}) {
        error = reason;
        done = true;
        event->signal();
    }
};

utils::Task<void> wait_ticket(std::shared_ptr<FlushTicket> ticket, utils::Schedule schedule) {
    while (!ticket->done) {
        const auto version = ticket->event->version();
        if (!ticket->done)
            co_await ticket->event->wait(version, schedule);
    }
    if (ticket->error)
        std::rethrow_exception(ticket->error);
}

std::exception_ptr aborted() noexcept {
    try {
        throw std::runtime_error("codec operation aborted");
    } catch (...) {
        return std::current_exception();
    }
}

// The browser owns decoding and callback scheduling. Submissions are placed
// on the supplied serial dispatcher (not another codec worker) so native
// errors surface asynchronously and configure/packet/flush stay ordered.
class DecoderState {
  public:
    ImageFormat output_format = ImageFormat::RGB;
    std::shared_ptr<DecoderSession> session;
    std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    std::exception_ptr error;
    CodecState state = CodecState::Unconfigured;
    std::optional<utils::Fraction> threshold;
    std::uint64_t generation = 0;
    std::size_t queued = 0;
    bool needs_key = true;
    bool idle = false;

    void fail(std::exception_ptr reason) {
        error = reason;
        state = CodecState::Closed;
        queued = 0;
        idle = false;
        if (session) {
            session->interrupt();
            session.reset();
        }
        changed->signal();
    }
};

class WebCodecsVideoDecoder final : public VideoDecoder {
  public:
    explicit WebCodecsVideoDecoder(std::string codec, utils::Schedule init)
        : schedule_(init ? std::move(init) : webcodecs_schedule()),
          state_(std::make_shared<DecoderState>()), codec_(std::move(codec)) {}

    ~WebCodecsVideoDecoder() override {
        close();
    }

    CodecState state() const noexcept override {
        return state_->state;
    }

    std::size_t decode_queue_size() const noexcept override {
        return state_->queued;
    }

    void decode(VideoSample sample) override {
        auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (s->state == CodecState::Closed)
            throw std::logic_error("decoder is closed");
        if (!sample.config && !sample.packet)
            throw std::invalid_argument("empty video sample");
        if (sample.config) {
            if (!this->codec_.empty() && this->codec_ != sample.config->codec_id)
                throw std::invalid_argument(
                    "WebCodecs sample codec differs from requested codec: got " +
                    sample.config->codec_id + ", expected " + this->codec_);
            if (!s->session) {
                s->session = make_webcodecs_decoder_session(s->output_format);
                s->session->set_activity(s->changed);
            }
            s->state = CodecState::Configured;
            s->needs_key = true;
            s->idle = false;
        }
        if (sample.packet) {
            if (s->state != CodecState::Configured)
                throw std::logic_error("decoder is not configured");
            if (s->needs_key && sample.packet->type != PacketType::Key)
                throw std::invalid_argument("decoder requires a key packet after configuration");
            if (sample.packet->duration && *sample.packet->duration < utils::Fraction{})
                throw std::invalid_argument("negative packet duration: " +
                                            std::to_string(sample.packet->duration->numerator()) +
                                            "/" +
                                            std::to_string(sample.packet->duration->denominator()));
            s->needs_key = false;
            ++s->queued;
            s->idle = false;
        }
        const auto generation = s->generation;
        schedule_([weak = std::weak_ptr<DecoderState>(s), generation,
                   sample = std::move(sample)]() mutable {
            auto s = weak.lock();
            if (!s || s->generation != generation || s->state == CodecState::Closed)
                return;
            try {
                if (sample.config)
                    s->session->configure_input(*sample.config);
                if (sample.packet) {
                    s->session->submit(std::move(*sample.packet));
                    --s->queued;
                }
            } catch (const std::exception& e) {
                s->fail(std::make_exception_ptr(
                    std::runtime_error(std::string("WebCodecs: ") + e.what())));
            } catch (...) {
                s->fail(std::current_exception());
            }
            s->changed->signal();
        });
    }

    std::optional<VideoFrame> try_receive() override {
        auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (s->state == CodecState::Closed)
            throw std::logic_error("decoder is closed");
        if (!s->session)
            return {};
        try {
            while (auto output = s->session->drain())
                if (!s->threshold || output->buffer.timestamp >= *s->threshold)
                    return std::move(output->buffer);
        } catch (...) {
            auto failure = std::current_exception();
            s->fail(failure);
            std::rethrow_exception(failure);
        }
        return {};
    }

    utils::Task<void> wait_for_output() override {
        auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (!s->session)
            throw std::logic_error("decoder is not configured");
        const auto generation = s->generation;
        try {
            const auto observed = s->changed->version();
            if (s->session->has_output())
                co_return;
            if (s->idle)
                co_await utils::schedule_on(schedule_);
            else
                co_await s->changed->wait(observed, schedule_);
            if (s->generation != generation)
                throw std::runtime_error("codec operation aborted");
            if (s->error)
                std::rethrow_exception(s->error);
            if (s->state != CodecState::Configured)
                throw std::logic_error("decoder is not configured");
            (void)s->session->has_output();
        } catch (...) {
            auto failure = std::current_exception();
            if (s->generation == generation && s->state == CodecState::Configured && !s->error)
                s->fail(failure);
            std::rethrow_exception(failure);
        }
    }

    utils::Task<void> flush() override {
        auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (!s->session)
            throw std::logic_error("decoder is not configured");
        s->needs_key = true;
        s->idle = false;
        auto session = s->session;
        const auto generation = s->generation;
        auto schedule = schedule_;
        schedule([weak = std::weak_ptr<DecoderState>(s), generation, session] {
            auto s = weak.lock();
            if (!s || s->generation != generation || s->state == CodecState::Closed)
                return;
            try {
                session->finish();
            } catch (const std::exception& e) {
                s->fail(std::make_exception_ptr(
                    std::runtime_error(std::string("WebCodecs: ") + e.what())));
            } catch (...) {
                s->fail(std::current_exception());
            }
            s->changed->signal();
        });
        return finish_session(std::move(s), std::move(session), std::move(schedule), generation);
    }

    void reset() override {
        auto s = state_;
        if (s->state == CodecState::Closed)
            throw std::logic_error("decoder is closed");
        ++s->generation;
        if (s->session)
            s->session->interrupt();
        s->session.reset();
        s->state = CodecState::Unconfigured;
        s->error = {};
        s->queued = 0;
        s->needs_key = true;
        s->threshold.reset();
        s->idle = false;
        s->changed->signal();
    }

    void close() noexcept override {
        auto s = state_;
        if (s->state == CodecState::Closed)
            return;
        ++s->generation;
        s->fail(aborted());
    }

    void set_output_timestamp_threshold(std::optional<utils::Fraction> value) override {
        if (state_->state == CodecState::Closed)
            throw std::logic_error("decoder is closed");
        state_->threshold = value;
    }

    void set_output_format(ImageFormat mode) override {
        if (state_->state != CodecState::Unconfigured)
            throw std::logic_error("decoder output pixel format must be selected before configure");
        if (mode != ImageFormat::RGB24 && mode != ImageFormat::GRAY8)
            throw std::invalid_argument("WebCodecs decoder only supports RGB24 or GRAY8 output: " +
                                        std::to_string(static_cast<int>(mode)));
        state_->output_format = mode;
    }

  private:
    static utils::Task<void> finish_session(std::shared_ptr<DecoderState> s,
                                            std::shared_ptr<DecoderSession> session,
                                            utils::Schedule schedule, std::uint64_t generation) {
        try {
            while (s->generation == generation && !s->error && !session->finished()) {
                auto observed = session->activity_version();
                if (!session->finished())
                    co_await session->wait_for_activity(observed, schedule);
            }
            if (s->error)
                std::rethrow_exception(s->error);
            if (s->generation != generation)
                throw std::runtime_error("codec operation aborted");
            session->resume();
            s->idle = true;
            s->changed->signal();
        } catch (...) {
            auto failure = std::current_exception();
            if (s->generation == generation && s->state == CodecState::Configured && !s->error)
                s->fail(failure);
            std::rethrow_exception(failure);
        }
    }

    utils::Schedule schedule_;
    std::shared_ptr<DecoderState> state_;
    std::string codec_;
};

// WebCodecs' encoder is asynchronous. A small browser-only command queue is
// needed for the *boundary* between old and new VideoEncoder configurations:
// wait for native flush before replacing the instance, then submit later frames.
// The browser remains responsible for actual encode scheduling and B-frames.
class EncoderState {
  public:
    using Command = std::variant<EncoderInput, VideoConfig, std::shared_ptr<FlushTicket>>;
    utils::Schedule schedule;
    WebCodecsEncoderOptions options;
    std::shared_ptr<EncoderSession> session;
    std::shared_ptr<utils::AsyncEvent> activity = std::make_shared<utils::AsyncEvent>();
    std::shared_ptr<utils::AsyncEvent> outputs_changed = std::make_shared<utils::AsyncEvent>();
    std::deque<Command> commands;
    std::deque<VideoSample> outputs;
    std::shared_ptr<FlushTicket> barrier;
    std::optional<VideoConfig> change;
    std::optional<VideoConfig> emitted;
    VideoConfig accepted;
    std::exception_ptr error;
    CodecState state = CodecState::Unconfigured;
    std::size_t queued = 0;
    bool idle = false;
    bool new_epoch = true;

    void drain() {
        while (auto output = session->drain()) {
            if (!output->parameters)
                throw std::runtime_error("WebCodecs output missing decoder configuration");
            VideoSample sample;
            if (new_epoch || !emitted || *emitted != *output->parameters) {
                sample.config = output->parameters;
                emitted = output->parameters;
                new_epoch = false;
            }
            sample.packet = std::move(output->buffer);
            outputs.push_back(std::move(sample));
            outputs_changed->signal();
        }
    }

    void abort(std::exception_ptr reason) {
        error = reason;
        state = CodecState::Closed;
        if (session)
            session->interrupt();
        session.reset();
        if (barrier)
            barrier->complete(reason);
        for (auto& command : commands)
            if (auto* ticket = std::get_if<std::shared_ptr<FlushTicket>>(&command))
                (*ticket)->complete(reason);
        commands.clear();
        outputs.clear();
        queued = 0;
        idle = false;
        outputs_changed->signal();
        activity->signal();
    }
};

utils::Task<void> run_encoder(std::shared_ptr<EncoderState> s) {
    co_await utils::schedule_on(s->schedule);
    try {
        while (s->state == CodecState::Configured) {
            s->drain();
            if (s->barrier) {
                if (s->session->finished()) {
                    s->drain();
                    if (s->change) {
                        auto next = make_webcodecs_encoder_session(
                            webcodecs_config(*s->change, s->options));
                        next->set_activity(s->activity);
                        s->session = std::move(next);
                        s->new_epoch = true;
                        s->change.reset();
                    } else {
                        s->session->resume();
                    }
                    s->idle = s->commands.empty();
                    s->barrier->complete();
                    s->barrier.reset();
                    s->outputs_changed->signal();
                    continue;
                }
            } else if (!s->commands.empty()) {
                auto command = std::move(s->commands.front());
                s->commands.pop_front();
                if (auto* input = std::get_if<EncoderInput>(&command)) {
                    --s->queued;
                    s->session->submit(std::move(*input));
                    s->idle = false;
                } else if (auto* config = std::get_if<VideoConfig>(&command)) {
                    s->change = std::move(*config);
                    s->barrier = std::make_shared<FlushTicket>();
                    s->session->finish();
                } else {
                    s->barrier = std::get<std::shared_ptr<FlushTicket>>(std::move(command));
                    s->session->finish();
                }
                continue;
            }
            const auto observed = s->activity->version();
            co_await s->activity->wait(observed, s->schedule);
        }
    } catch (...) {
        s->abort(std::current_exception());
    }
}

class WebCodecsVideoEncoder final : public VideoEncoder {
  public:
    WebCodecsVideoEncoder(std::string codec, utils::Schedule init, WebCodecsEncoderOptions options)
        : state_(std::make_shared<EncoderState>()), codec_(std::move(codec)) {
        schedule_ = init ? std::move(init) : webcodecs_schedule();
        options_ = options;
        state_->schedule = schedule_;
        state_->options = options_;
    }

    ~WebCodecsVideoEncoder() override {
        close();
    }

    CodecState state() const noexcept override {
        return state_->state;
    }

    std::size_t encode_queue_size() const noexcept override {
        return state_->queued;
    }

    void configure(VideoConfig config) override {
        auto& s = *state_;
        if (s.state == CodecState::Closed)
            throw std::logic_error("encoder is closed");
        if (!this->codec_.empty())
            config.codec_id = this->codec_;
        const auto webcodecs = webcodecs_config(config, s.options);
        if (s.state == CodecState::Unconfigured) {
            s.session = make_webcodecs_encoder_session(webcodecs);
            s.session->set_activity(s.activity);
            s.state = CodecState::Configured;
            worker_ = std::make_unique<utils::Task<void>>(run_encoder(state_));
            worker_->start();
        } else {
            s.commands.emplace_back(config);
            s.idle = false;
            s.activity->signal();
        }
        s.accepted = std::move(config);
    }

    void encode(VideoFrame frame, bool key_frame) override {
        auto& s = *state_;
        if (s.error)
            std::rethrow_exception(s.error);
        if (s.state != CodecState::Configured)
            throw std::logic_error("encoder is not configured");
        if (!frame.image || frame.image->width() != s.accepted.width ||
            frame.image->height() != s.accepted.height ||
            frame.image->format() != s.accepted.input_format)
            throw std::invalid_argument(
                !frame.image
                    ? "frame image is null"
                    : "frame dimensions or format do not match encoder configuration: got " +
                          std::to_string(frame.image->width()) + "x" +
                          std::to_string(frame.image->height()) + " (format=" +
                          std::to_string(static_cast<int>(frame.image->format())) + "), expected " +
                          std::to_string(s.accepted.width) + "x" +
                          std::to_string(s.accepted.height) + " (format=" +
                          std::to_string(static_cast<int>(s.accepted.input_format)) + ")");
        if (frame.duration && *frame.duration < utils::Fraction{})
            throw std::invalid_argument("negative frame duration: " +
                                        std::to_string(frame.duration->numerator()) + "/" +
                                        std::to_string(frame.duration->denominator()));
        s.commands.emplace_back(EncoderInput{std::move(frame), key_frame});
        ++s.queued;
        s.idle = false;
        s.activity->signal();
    }

    std::optional<VideoSample> try_receive() override {
        auto& s = *state_;
        if (s.error)
            std::rethrow_exception(s.error);
        if (s.state != CodecState::Configured)
            throw std::logic_error("encoder is not configured");
        if (s.outputs.empty())
            return {};
        auto sample = std::move(s.outputs.front());
        s.outputs.pop_front();
        return sample;
    }

    utils::Task<void> wait_for_output() override {
        const auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (s->state != CodecState::Configured)
            throw std::logic_error("encoder is not configured");
        const auto observed = s->outputs_changed->version();
        if (!s->outputs.empty())
            co_return;
        if (s->idle)
            co_await utils::schedule_on(s->schedule);
        else
            co_await s->outputs_changed->wait(observed, s->schedule);
        if (s->error)
            std::rethrow_exception(s->error);
    }

    utils::Task<void> flush() override {
        auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (s->state != CodecState::Configured)
            throw std::logic_error("encoder is not configured");
        auto ticket = std::make_shared<FlushTicket>();
        s->commands.emplace_back(ticket);
        s->idle = false;
        s->activity->signal();
        return wait_ticket(ticket, s->schedule);
    }

    void reset() override {
        if (state_->state == CodecState::Closed)
            throw std::logic_error("encoder is closed");
        worker_.reset();
        state_->abort(aborted());
        state_ = std::make_shared<EncoderState>();
        state_->schedule = schedule_;
        state_->options = options_;
    }

    void close() noexcept override {
        if (state_->state == CodecState::Closed)
            return;
        worker_.reset();
        state_->abort(aborted());
    }

  private:
    std::shared_ptr<EncoderState> state_;
    std::unique_ptr<utils::Task<void>> worker_;
    utils::Schedule schedule_;
    WebCodecsEncoderOptions options_;
    std::string codec_;
};
} // namespace

std::unique_ptr<VideoDecoder> make_webcodecs_decoder(std::string_view codec,
                                                     std::map<std::string, std::string> options,
                                                     utils::Schedule schedule) {
    if (!options.empty()) {
        const auto& [name, value] = *options.begin();
        throw std::invalid_argument("WebCodecs decoder does not support option: " + name);
    }
    return std::make_unique<WebCodecsVideoDecoder>(std::string(codec), std::move(schedule));
}

std::unique_ptr<VideoEncoder> make_webcodecs_encoder(std::string_view codec,
                                                     std::map<std::string, std::string> options,
                                                     utils::Schedule schedule) {
    return std::make_unique<WebCodecsVideoEncoder>(std::string(codec), std::move(schedule),
                                                   parse_encoder_options(std::move(options)));
}

void register_av_webcodecs(DatasetCodecRegistry& registry) {
    registry.register_default_encoder(DataType::Image, "webcodecs:");
    registry.register_default_decoder(DataType::Image, "webcodecs:");
    registry.register_encoder(
        "webcodecs:",
        EncoderRegistration{
            .codecs = {"avc1", "avc3"},
            .factory =
                [](std::string_view codec, const ColumnCreateOptions& options) {
                    // TODO: Honor the requested input data placement.
                    return codecs::make_webcodecs_encoder(codec.empty() ? "avc1.4d001f" : codec,
                                                          options.encoder_options);
                },
        });
    registry.register_decoder("webcodecs:",
                              DecoderRegistration{
                                  .codecs = {"avc1", "avc3", "hvc1", "hev1", "av01"},
                                  .factory =
                                      [](std::string_view codec, const ColumnOpenOptions& options) {
                                          // TODO: Honor the requested decoded data placement.
                                          return codecs::make_webcodecs_decoder(
                                              codec, options.decoder_options);
                                      },
                              });
    const auto register_format = [&registry](std::string name, std::string codec,
                                             std::vector<std::string> identifiers) {
        registry.register_encoder(
            name,
            EncoderRegistration{
                .codecs = identifiers,
                .factory = [codec = std::move(codec)](
                               std::string_view, const ColumnCreateOptions& options) -> Encoder {
                    // TODO: Honor the requested input data placement.
                    // The MPDS WebCodecs encoder currently emits only AVC configuration.
                    if (codec != "avc1")
                        throw UnsupportedError(
                            "MPDS WebCodecs encoding is currently limited to H.264: requested " +
                            codec);
                    return make_webcodecs_encoder("avc1.4d001f", options.encoder_options);
                },
            });
        registry.register_decoder(
            name, DecoderRegistration{
                      .codecs = std::move(identifiers),
                      .factory = [](std::string_view, const ColumnOpenOptions& options) -> Decoder {
                          // TODO: Honor the requested decoded data placement.
                          return make_webcodecs_decoder({}, options.decoder_options);
                      },
                  });
    };
    register_format("h264", "avc1", {"avc1", "avc3"});
    register_format("h265", "hvc1", {"hvc1", "hev1"});
    register_format("av1", "av01", {"av01"});
}

} // namespace mpds::codecs
#endif // __EMSCRIPTEN__
