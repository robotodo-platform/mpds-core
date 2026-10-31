#include "../../utils/async_event.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/utils.hpp"
#include "mpds/codecs/webcodecs.hpp"

#ifdef __EMSCRIPTEN__
#include "decode_order_clock.hpp"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <deque>
#include <emscripten.h>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>

namespace mpds::av {
struct EncoderInput { VideoFrame frame; VideoEncoderEncodeOptions options; };

namespace {

template <class Output>
using CodecOutput = std::variant<Output, VideoDecoderConfig>;

template <class Input, class Output>
struct WebCodecsHost {
    std::function<void(const Input&, std::function<void(CodecOutput<Output>)>)> submit;
    std::function<void(std::function<void()>)> flush;
    std::function<void(const VideoDecoderConfig&)> configure_input;
    std::function<void(std::function<void(std::string)>)> on_error;
};

template <class Input, class Output>
class WebCodecsCodecBackend final {
  public:
    struct Result { Output buffer; std::optional<VideoDecoderConfig> parameters; };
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
                            state->outputs.push_back({std::move(*packet), state->description});
                        else
                            state->description = std::move(std::get<VideoDecoderConfig>(output));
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

    void configure_input(const VideoDecoderConfig& source) {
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
        std::optional<VideoDecoderConfig> description;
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
    std::uint64_t activity_version() const { return activity_->version(); }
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
      (unsigned id, unsigned width, unsigned height, unsigned bitrate, double framerate,
       unsigned keyframe_interval, const char* codec),
      {
    if (!Module.mpdsWebCodecs?.createEncoder)
        return 0;
    try {
        Module.mpdsWebCodecs.createEncoder(id, width, height, bitrate, framerate, keyframe_interval,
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

struct BrowserDecoder {
    unsigned id = 0;
    std::unordered_map<std::int64_t, utils::Fraction> submitted;
    std::function<void(CodecOutput<VideoFrame>)> emit;
    std::function<void()> flush_done;
    std::function<void(std::string)> on_error;

    ~BrowserDecoder();

    void error(std::string message) {
        if (on_error)
            on_error(std::move(message));
    }
};

struct BrowserH264EncoderConfig {
    std::uint32_t width = 0, height = 0, bitrate = 1'000'000;
    double framerate = 30;
    std::uint32_t keyframe_interval = 30;
    std::string codec;
};

struct BrowserEncoder {
    unsigned id = 0;
    BrowserH264EncoderConfig config;
    std::unordered_map<std::int64_t, utils::Fraction> submitted;
    std::function<void(CodecOutput<Packet>)> emit;
    std::function<void()> flush_done;
    std::function<void(std::string)> on_error;
    std::optional<std::int64_t> last_input_pts;
    detail::DecodeOrderTimestampAssigner decoding_clock;
    std::uint64_t frames_submitted = 0;
    bool configured = false;
    ~BrowserEncoder();

    void error(std::string message) {
        if (on_error)
            on_error(std::move(message));
    }
};

// Emscripten's main-thread WebCodecs callbacks and native codec calls run on
// the same JS event loop. The map holds weak ownership so an async callback
// never extends the lifetime of a destroyed session.
std::unordered_map<unsigned, std::weak_ptr<BrowserDecoder>> registry;
std::unordered_map<unsigned, std::weak_ptr<BrowserEncoder>> encoder_registry;
std::atomic<unsigned> next_id{1};

BrowserDecoder::~BrowserDecoder() {
    registry.erase(id);
    wc_destroy(id);
}

BrowserEncoder::~BrowserEncoder() {
    encoder_registry.erase(id);
    wc_destroy(id);
}

std::shared_ptr<BrowserDecoder> lookup(unsigned id) {
    const auto it = registry.find(id);
    return it == registry.end() ? nullptr : it->second.lock();
}

std::shared_ptr<BrowserEncoder> lookup_encoder(unsigned id) {
    const auto it = encoder_registry.find(id);
    return it == encoder_registry.end() ? nullptr : it->second.lock();
}

std::int64_t to_microseconds(utils::Fraction timestamp) {
    const auto scaled = static_cast<__int128>(timestamp.numerator()) * 1'000'000;
    const auto half = static_cast<__int128>(timestamp.denominator()) / 2;
    const auto rounded = scaled < 0 ? -((-scaled + half) / timestamp.denominator())
                                    : (scaled + half) / timestamp.denominator();
    // JS Number cannot represent integer values beyond 2^53 exactly.
    if (rounded > 9'007'199'254'740'991LL || rounded < -9'007'199'254'740'991LL)
        throw std::overflow_error("WebCodecs timestamp exceeds JS safe integer");
    return static_cast<std::int64_t>(rounded);
}

enum class BrowserPixelFormat : int { I420 = 0, NV12 = 1, BGRX = 2 };
enum class ColorMatrix { Unspecified, RGB, BT601, BT709, BT2020 };
enum class ColorRange { Unspecified, Full, Limited };

// Browser output layouts are copied byte-for-byte by the JS host. All
// representation and color conversion takes place in the C++ codec domain.
Bytes browser_frame_to_i420(const std::uint8_t* bytes, int size, int width, int height, int format,
                            ColorMatrix matrix, ColorRange range) {
    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    const auto cw = (w + 1) / 2, ch = (h + 1) / 2;
    const auto luma = w * h, chroma = cw * ch;
    const auto yuv_size = luma + 2 * chroma;
    const auto native_size = format == 2 ? luma * 4 : yuv_size;
    if (!bytes || size < 0 || native_size != static_cast<std::size_t>(size))
        throw std::invalid_argument("invalid WebCodecs decoded pixel layout/size");
    if (format == static_cast<int>(BrowserPixelFormat::I420))
        return Bytes(bytes, bytes + size);
    Bytes result(yuv_size);
    if (format == static_cast<int>(BrowserPixelFormat::NV12)) {
        std::copy_n(bytes, luma, result.data());
        for (std::size_t i = 0; i < chroma; ++i) {
            result[luma + i] = bytes[luma + i * 2];
            result[luma + chroma + i] = bytes[luma + i * 2 + 1];
        }
        return result;
    }
    if (format != static_cast<int>(BrowserPixelFormat::BGRX))
        throw std::invalid_argument("unsupported browser native pixel format");
    if (range == ColorRange::Unspecified ||
        (matrix != ColorMatrix::BT601 && matrix != ColorMatrix::BT709))
        throw std::invalid_argument("BGRX conversion requires known BT601/BT709 matrix and range");
    const auto kr = matrix == ColorMatrix::BT709 ? 0.2126 : 0.299;
    const auto kb = matrix == ColorMatrix::BT709 ? 0.0722 : 0.114;
    const auto kg = 1.0 - kr - kb;
    const bool full = range == ColorRange::Full;
    std::vector<double> u(chroma), v(chroma);
    std::vector<unsigned> count(chroma);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const auto i = (y * w + x) * 4;
            const auto b = bytes[i], g = bytes[i + 1], r = bytes[i + 2];
            const auto brightness = kr * r + kg * g + kb * b;
            const auto cell = (y / 2) * cw + (x / 2);
            result[y * w + x] = static_cast<std::uint8_t>(std::clamp(
                std::round(full ? brightness : 16 + brightness * (219.0 / 255.0)), 0.0, 255.0));
            u[cell] += (b - brightness) / (2 * (1 - kb));
            v[cell] += (r - brightness) / (2 * (1 - kr));
            ++count[cell];
        }
    }
    const auto scale = full ? 1.0 : 224.0 / 255.0;
    for (std::size_t i = 0; i < chroma; ++i) {
        result[luma + i] = static_cast<std::uint8_t>(
            std::clamp(std::round(128 + scale * u[i] / count[i]), 0.0, 255.0));
        result[luma + chroma + i] = static_cast<std::uint8_t>(
            std::clamp(std::round(128 + scale * v[i] / count[i]), 0.0, 255.0));
    }
    return result;
}

} // namespace

extern "C" {
EMSCRIPTEN_KEEPALIVE void mpds_wc_decoded(unsigned id, const std::uint8_t* bytes, int size,
                                          double timestamp, int width, int height, int format,
                                          int primaries, int transfer, int matrix, int range) {
    auto state = lookup(id);
    if (!state)
        return;
    try {
        if (size < 0 || !std::isfinite(timestamp) || std::trunc(timestamp) != timestamp ||
            std::abs(timestamp) > 9'007'199'254'740'991.0 || width <= 0 || height <= 0)
            throw std::runtime_error("invalid WebCodecs decoded frame");
        if (primaries < 0 || primaries > 3 || transfer < 0 || transfer > 5 || matrix < 0 ||
            matrix > 4 || range < 0 || range > 2)
            throw std::invalid_argument("invalid browser color metadata");
        const auto w = static_cast<std::uint64_t>(width);
        const auto h = static_cast<std::uint64_t>(height);
        const auto native_size = format == static_cast<int>(BrowserPixelFormat::BGRX)
                                     ? w * h * 4
                                     : w * h + 2 * ((w + 1) / 2) * ((h + 1) / 2);
        if (!bytes || native_size > INT32_MAX || native_size != static_cast<std::uint64_t>(size) ||
            format < 0 || format > static_cast<int>(BrowserPixelFormat::BGRX))
            throw std::invalid_argument("invalid native browser frame payload");
        const auto native_matrix = static_cast<ColorMatrix>(matrix);
        const auto native_range = static_cast<ColorRange>(range);
        if (format == static_cast<int>(BrowserPixelFormat::BGRX) &&
            (native_range == ColorRange::Unspecified ||
             (native_matrix != ColorMatrix::BT601 && native_matrix != ColorMatrix::BT709)))
            throw std::invalid_argument("BGRX conversion requires known matrix and range");
        const auto time = static_cast<std::int64_t>(timestamp);
        const auto it = state->submitted.find(time);
        if (it == state->submitted.end())
            throw std::runtime_error("decoded picture timestamp has no matching MPDS input");
        auto pts = it->second; // retain exact rational timestamp, not rounded microseconds
        state->submitted.erase(it);
        if (state->emit) {
            auto owned = std::make_shared<Bytes>(bytes, bytes + size);
            state->emit(VideoFrame(
                [owned, width, height, format, native_matrix, native_range] {
                    auto pixels = browser_frame_to_i420(
                        owned->data(), static_cast<int>(owned->size()), width, height, format,
                        native_matrix, native_range);
                    return image_from_i420(static_cast<std::uint32_t>(width),
                                           static_cast<std::uint32_t>(height),
                                           std::move(pixels));
                },
                static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), pts));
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
        state->error(error ? error : "unknown browser decoder failure");
    else if (auto state = lookup_encoder(id))
        state->error(error ? error : "unknown browser encoder failure");
}

EMSCRIPTEN_KEEPALIVE void mpds_wc_encoded_config(unsigned id, const std::uint8_t* avcc, int size) {
    auto state = lookup_encoder(id);
    if (!state)
        return;
    try {
        if (!avcc || size < 7 || avcc[0] != 1)
            throw std::runtime_error("WebCodecs encoder did not return valid avcC");
        // WebCodecs publishes the decoder configuration alongside encoded chunks.
        state->configured = true;
        if (state->emit) {
            constexpr char hex[] = "0123456789abcdef";
            std::string codec = "avc1.";
            for (int i = 1; i <= 3; ++i) {
                codec.push_back(hex[avcc[i] >> 4]);
                codec.push_back(hex[avcc[i] & 15]);
            }
            state->emit(VideoDecoderConfig{std::move(codec), Bytes(avcc, avcc + size),
                                           state->config.width, state->config.height});
        }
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
            throw std::runtime_error("invalid WebCodecs encoded packet");
        const auto time = static_cast<std::int64_t>(timestamp);
        const auto it = state->submitted.find(time);
        if (it == state->submitted.end())
            throw std::runtime_error("WebCodecs encoded packet timestamp has no matching input");
        const auto pts = it->second;
        const auto dts = state->decoding_clock.next_dts();
        state->submitted.erase(it);
        if (state->emit)
            state->emit(
                Packet{Bytes(bytes, bytes + size), pts, std::nullopt,
                                  key ? PacketType::Key : PacketType::Delta,
                                  dts});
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

static std::shared_ptr<WebCodecsCodecBackend<Packet, VideoFrame>> make_browser_decoder_session() {
    auto state = std::make_shared<BrowserDecoder>();
    state->id = next_id.fetch_add(1);
    if (!wc_create(state->id))
        throw std::runtime_error(
            "WebCodecs unavailable: install web/webcodecs.mjs and use a supported browser");
    registry.emplace(state->id, state);

    WebCodecsHost<Packet, VideoFrame> host;
    host.configure_input = [state](const VideoDecoderConfig& input) {
        if (input.description.size() > INT32_MAX)
            throw std::overflow_error("WebCodecs decoder configuration is too large");
        if (!wc_configure(state->id, input.codec.c_str(), input.description.data(),
                          static_cast<int>(input.description.size()), input.coded_width,
                          input.coded_height))
            throw std::runtime_error("WebCodecs VideoDecoder.configure failed");
    };
    host.submit = [state](const Packet& input,
                          std::function<void(CodecOutput<VideoFrame>)> emit) {
        if (input.data.size() > INT32_MAX)
            throw std::overflow_error("WebCodecs encoded frame is too large");
        const auto timestamp = to_microseconds(input.timestamp);
        auto [it, inserted] = state->submitted.emplace(timestamp, input.timestamp);
        if (!inserted)
            throw std::invalid_argument(
                "MPDS presentation timestamps collide at WebCodecs microsecond precision");
        state->emit = std::move(emit);
        if (!wc_decode(state->id, input.data.data(), static_cast<int>(input.data.size()),
                       static_cast<double>(timestamp), input.type == PacketType::Key)) {
            state->submitted.erase(it);
            throw std::runtime_error("WebCodecs VideoDecoder.decode failed");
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
make_browser_encoder_session(BrowserH264EncoderConfig config) {
    if (!config.width || !config.height || !config.bitrate || !config.framerate ||
        !config.keyframe_interval || config.width > 16'384 || config.height > 16'384)
        throw std::invalid_argument("invalid browser H.264 encoder dimensions or bitrate");
    auto state = std::make_shared<BrowserEncoder>();
    state->id = next_id.fetch_add(1);
    state->config = config;
    if (!wc_encoder_create(state->id, config.width, config.height, config.bitrate, config.framerate,
                           config.keyframe_interval, config.codec.c_str()))
        throw std::runtime_error("browser VideoEncoder unavailable or configure failed");
    encoder_registry.emplace(state->id, state);

    WebCodecsHost<EncoderInput, Packet> host;
    host.submit = [state](const EncoderInput& input,
                          std::function<void(CodecOutput<Packet>)> emit) {
        const auto width = state->config.width, height = state->config.height;
        const auto length = static_cast<std::uint64_t>(width) * height +
                            2 * static_cast<std::uint64_t>((width + 1) / 2) * ((height + 1) / 2);
        if (length > INT32_MAX)
            throw std::invalid_argument("browser H.264 encoder frame exceeds byte limit");
        if (input.frame.width() != width || input.frame.height() != height)
            throw std::invalid_argument("raw frame dimensions do not match encoder");
        Bytes packed = pack_i420(input.frame.image());
        if (packed.size() != length)
            throw std::invalid_argument("browser H.264 encoder expects packed I420 frame bytes");
        const auto time = to_microseconds(input.frame.timestamp);
        if (state->last_input_pts && time <= *state->last_input_pts)
            throw std::invalid_argument("browser H.264 encoder requires increasing PTS");
        auto [it, inserted] = state->submitted.emplace(time, input.frame.timestamp);
        if (!inserted)
            throw std::invalid_argument("browser H.264 encoder timestamp collision");
        state->decoding_clock.submit(input.frame.timestamp);
        state->emit = std::move(emit);
        // The explicit key-frame request supplements the backend GOP policy.
        const auto keyframe =
            input.options.key_frame || state->frames_submitted % state->config.keyframe_interval == 0;
        if (!wc_encoder_submit(state->id, packed.data(), static_cast<int>(packed.size()),
                               static_cast<double>(time), keyframe)) {
            state->submitted.erase(it);
            throw std::runtime_error("browser VideoEncoder.encode failed");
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

BrowserH264EncoderConfig browser_config(const VideoEncoderConfig& config,
                                       WebCodecsEncoderOptions options) {
    if (!config.codec.starts_with("avc1.") || !config.width || !config.height)
        throw std::invalid_argument("WebCodecs encoder requires valid H.264 dimensions");
    const auto bitrate = config.bitrate.value_or(1'000'000);
    const auto rate = config.framerate.value_or(30);
    if (!bitrate || bitrate > UINT32_MAX || !std::isfinite(rate) || rate <= 0)
        throw std::invalid_argument("unsupported WebCodecs bitrate/framerate");
    return {config.width, config.height, static_cast<std::uint32_t>(bitrate), rate,
            options.key_frame_interval, config.codec};
}

struct FlushTicket {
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

// The browser owns decoding and callback scheduling. Submissions are placed
// on the supplied serial dispatcher (not another codec worker) so native
// errors surface asynchronously and configure/packet/flush stay ordered.
struct DecoderState {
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
        if (session)
            session->interrupt();
        changed->signal();
    }
};

class BrowserVideoDecoder final : public VideoDecoder {
  public:
    explicit BrowserVideoDecoder(utils::Schedule init)
        : schedule_(std::move(init)), state_(std::make_shared<DecoderState>()) {
        if (!schedule_)
            throw std::invalid_argument("WebCodecs decoder requires a serial schedule");
    }
    ~BrowserVideoDecoder() override { close(); }
    CodecState state() const noexcept override { return state_->state; }
    std::size_t decode_queue_size() const noexcept override { return state_->queued; }

    void decode(VideoSample sample) override {
        auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (s->state == CodecState::Closed)
            throw std::logic_error("decoder is closed");
        if (!sample.config && !sample.packet)
            throw std::invalid_argument("empty video sample");
        if (sample.config) {
            if (!s->session) {
                s->session = make_browser_decoder_session();
                s->session->set_activity(s->changed);
            }
            s->state = CodecState::Configured;
            s->needs_key = true;
        }
        if (sample.packet) {
            if (s->state != CodecState::Configured)
                throw std::logic_error("decoder is not configured");
            if (s->needs_key && sample.packet->type != PacketType::Key)
                throw std::invalid_argument("decoder requires a key packet after configuration");
            if (sample.packet->duration && *sample.packet->duration < utils::Fraction{})
                throw std::invalid_argument("negative packet duration");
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
                s->fail(std::make_exception_ptr(std::runtime_error(
                    std::string("WebCodecs: ") + e.what())));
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
        while (auto output = s->session->drain())
            if (!s->threshold || output->buffer.timestamp >= *s->threshold)
                return std::move(output->buffer);
        return {};
    }

    utils::Task<void> wait_for_output() override {
        auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (!s->session)
            throw std::logic_error("decoder is not configured");
        const auto observed = s->changed->version();
        if (s->session->has_output())
            co_return;
        if (s->idle)
            co_await utils::schedule_on(schedule_);
        else
            co_await s->changed->wait(observed, schedule_);
        if (s->error)
            std::rethrow_exception(s->error);
    }

    utils::Task<void> flush() override {
        auto s = state_;
        if (s->error)
            std::rethrow_exception(s->error);
        if (!s->session)
            throw std::logic_error("decoder is not configured");
        s->needs_key = true;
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
                s->fail(std::make_exception_ptr(std::runtime_error(
                    std::string("WebCodecs: ") + e.what())));
            } catch (...) {
                s->fail(std::current_exception());
            }
            s->changed->signal();
        });
        return finish_session(std::move(s), std::move(session),
                              std::move(schedule), generation);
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
        if (s->session)
            s->session->interrupt();
        s->session.reset();
        s->state = CodecState::Closed;
        s->changed->signal();
    }
    void set_output_timestamp_threshold(std::optional<utils::Fraction> value) override {
        if (state_->state == CodecState::Closed)
            throw std::logic_error("decoder is closed");
        state_->threshold = value;
    }

  private:
    static utils::Task<void> finish_session(std::shared_ptr<DecoderState> s,
                                            std::shared_ptr<DecoderSession> session,
                                            utils::Schedule schedule,
                                            std::uint64_t generation) {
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
    }
    utils::Schedule schedule_;
    std::shared_ptr<DecoderState> state_;
};

// WebCodecs' encoder is asynchronous. A small browser-only command queue is
// needed for the *boundary* between old and new VideoEncoder configurations:
// wait for native flush before replacing the instance, then submit later frames.
// The browser remains responsible for actual encode scheduling and B-frames.
struct EncoderState {
    using Command = std::variant<EncoderInput, VideoEncoderConfig,
                                 std::shared_ptr<FlushTicket>>;
    utils::Schedule schedule;
    WebCodecsEncoderOptions options;
    std::shared_ptr<EncoderSession> session;
    std::shared_ptr<utils::AsyncEvent> activity = std::make_shared<utils::AsyncEvent>();
    std::shared_ptr<utils::AsyncEvent> outputs_changed = std::make_shared<utils::AsyncEvent>();
    std::deque<Command> commands;
    std::deque<VideoSample> outputs;
    std::shared_ptr<FlushTicket> barrier;
    std::optional<VideoEncoderConfig> change;
    std::optional<VideoDecoderConfig> emitted;
    VideoEncoderConfig accepted;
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
                        auto next = make_browser_encoder_session(browser_config(*s->change, s->options));
                        next->set_activity(s->activity);
                        s->session = std::move(next);
                        s->new_epoch = true;
                        s->change.reset();
                    } else {
                        s->session->resume();
                        s->idle = true;
                    }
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
                } else if (auto* config = std::get_if<VideoEncoderConfig>(&command)) {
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

class BrowserVideoEncoder final : public VideoEncoder {
  public:
    BrowserVideoEncoder(utils::Schedule init, WebCodecsEncoderOptions options)
        : state_(std::make_shared<EncoderState>()) {
        schedule_ = std::move(init);
        options_ = options;
        state_->schedule = schedule_;
        state_->options = options_;
        if (!state_->schedule)
            throw std::invalid_argument("WebCodecs encoder requires a serial schedule");
    }
    ~BrowserVideoEncoder() override { close(); }
    CodecState state() const noexcept override { return state_->state; }
    std::size_t encode_queue_size() const noexcept override { return state_->queued; }

    void configure(VideoEncoderConfig config) override {
        auto& s = *state_;
        if (s.state == CodecState::Closed)
            throw std::logic_error("encoder is closed");
        const auto browser = browser_config(config, s.options);
        if (s.state == CodecState::Unconfigured) {
            s.session = make_browser_encoder_session(browser);
            s.session->set_activity(s.activity);
            s.state = CodecState::Configured;
            worker_ = std::make_unique<utils::Task<void>>(run_encoder(state_));
            worker_->start();
        } else {
            s.commands.emplace_back(config);
            s.activity->signal();
        }
        s.accepted = std::move(config);
    }

    void encode(VideoFrame frame, VideoEncoderEncodeOptions options) override {
        auto& s = *state_;
        if (s.error)
            std::rethrow_exception(s.error);
        if (s.state != CodecState::Configured)
            throw std::logic_error("encoder is not configured");
        if (frame.width() != s.accepted.width || frame.height() != s.accepted.height)
            throw std::invalid_argument("frame dimensions do not match encoder configuration");
        if (frame.duration && *frame.duration < utils::Fraction{})
            throw std::invalid_argument("negative frame duration");
        s.commands.emplace_back(EncoderInput{std::move(frame), options});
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
        s->activity->signal();
        return wait_ticket(ticket, s->schedule);
    }
    void reset() override {
        if (state_->state == CodecState::Closed)
            throw std::logic_error("encoder is closed");
        worker_.reset();
        state_->abort(std::make_exception_ptr(std::runtime_error("codec operation aborted")));
        state_ = std::make_shared<EncoderState>();
        state_->schedule = schedule_;
        state_->options = options_;
    }
    void close() noexcept override {
        if (state_->state == CodecState::Closed)
            return;
        worker_.reset();
        state_->abort(std::make_exception_ptr(std::runtime_error("codec operation aborted")));
    }
  private:
    std::shared_ptr<EncoderState> state_;
    std::unique_ptr<utils::Task<void>> worker_;
    utils::Schedule schedule_;
    WebCodecsEncoderOptions options_;
};
} // namespace

std::unique_ptr<VideoDecoder> make_webcodecs_decoder(utils::Schedule init) {
    return std::make_unique<BrowserVideoDecoder>(std::move(init));
}

std::unique_ptr<VideoEncoder> make_webcodecs_encoder(utils::Schedule init,
                                                     WebCodecsEncoderOptions options) {
    return std::make_unique<BrowserVideoEncoder>(std::move(init), options);
}

} // namespace mpds::av
#endif // __EMSCRIPTEN__
