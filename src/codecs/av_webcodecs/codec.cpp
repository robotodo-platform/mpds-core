#include "../av_common/codec.hpp"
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
using detail::CodecTransport;
using detail::TransportBuffer;

namespace {

using CodecOutput = std::variant<TransportBuffer, CodecParameters>;

struct WebCodecsHost {
    std::function<void(const TransportBuffer&, std::function<void(CodecOutput)>)> submit;
    std::function<void(std::function<void()>)> flush;
    std::function<CodecParameters(const CodecParameters&)> configure_input;
    std::function<void(std::function<void(std::string)>)> on_error;
};

class WebCodecsCodecBackend final : public CodecTransport {
  public:
    explicit WebCodecsCodecBackend(WebCodecsHost host) : host_(std::move(host)) {
        if (!host_.submit || !host_.flush)
            throw std::invalid_argument("incomplete WebCodecs host");
        attach_error_handler();
    }

    void submit(TransportBuffer input) override {
        check_failed();
        if (finishing_)
            throw std::logic_error("submit after finish");
        std::weak_ptr<State> weak = state_;
        auto activity = activity_signal();
        try {
            host_.submit(input, [weak, activity](CodecOutput output) {
                if (auto state = weak.lock()) {
                    {
                        std::lock_guard lock(state->mutex);
                        if (auto* packet = std::get_if<TransportBuffer>(&output))
                            state->outputs.push_back(std::move(*packet));
                        else
                            state->description = std::move(std::get<CodecParameters>(output));
                    }
                    if (auto signal = activity.lock())
                        signal->signal();
                }
            });
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

    std::optional<TransportBuffer> drain() override {
        check_failed();
        std::lock_guard lock(state_->mutex);
        if (state_->outputs.empty())
            return std::nullopt;
        auto result = std::move(state_->outputs.front());
        state_->outputs.pop_front();
        return result;
    }

    void finish() override {
        check_failed();
        if (finishing_)
            return;
        finishing_ = true;
        std::weak_ptr<State> weak = state_;
        auto activity = activity_signal();
        try {
            host_.flush([weak, activity] {
                if (auto state = weak.lock()) {
                    {
                        std::lock_guard lock(state->mutex);
                        state->flushed = true;
                    }
                    if (auto signal = activity.lock())
                        signal->signal();
                }
            });
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

    bool drained() const override {
        check_failed();
        std::lock_guard lock(state_->mutex);
        return finishing_ && state_->flushed && state_->outputs.empty();
    }

    std::optional<CodecParameters> output_parameters() const override {
        check_failed();
        std::lock_guard lock(state_->mutex);
        return state_->description;
    }

    CodecParameters configure_input(const CodecParameters& source) override {
        check_failed();
        if (!host_.configure_input)
            throw std::logic_error("encoder transport cannot configure a decoder");
        CodecParameters expected;
        try {
            expected = host_.configure_input(source);
        } catch (...) {
            failed_ = true;
            throw;
        }
        if (expected.codec != source.codec) {
            failed_ = true; // The host may have configured itself before reporting the mismatch.
            throw std::invalid_argument("WebCodecs decoder codec mismatch");
        }
        return expected;
    }

  private:
    struct State {
        std::mutex mutex;
        std::deque<TransportBuffer> outputs;
        bool flushed = false;
        std::optional<CodecParameters> description;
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
        auto activity = activity_signal();
        host_.on_error([weak, activity](std::string error) {
            if (auto state = weak.lock()) {
                {
                    std::lock_guard lock(state->mutex);
                    state->error = std::move(error);
                }
                if (auto signal = activity.lock())
                    signal->signal();
            }
        });
    }

    WebCodecsHost host_;
    std::shared_ptr<State> state_ = std::make_shared<State>();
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
    bool image_output = false;
    std::unordered_map<std::int64_t, utils::Fraction> submitted;
    std::function<void(CodecOutput)> emit;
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
    std::function<void(CodecOutput)> emit;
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

// Emscripten's main-thread WebCodecs callbacks and CodecTransport calls run on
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
            TransportBuffer output;
            output.pts = pts;
            if (state->image_output) {
                auto owned = std::make_shared<Bytes>(bytes, bytes + size);
                output.frame.emplace(
                    [owned, width, height, format, native_matrix, native_range] {
                        auto pixels = browser_frame_to_i420(
                            owned->data(), static_cast<int>(owned->size()), width, height, format,
                            native_matrix, native_range);
                        return image_from_i420(static_cast<std::uint32_t>(width),
                                               static_cast<std::uint32_t>(height),
                                               std::move(pixels));
                    },
                    static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
                    output.pts, output.duration);
            } else {
                output.data = browser_frame_to_i420(bytes, size, width, height, format,
                                                    native_matrix, native_range);
            }
            state->emit(std::move(output));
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
        // CodecTransport can publish updated CodecParameters in its output
        // stream. Whether a particular container can persist multiple
        // sample descriptions is a separate container concern.
        state->configured = true;
        if (state->emit)
            state->emit(CodecParameters{CodecId::H264, Bytes(avcc, avcc + size),
                                        BitstreamFormat::LengthPrefixedNAL, state->config.width,
                                        state->config.height});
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
                TransportBuffer{Bytes(bytes, bytes + size), pts, dts, std::nullopt, key != 0});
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

static std::unique_ptr<CodecTransport> make_browser_decoder_session(bool image_output) {
    auto state = std::make_shared<BrowserDecoder>();
    state->image_output = image_output;
    state->id = next_id.fetch_add(1);
    if (!wc_create(state->id))
        throw std::runtime_error(
            "WebCodecs unavailable: install web/webcodecs.mjs and use a supported browser");
    registry.emplace(state->id, state);

    WebCodecsHost host;
    host.configure_input = [state](const CodecParameters& input) {
        const auto codec = decoder_config(input).codec;
        if (input.extradata.size() > INT32_MAX)
            throw std::overflow_error("WebCodecs decoder configuration is too large");
        if (!wc_configure(state->id, codec.c_str(), input.extradata.data(),
                          static_cast<int>(input.extradata.size()), input.width, input.height))
            throw std::runtime_error("WebCodecs VideoDecoder.configure failed");
        return input;
    };
    host.submit = [state](const TransportBuffer& input, std::function<void(CodecOutput)> emit) {
        if (input.data.size() > INT32_MAX)
            throw std::overflow_error("WebCodecs encoded frame is too large");
        const auto timestamp = to_microseconds(input.pts);
        auto [it, inserted] = state->submitted.emplace(timestamp, input.pts);
        if (!inserted)
            throw std::invalid_argument(
                "MPDS presentation timestamps collide at WebCodecs microsecond precision");
        state->emit = std::move(emit);
        if (!wc_decode(state->id, input.data.data(), static_cast<int>(input.data.size()),
                       static_cast<double>(timestamp), input.keyframe)) {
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
    return std::make_unique<WebCodecsCodecBackend>(std::move(host));
}

static std::unique_ptr<CodecTransport>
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

    WebCodecsHost host;
    host.submit = [state](const TransportBuffer& input, std::function<void(CodecOutput)> emit) {
        const auto width = state->config.width, height = state->config.height;
        const auto length = static_cast<std::uint64_t>(width) * height +
                            2 * static_cast<std::uint64_t>((width + 1) / 2) * ((height + 1) / 2);
        if (length > INT32_MAX)
            throw std::invalid_argument("browser H.264 encoder frame exceeds byte limit");
        Bytes packed;
        const Bytes* source = &input.data;
        if (input.frame && !input.image) {
            if (input.frame->width() != width || input.frame->height() != height)
                throw std::invalid_argument("raw frame dimensions do not match encoder");
            packed = pack_i420(input.frame->image());
            source = &packed;
        } else if (input.image) {
            if (!input.data.empty())
                throw std::invalid_argument("raw Image and bytes cannot both be supplied");
            if (input.image->width() != width || input.image->height() != height)
                throw std::invalid_argument("raw Image dimensions do not match encoder");
            packed = pack_i420(*input.image);
            source = &packed;
        }
        if (source->size() != length)
            throw std::invalid_argument("browser H.264 encoder expects packed I420 frame bytes");
        const auto time = to_microseconds(input.pts);
        if (state->last_input_pts && time <= *state->last_input_pts)
            throw std::invalid_argument("browser H.264 encoder requires increasing PTS");
        auto [it, inserted] = state->submitted.emplace(time, input.pts);
        if (!inserted)
            throw std::invalid_argument("browser H.264 encoder timestamp collision");
        state->decoding_clock.submit(input.pts);
        state->emit = std::move(emit);
        // Dataset submits all serialized samples with the generic
        // TransportBuffer::keyframe default. GOP policy belongs to the codec,
        // not Dataset; do not accidentally encode every frame as an IDR.
        const auto keyframe =
            input.keyframe || state->frames_submitted % state->config.keyframe_interval == 0;
        if (!wc_encoder_submit(state->id, source->data(), static_cast<int>(source->size()),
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
    return std::make_unique<WebCodecsCodecBackend>(std::move(host));
}

std::unique_ptr<VideoDecoder> make_webcodecs_decoder(VideoDecoderInit init) {
    return detail::make_video_decoder(std::move(init),
                                      [] { return make_browser_decoder_session(true); });
}

std::unique_ptr<VideoEncoder> make_webcodecs_encoder(VideoEncoderInit init,
                                                     WebCodecsEncoderOptions options) {
    return detail::make_video_encoder(std::move(init), [options](const VideoEncoderConfig& config) {
        if (!config.codec.starts_with("avc1."))
            throw std::invalid_argument("WebCodecs encoder currently supports H.264 only");
        const auto bitrate = config.bitrate.value_or(1'000'000);
        const auto rate = config.framerate.value_or(30);
        if (!std::isfinite(rate) || rate <= 0 || bitrate > UINT32_MAX)
            throw std::invalid_argument("unsupported WebCodecs encoder bitrate/framerate");
        return make_browser_encoder_session({config.width, config.height,
                                             static_cast<std::uint32_t>(bitrate), rate,
                                             options.key_frame_interval, config.codec});
    });
}

} // namespace mpds::av
#endif // __EMSCRIPTEN__
