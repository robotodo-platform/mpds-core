#include "mpds/codecs/av_codec.hpp"

#ifdef __EMSCRIPTEN__
#include "mpds/codecs/webcodecs.hpp"
#elif defined(MPDS_WITH_GSTREAMER)
#include "mpds/codecs/gstreamer.hpp"
#endif

#include <stdexcept>

namespace mpds::av {
namespace {

template <typename Options> Options backend_options(const std::any& value) {
    if (!value.has_value())
        return {};
    const auto* options = std::any_cast<Options>(&value);
    if (!options)
        throw std::invalid_argument("codec options do not match selected backend");
    return *options;
}

} // namespace

std::unique_ptr<VideoEncoder> make_video_encoder(std::string_view selector, std::any options,
                                                utils::Schedule schedule) {
    if (selector.empty()) {
#ifdef __EMSCRIPTEN__
        return make_webcodecs_encoder(std::move(schedule),
                                      backend_options<WebCodecsEncoderOptions>(options));
#elif defined(MPDS_WITH_GSTREAMER)
        return make_gstreamer_encoder({}, backend_options<GStreamerEncoderOptions>(options),
                                      std::move(schedule));
#else
        throw std::runtime_error("mpds-core was built without a video codec backend");
#endif
    }

    constexpr std::string_view prefix = "gstreamer:";
    if (selector.starts_with(prefix)) {
        const auto plugin = selector.substr(prefix.size());
        if (plugin.empty())
            throw std::invalid_argument("GStreamer encoder name is empty");
#ifdef MPDS_WITH_GSTREAMER
        return make_gstreamer_encoder(plugin, backend_options<GStreamerEncoderOptions>(options),
                                      std::move(schedule));
#else
        throw std::invalid_argument("GStreamer encoder is not available on this platform");
#endif
    }
    throw std::invalid_argument("unsupported video encoder: " + std::string(selector));
}

std::unique_ptr<VideoDecoder> make_video_decoder(std::string_view selector, std::any options,
                                                utils::Schedule schedule) {
    if (selector.empty()) {
#ifdef __EMSCRIPTEN__
        return make_webcodecs_decoder(std::move(schedule),
                                      backend_options<WebCodecsDecoderOptions>(options));
#elif defined(MPDS_WITH_GSTREAMER)
        return make_gstreamer_decoder({}, backend_options<GStreamerDecoderOptions>(options),
                                      std::move(schedule));
#else
        throw std::runtime_error("mpds-core was built without a video codec backend");
#endif
    }

    constexpr std::string_view prefix = "gstreamer:";
    if (selector.starts_with(prefix)) {
        const auto plugin = selector.substr(prefix.size());
        if (plugin.empty())
            throw std::invalid_argument("GStreamer decoder name is empty");
#ifdef MPDS_WITH_GSTREAMER
        return make_gstreamer_decoder(plugin, backend_options<GStreamerDecoderOptions>(options),
                                      std::move(schedule));
#else
        throw std::invalid_argument("GStreamer decoder is not available on this platform");
#endif
    }
    throw std::invalid_argument("unsupported video decoder: " + std::string(selector));
}

} // namespace mpds::av
