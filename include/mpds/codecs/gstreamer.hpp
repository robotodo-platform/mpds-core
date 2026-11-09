#pragma once

#include "mpds/codecs/av_codec.hpp"
#include <any>
#include <concepts>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mpds::av {

// Opaque, explicitly shared CUDA device context. Independent codec sessions
// may refer to one owner without imposing GPU lifetime policy on Dataset.
// Available when mpds-core was built with GStreamer's CUDA support.
struct GStreamerCudaContext;
std::shared_ptr<GStreamerCudaContext> make_gstreamer_cuda_context(unsigned int device_id = 0);

// The property value is kept typed until GStreamer validates it against the
// selected element's GParamSpec. In particular, string literals remain strings.
class GStreamerProperty {
  public:
    std::variant<std::int64_t, bool, double, std::string> value;

    GStreamerProperty(int v) : value(static_cast<std::int64_t>(v)) {}

    GStreamerProperty(std::int64_t v) : value(v) {}

    GStreamerProperty(bool v) : value(v) {}

    GStreamerProperty(double v) : value(v) {}

    GStreamerProperty(std::string v) : value(std::move(v)) {}

    GStreamerProperty(const char* v) : value(std::string(v)) {}
};

using GStreamerProperties = std::vector<std::pair<std::string, GStreamerProperty>>;

// Backend-specific controls. The backend owns pipeline assembly, caps,
// parser/color-conversion elements, and plugin property interpretation.
struct GStreamerEncoderOptions {
    GStreamerProperties properties;
    std::optional<Device> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
    // Optional encoder-side raw format, independently of the image input format.
    std::string pixel_format; // I420 or NV12
};

struct GStreamerDecoderOptions {
    GStreamerProperties properties;
    std::optional<Device> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
};

// Empty plugin selects the backend default based on the stream configuration.
// Factories construct unconfigured codecs. GStreamer owns plugin validation.
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(std::string_view plugin,
                                                     GStreamerDecoderOptions options,
                                                     utils::Schedule schedule);
std::unique_ptr<VideoEncoder> make_gstreamer_encoder(std::string_view plugin,
                                                     GStreamerEncoderOptions options,
                                                     utils::Schedule schedule);

// Accept Dataset's opaque backend options without interpreting them in Dataset.
// Constrained templates retain aggregate option syntax at direct backend call sites.
template <typename Options>
    requires std::same_as<std::remove_cvref_t<Options>, std::any>
std::unique_ptr<VideoEncoder> make_gstreamer_encoder(std::string_view plugin, Options&& options,
                                                     utils::Schedule schedule) {
    try {
        return make_gstreamer_encoder(plugin,
                                      options.has_value() ? std::any_cast<GStreamerEncoderOptions>(
                                                                std::forward<Options>(options))
                                                          : GStreamerEncoderOptions{},
                                      std::move(schedule));
    } catch (const std::bad_any_cast&) {
        throw std::invalid_argument("GStreamer encoder options have the wrong type");
    }
}

template <typename Options>
    requires std::same_as<std::remove_cvref_t<Options>, std::any>
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(std::string_view plugin, Options&& options,
                                                     utils::Schedule schedule) {
    try {
        return make_gstreamer_decoder(plugin,
                                      options.has_value() ? std::any_cast<GStreamerDecoderOptions>(
                                                                std::forward<Options>(options))
                                                          : GStreamerDecoderOptions{},
                                      std::move(schedule));
    } catch (const std::bad_any_cast&) {
        throw std::invalid_argument("GStreamer decoder options have the wrong type");
    }
}

} // namespace mpds::av
