#pragma once

#include "mpds/codecs/av_codec.hpp"
#include <memory>
#include <optional>
#include <string>
#include <string_view>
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

// Optional advanced controls. The backend owns pipeline assembly, caps, and
// parser/color-conversion elements. Common bitrate/framerate/size settings
// belong to VideoEncoderConfig, not these options.
struct GStreamerEncoderOptions {
    GStreamerProperties properties;
    std::optional<Device> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
    // Optional encoder-side raw format, independently of the image input format.
    std::string pixel_format; // I420 or NV12
};

struct GStreamerDecoderOptions {
    GStreamerProperties properties;
    bool direct_input = true;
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

} // namespace mpds::av
