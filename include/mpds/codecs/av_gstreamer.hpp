#pragma once

#include "mpds/codecs/common.hpp"
#include "mpds/device.hpp"
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace mpds::codecs {

// Opaque, explicitly shared CUDA device context. Independent codec sessions
// may refer to one owner without imposing GPU lifetime policy on Dataset.
// Available when mpds-core was built with GStreamer's CUDA support.
struct GStreamerCudaContext;
std::shared_ptr<GStreamerCudaContext> make_gstreamer_cuda_context(unsigned int device_id = 0);

// Backend-specific controls. The backend owns pipeline assembly, caps,
// parser/color-conversion elements, and plugin property interpretation.
struct GStreamerEncoderOptions {
    // Values use GStreamer's serialized GValue syntax for the selected plugin.
    std::map<std::string, std::string> properties;
    std::optional<Device> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
    // Optional encoder-side raw format, independently of the image input format.
    std::string pixel_format; // I420 or NV12
};

struct GStreamerDecoderOptions {
    // Values use GStreamer's serialized GValue syntax for the selected plugin.
    std::map<std::string, std::string> properties;
    std::optional<Device> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
};

// Empty plugin selects the backend default based on the stream configuration.
// Factories construct unconfigured codecs. GStreamer owns plugin validation.
// Without an explicit schedule, the backend supplies deferred dispatch.
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(std::string_view plugin,
                                                     GStreamerDecoderOptions options = {},
                                                     utils::Schedule schedule = {});
std::unique_ptr<VideoEncoder> make_gstreamer_encoder(std::string_view plugin,
                                                     GStreamerEncoderOptions options = {},
                                                     utils::Schedule schedule = {});

} // namespace mpds::codecs
