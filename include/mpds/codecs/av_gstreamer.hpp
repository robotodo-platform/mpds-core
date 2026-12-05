// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/codecs/common.hpp"
#include "mpds/device.hpp"
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace mpds {
class DatasetCodecRegistry;
}

namespace mpds::codecs {

// Register this module's implementations and datatype defaults.
void register_av_gstreamer(DatasetCodecRegistry& registry);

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
    std::optional<DeviceSpec> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
    // Optional encoder-side raw format, independently of the image input format.
    // When absent, GStreamer negotiates the encoder input format.
    std::optional<std::string> pixel_format;
    // Optional caller-supplied nominal rate; absent means variable/unspecified.
    std::optional<std::pair<int, int>> framerate;
};

struct GStreamerDecoderOptions {
    // Values use GStreamer's serialized GValue syntax for the selected plugin.
    std::map<std::string, std::string> properties;
    std::optional<DeviceSpec> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
};

// Factories construct unconfigured codecs. GStreamer owns plugin validation.
// Without an explicit schedule, the backend supplies deferred dispatch.
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(std::string_view plugin,
                                                     GStreamerDecoderOptions options = {},
                                                     utils::Schedule schedule = {});
std::unique_ptr<VideoEncoder> make_gstreamer_encoder(std::string_view plugin,
                                                     GStreamerEncoderOptions options = {},
                                                     utils::Schedule schedule = {});

} // namespace mpds::codecs
