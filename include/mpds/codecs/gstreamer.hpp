#pragma once

#include "mpds/codecs/av_codec.hpp"
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mpds::av {

// Opaque, explicitly shared CUDA device context. Independent codec sessions
// may refer to one owner without imposing GPU lifetime policy on Dataset.
// Available when mpds-core was built with GStreamer's CUDA support.
struct GStreamerCudaContext;
std::shared_ptr<GStreamerCudaContext> make_gstreamer_cuda_context(unsigned int device_id = 0);

// Optional advanced controls. The backend owns pipeline assembly, caps, and
// parser/color-conversion elements. Common bitrate/framerate/size settings
// belong to VideoEncoderConfig, not these options.
struct GStreamerEncoderOptions {
    std::string plugin; // Empty selects a software encoder for the codec.
    std::vector<std::pair<std::string, int>> properties;
    PixelFormat input_format = PixelFormat::YUV420P;
    std::optional<unsigned> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
};

struct GStreamerDecoderOptions {
    std::string plugin; // Empty selects the software decoder for the codec.
    std::vector<std::pair<std::string, int>> properties;
    bool direct_input = true;
    std::optional<unsigned> device;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
};

// Factories construct unconfigured codecs. GStreamer graph construction stays
// entirely inside the backend.
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(
    utils::Schedule schedule, GStreamerDecoderOptions options = {});
std::unique_ptr<VideoEncoder> make_gstreamer_encoder(
    utils::Schedule schedule, GStreamerEncoderOptions options = {});

} // namespace mpds::av
