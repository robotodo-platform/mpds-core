#pragma once

#include "mpds/codecs/av_codec.hpp"
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mpds::av {

// GStreamer pipeline construction uses element factories and typed caps,
// rather than interpreting a pipeline or caps description string.
struct GStreamerCaps {
    std::string media_type;
    std::vector<std::pair<std::string, std::string>> strings;
    std::vector<std::pair<std::string, int>> integers;
    std::optional<std::pair<int, int>> framerate;
    // Optional single caps feature, e.g. "memory:NVMM" on Jetson.
    std::optional<std::string> memory_feature;
};

struct GStreamerElement {
    std::string factory;
    // Supports integer, unsigned-integer, boolean, enumeration and flags GObject properties.
    std::vector<std::pair<std::string, int>> properties;
    // Caps immediately after this element, used for typed intermediate
    // memory domains (e.g. nvvidconv -> memory:NVMM -> nvv4l2h264enc).
    std::optional<GStreamerCaps> output_caps;
};

// Direct input runs the downstream decoder chain on the submitting thread.
// Queued input retains appsrc's separate streaming task, which may be needed
// for hardware codecs or pipelines with their own streaming requirements.
enum class GStreamerInputMode { Queued, Direct };

// Opaque, explicitly shared CUDA device context. Independent codec sessions
// may refer to one owner without imposing GPU lifetime policy on Dataset.
// Available when mpds-core was built with GStreamer's CUDA support.
struct GStreamerCudaContext;
std::shared_ptr<GStreamerCudaContext> make_gstreamer_cuda_context(unsigned int device_id = 0);

struct GStreamerPipeline {
    GStreamerCaps input_caps;
    std::vector<GStreamerElement> elements;
    std::optional<GStreamerCaps> output_caps;
    GStreamerInputMode input_mode = GStreamerInputMode::Queued;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
};

// Factories construct unconfigured codecs. Configure before decode/encode.
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(GStreamerPipeline pipeline,
                                                     VideoDecoderInit init);
std::unique_ptr<VideoEncoder> make_gstreamer_encoder(GStreamerPipeline pipeline,
                                                     VideoEncoderInit init);

} // namespace mpds::av
