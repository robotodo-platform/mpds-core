#pragma once

#include "mpds/codecs/gstreamer.hpp"
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mpds::av::detail {

// GStreamer graph construction is private to this backend.
struct GStreamerCaps {
    std::string media_type;
    std::vector<std::pair<std::string, std::string>> strings;
    std::vector<std::pair<std::string, int>> integers;
    std::optional<std::pair<int, int>> framerate;
    std::optional<std::string> memory_feature;
};

struct GStreamerElement {
    std::string factory;
    GStreamerProperties properties;
    std::optional<GStreamerCaps> output_caps;
};

enum class GStreamerInputMode { Queued, Direct };

struct GStreamerPipeline {
    GStreamerCaps input_caps;
    std::vector<GStreamerElement> elements;
    std::optional<GStreamerCaps> output_caps;
    GStreamerInputMode input_mode = GStreamerInputMode::Queued;
    std::shared_ptr<GStreamerCudaContext> cuda_context;
};

// Private graph injection retained for backend integration/stress tests only.
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init);
std::unique_ptr<VideoEncoder> make_gstreamer_encoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init);

} // namespace mpds::av::detail
