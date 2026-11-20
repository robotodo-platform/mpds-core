// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/codecs/av_gstreamer.hpp"
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mpds::codecs::detail {

// GStreamer graph construction is private to this backend.
struct GStreamerCaps {
    std::string media_type{};
    std::vector<std::pair<std::string, std::string>> strings{};
    std::vector<std::pair<std::string, int>> integers{};
    std::vector<std::pair<std::string, bool>> booleans{};
    std::optional<std::pair<int, int>> framerate{};
    std::optional<std::string> memory_feature{};
};

struct GStreamerElement {
    std::string factory{};
    std::map<std::string, std::string> properties{};
    std::optional<GStreamerCaps> output_caps{};
};

struct GStreamerPipeline {
    GStreamerCaps input_caps{};
    std::vector<GStreamerElement> elements{};
    std::optional<GStreamerCaps> output_caps{};
    std::shared_ptr<GStreamerCudaContext> cuda_context{};
};

// Private graph injection retained for backend integration/stress tests only.
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init);
std::unique_ptr<VideoEncoder> make_gstreamer_encoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init);

} // namespace mpds::codecs::detail
