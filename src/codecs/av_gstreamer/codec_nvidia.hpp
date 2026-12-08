// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "pipeline.hpp"
#include <deque>
#include <gst/gst.h>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace mpds::codecs::detail {

bool is_nvidia_factory(std::string_view factory);
std::string select_nvidia_device_plugin(std::string plugin, int device);
bool append_nvidia_encoder(GStreamerPipeline& pipeline, const std::string& plugin,
                           const GStreamerEncoderOptions& options, ImageFormat input_format);
bool append_nvidia_decoder(GStreamerPipeline& pipeline, const std::string& plugin,
                           const GStreamerDecoderOptions& options);

// NVIDIA H.264/H.265 encoders do not supply reliable DTS for reordered VFR
// input. Reconstruct it from the exact input timeline before the parser,
// using the configured B-frame count as the reorder bound.
class NvidiaDtsReconstructor {
  public:
    // Returns nullptr for elements that do not require reconstruction.
    // Call after configuring properties, before transitioning to PLAYING.
    static std::unique_ptr<NvidiaDtsReconstructor> install(GstElement* element);

    void submit(GstClockTime pts, utils::Fraction exact_pts);
    utils::Fraction receive(GstClockTime pts, std::optional<utils::Fraction> transport_dts);
    void finish();

  private:
    explicit NvidiaDtsReconstructor(unsigned reorder);
    void adjust_segment(GstPadProbeInfo* info);
    void reconstruct(GstPadProbeInfo* info);

    struct Output {
        GstClockTime pts;
        utils::Fraction dts;
    };

    const unsigned reorder_;
    GstSegment encoder_segment_{};
    GstSegment parser_segment_{};
    GstClockTime segment_shift_ = 0;
    std::mutex mutex_;
    std::optional<utils::Fraction> first_input_;
    std::optional<utils::Fraction> last_input_;
    std::optional<utils::Fraction> input_interval_;
    std::optional<utils::Fraction> last_dts_;
    std::vector<utils::Fraction> window_;
    std::map<GstClockTime, utils::Fraction> pending_;
    std::deque<Output> output_;
};

} // namespace mpds::codecs::detail
