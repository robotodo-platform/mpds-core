// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/image.hpp"
#include <gst/video/video.h>
#include <memory>

namespace mpds::codecs::detail {

// The decoded GstSample retains its native allocation, including CUDA/NVMM.
// Nothing is mapped or copied by image construction or destruction.
class GStreamerImage final : public Image {
  public:
    GStreamerImage(std::shared_ptr<GstSample> sample, GstVideoInfo info, ImageFormat format)
        : sample_(std::move(sample)), info_(info), format_(format) {}

    ImageFormat format() const noexcept override {
        return format_;
    }

    std::uint32_t width() const noexcept override {
        return GST_VIDEO_INFO_WIDTH(&info_);
    }

    std::uint32_t height() const noexcept override {
        return GST_VIDEO_INFO_HEIGHT(&info_);
    }

    std::shared_ptr<const Tensor> to_tensor() const override;
    std::vector<std::shared_ptr<const Tensor>> planes() const override;
    std::shared_ptr<const Image> reformat(ImageFormat target) const override;

  private:
    friend GstSample* native_image_sample(const Image&) noexcept;
    std::shared_ptr<GstSample> sample_;
    GstVideoInfo info_;
    ImageFormat format_;
};

// Backend-private native handoff, retaining the sample's memory and caps.
// No native getters are exposed on GStreamerImage.
inline GstSample* native_image_sample(const Image& image) noexcept {
    const auto* native = dynamic_cast<const GStreamerImage*>(&image);
    return native ? native->sample_.get() : nullptr;
}

} // namespace mpds::codecs::detail
