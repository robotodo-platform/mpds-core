// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/image.hpp"
#include <memory>
#include <span>

namespace mpds::codecs::detail {

// Browser frames retain the RGBA bytes supplied by the WebCodecs host.
class WebCodecsImage final : public Image {
  public:
    WebCodecsImage(std::shared_ptr<std::vector<std::uint8_t>> pixels, std::uint32_t width,
                   std::uint32_t height, ImageFormat format)
        : pixels_(std::move(pixels)), width_(width), height_(height), format_(format) {}

    ImageFormat format() const noexcept override {
        return format_;
    }

    std::uint32_t width() const noexcept override {
        return width_;
    }

    std::uint32_t height() const noexcept override {
        return height_;
    }

    std::shared_ptr<const Tensor> to_tensor() const override;
    std::shared_ptr<const Image> reformat(ImageFormat target) const override;

    std::span<const std::uint8_t> rgba_bytes() const noexcept {
        return *pixels_;
    }

  private:
    std::shared_ptr<std::vector<std::uint8_t>> pixels_;
    std::uint32_t width_, height_;
    ImageFormat format_;
};

} // namespace mpds::codecs::detail
