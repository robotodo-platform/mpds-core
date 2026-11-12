#pragma once

#include "mpds/datatypes/image.hpp"
#include <memory>
#include <span>

namespace mpds::codecs::detail {

// Browser frames retain the RGBA bytes supplied by the WebCodecs host.
class WebCodecsImage final : public Image {
  public:
    WebCodecsImage(std::shared_ptr<Bytes> pixels, std::uint32_t width, std::uint32_t height,
                   PixelFormat format)
        : pixels_(std::move(pixels)), width_(width), height_(height), format_(format) {}

    PixelFormat pixel_format() const noexcept override {
        return format_;
    }
    std::uint32_t width() const noexcept override {
        return width_;
    }
    std::uint32_t height() const noexcept override {
        return height_;
    }
    Tensor tensor() const override;
    std::span<const std::uint8_t> rgba_bytes() const noexcept {
        return *pixels_;
    }

  private:
    std::shared_ptr<Bytes> pixels_;
    std::uint32_t width_, height_;
    PixelFormat format_;
};

} // namespace mpds::codecs::detail
