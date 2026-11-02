#pragma once

#include "mpds/datatypes/tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mpds {

enum class PixelFormat { Gray, RGB, RGBA, YUV420P, NV12 };

// Logical image description; unlike Image, owns no pixel storage.
struct ImageSpec {
    std::vector<std::size_t> shape;
    PixelFormat pixel_format;

    bool operator==(const ImageSpec&) const = default;
};

// A logical image with native, potentially padded/planar frame data. Planes
// own their buffers through Tensor. No color conversion is performed.
class Image {
  public:
    Image(std::uint32_t width, std::uint32_t height, PixelFormat format,
          std::vector<Tensor> planes);

    std::uint32_t width() const noexcept {
        return width_;
    }

    std::uint32_t height() const noexcept {
        return height_;
    }

    PixelFormat format() const noexcept {
        return format_;
    }

    const std::vector<Tensor>& planes() const noexcept {
        return planes_;
    }

    bool is_packed() const noexcept;
    const Tensor& packed_tensor() const;
    bool operator==(const Image& other) const;

  private:
    std::uint32_t width_;
    std::uint32_t height_;
    PixelFormat format_;
    std::vector<Tensor> planes_;
};

} // namespace mpds
