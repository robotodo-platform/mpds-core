#pragma once

#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace mpds {

enum class PixelFormat {
    GRAY8,
    RGB24,
    YUV420P,
    NV12,
    L = GRAY8,
    RGB = RGB24,
};

class Image;

struct ImageSpec : detail::FixedDataSpec<DataType::Image> {
    std::optional<std::vector<std::size_t>> shape;
    std::optional<PixelFormat> pixel_format;

    static ImageSpec parse(const jsoncons::ojson&);
    jsoncons::ojson serialize() const;

    // Validate the descriptor itself and, when supplied, an image against it.
    void validate() const;
    void validate(const Image& image) const;

    bool operator==(const ImageSpec&) const = default;
};

// Logical image interface. Implementations own their native pixel storage.
class Image {
  public:
    virtual ~Image() = default;
    virtual PixelFormat pixel_format() const noexcept = 0;
    virtual std::uint32_t width() const noexcept = 0;
    virtual std::uint32_t height() const noexcept = 0;
    // One tensor; conversion may allocate, but never implicitly changes device.
    virtual Tensor tensor() const = 0;
};

class TensorImage final : public Image {
  public:
    TensorImage(std::uint32_t width, std::uint32_t height, PixelFormat format, Buffer data,
                std::size_t row_stride = 0);
    TensorImage(const Tensor& tensor, PixelFormat format);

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

    const Buffer& buffer() const noexcept {
        return data_;
    }

    std::size_t row_stride() const noexcept {
        return stride_;
    }

  private:
    Buffer data_;
    std::uint32_t width_, height_;
    PixelFormat format_;
    std::size_t stride_;
};

} // namespace mpds
