// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/scalar.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <vector>

namespace mpds {

class Tensor;
class Image;

enum class ImageFormat {
    GRAY8,
    RGB24,
    YUV420P,
    NV12,
    L = GRAY8,
    RGB = RGB24,
};

// Logical image interface. Implementations own their native pixel storage.
class Image {
  public:
    virtual ~Image() = default;
    virtual ImageFormat format() const noexcept = 0;
    virtual std::uint32_t width() const noexcept = 0;
    virtual std::uint32_t height() const noexcept = 0;
    // A single-tensor view is available for packed GRAY8 and RGB24 images.
    // Planar formats deliberately do not pretend to be one tensor.
    virtual std::shared_ptr<const Tensor> to_tensor() const = 0;
    // Canonical packed CPU bytes in the image's declared format.
    virtual Buffer to_buffer() const;

    static std::shared_ptr<const Image>
    from_tensor(const Tensor& tensor, std::optional<ImageFormat> format = std::nullopt);
    static std::shared_ptr<const Image>
    from_tensor(std::shared_ptr<const Tensor> tensor,
                std::optional<ImageFormat> format = std::nullopt);
    static std::shared_ptr<const Image> from_buffer(Buffer buffer, std::uint32_t width,
                                                    std::uint32_t height, ImageFormat format);
};

class TensorImage final : public Image {
  public:
    TensorImage(std::uint32_t width, std::uint32_t height, ImageFormat format, Buffer data,
                std::size_t row_stride = 0);
    TensorImage(const Tensor& tensor, std::optional<ImageFormat> format = std::nullopt);
    TensorImage(std::shared_ptr<const Tensor> tensor,
                std::optional<ImageFormat> format = std::nullopt);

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

  private:
    void init_from_tensor(const Tensor& tensor, std::optional<ImageFormat> format);
    Buffer data_;
    std::shared_ptr<const Tensor> source_tensor_;
    std::uint32_t width_, height_;
    ImageFormat format_;
    std::size_t stride_;
};

struct ImageSpec {
    static constexpr DataType type = DataType::Image;
    std::optional<std::vector<std::size_t>> shape;
    std::optional<ImageFormat> format;

    static ImageSpec parse(const nlohmann::ordered_json&);
    nlohmann::ordered_json serialize() const;
    void validate() const;
    void validate(const Image& image) const;

    bool operator==(const ImageSpec&) const = default;
};

} // namespace mpds
