// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/datatypes/buffer.hpp"
#include "mpds/datatypes/scalar.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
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
    // Preserve image ownership; tensor conversion shares the underlying storage.
    static std::shared_ptr<const Image> cast(std::shared_ptr<const Image> image);
    static const Image& cast(const Image& image) noexcept;
    static std::shared_ptr<const Image> cast(const Tensor& tensor);
    static std::shared_ptr<const Image> cast(std::shared_ptr<const Tensor> tensor);
    virtual ImageFormat format() const noexcept = 0;
    virtual std::uint32_t width() const noexcept = 0;
    virtual std::uint32_t height() const noexcept = 0;
    // One tensor; conversion may allocate, but never implicitly changes device.
    virtual std::shared_ptr<const Tensor> tensor() const = 0;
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

    std::shared_ptr<const Tensor> tensor() const override;

    const Buffer& buffer() const noexcept {
        return data_;
    }

    std::size_t row_stride() const noexcept {
        return stride_;
    }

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
    std::optional<Object> user_data;

    static ImageSpec parse(const nlohmann::ordered_json&);
    nlohmann::ordered_json serialize() const;
    void validate() const;
    void validate(const Image& image) const;

    bool operator==(const ImageSpec&) const = default;
};

} // namespace mpds
