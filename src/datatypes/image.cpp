// SPDX-License-Identifier: Apache-2.0
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/common.hpp"
#include "mpds/datatypes/tensor.hpp"
#include "mpds/errors.hpp"
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace mpds {

namespace {
constexpr std::array formats{
    std::pair{ImageFormat::GRAY8, "gray"},
    std::pair{ImageFormat::RGB24, "rgb24"},
    std::pair{ImageFormat::YUV420P, "yuv420p"},
    std::pair{ImageFormat::NV12, "nv12"},
};

std::string image_format_name(ImageFormat format) {
    for (const auto& [item, name] : formats)
        if (format == item)
            return name;
    return std::to_string(static_cast<int>(format));
}

std::size_t image_buffer_size(std::uint32_t width, std::uint32_t height, ImageFormat format) {
    if (!width || !height)
        throw std::invalid_argument("Image dimensions must be positive: " + std::to_string(width) +
                                    "x" + std::to_string(height));
    const auto pixels = static_cast<std::uint64_t>(width) * height;
    if (pixels > SIZE_MAX)
        throw std::overflow_error("Image size exceeds addressable memory: " +
                                  std::to_string(width) + "x" + std::to_string(height) + " (" +
                                  image_format_name(format) + ")");
    switch (format) {
    case ImageFormat::GRAY8:
        return static_cast<std::size_t>(pixels);
    case ImageFormat::RGB24:
        if (pixels > SIZE_MAX / 3)
            throw std::overflow_error("Image size exceeds addressable memory: " +
                                      std::to_string(width) + "x" + std::to_string(height) +
                                      " (rgb24)");
        return static_cast<std::size_t>(pixels * 3);
    case ImageFormat::YUV420P:
    case ImageFormat::NV12:
        if ((width | height) & 1)
            throw std::invalid_argument("4:2:0 image dimensions must be even: " +
                                        std::to_string(width) + "x" + std::to_string(height));
        if (pixels > SIZE_MAX - pixels / 2)
            throw std::overflow_error("Image size exceeds addressable memory: " +
                                      std::to_string(width) + "x" + std::to_string(height) + " (" +
                                      image_format_name(format) + ")");
        return static_cast<std::size_t>(pixels + pixels / 2);
    }
    throw std::invalid_argument("unsupported image format: " +
                                std::to_string(static_cast<int>(format)));
}

class BufferImage final : public Image {
  public:
    BufferImage(Buffer buffer, std::uint32_t width, std::uint32_t height, ImageFormat format)
        : buffer_(std::move(buffer)), width_(width), height_(height), format_(format) {
        const auto expected = image_buffer_size(width_, height_, format_);
        if (buffer_.size() != expected)
            throw std::invalid_argument(
                "image Buffer size does not match its format and dimensions: got " +
                std::to_string(buffer_.size()) + ", expected " + std::to_string(expected) + " (" +
                std::to_string(width_) + "x" + std::to_string(height_) + " " +
                image_format_name(format_) + ")");
        if (buffer_.device().type != DeviceType::CPU)
            throw UnsupportedError("planar Image Buffer storage requires CPU memory: " +
                                   buffer_.device().serialize());
    }

    ImageFormat format() const noexcept override {
        return format_;
    }

    std::uint32_t width() const noexcept override {
        return width_;
    }

    std::uint32_t height() const noexcept override {
        return height_;
    }

    std::shared_ptr<const Tensor> to_tensor() const override {
        if (format_ == ImageFormat::YUV420P || format_ == ImageFormat::NV12)
            throw std::logic_error("planar Image has no single tensor view: " +
                                   image_format_name(format_));
        if (format_ == ImageFormat::RGB24)
            return Tensor::from_buffer(buffer_, {TensorDTypeCode::UInt, 8, 1},
                                       {height_, width_, 3});
        return Tensor::from_buffer(buffer_, {TensorDTypeCode::UInt, 8, 1}, {height_, width_});
    }

    Buffer to_buffer() const override {
        return buffer_;
    }

  private:
    Buffer buffer_;
    std::uint32_t width_, height_;
    ImageFormat format_;
};
} // namespace

ImageSpec ImageSpec::parse(const nlohmann::ordered_json& value) {
    if (!value.is_object() || !value.contains("type") || !value.at("type").is_string() ||
        parse_data_type(value.at("type").get<std::string>()) != DataType::Image)
        throw std::invalid_argument("invalid MPDS image specification: " + value.dump());
    ImageSpec spec;
    if (value.contains("shape"))
        spec.shape = parse_shape(value.at("shape"));
    if (value.contains("format")) {
        const auto& format = value.at("format");
        if (!format.is_string())
            throw std::invalid_argument("invalid MPDS image format: " + format.dump());
        const auto name = format.get<std::string>();
        bool matched = false;
        for (const auto& [item, text] : formats) {
            if (name == text) {
                spec.format = item;
                matched = true;
                break;
            }
        }
        if (!matched)
            throw std::invalid_argument("unknown MPDS image format: " + name);
    }
    spec.validate();
    return spec;
}

nlohmann::ordered_json ImageSpec::serialize() const {
    validate();
    auto result = nlohmann::ordered_json::object();
    result["type"] = "image";
    if (shape)
        result["shape"] = serialize_shape(*shape);
    if (format) {
        for (const auto& [item, name] : formats) {
            if (*format == item) {
                result["format"] = name;
                break;
            }
        }
    }
    return result;
}

void ImageSpec::validate() const {
    if (format && *format != ImageFormat::RGB24 && *format != ImageFormat::GRAY8 &&
        *format != ImageFormat::YUV420P && *format != ImageFormat::NV12)
        throw std::invalid_argument("unsupported image format: " +
                                    std::to_string(static_cast<int>(*format)));

    if (!shape)
        return;

    const auto& dimensions = *shape;
    const bool rgb = format == ImageFormat::RGB24;
    if ((dimensions.size() != 2 && dimensions.size() != 3) ||
        (format && dimensions.size() != (rgb ? 3u : 2u)) || !dimensions[0] || !dimensions[1] ||
        dimensions[0] > std::numeric_limits<std::uint32_t>::max() ||
        dimensions[1] > std::numeric_limits<std::uint32_t>::max() ||
        (dimensions.size() == 3 && dimensions[2] != 3) ||
        (format && (*format == ImageFormat::YUV420P || *format == ImageFormat::NV12) &&
         (dimensions[0] % 2 || dimensions[1] % 2)))
        throw std::invalid_argument(
            "invalid image shape or format combination: shape=" +
            serialize_shape(dimensions).dump() +
            (format ? ", format=" + image_format_name(*format) : ""));
}

void ImageSpec::validate(const Image& image) const {
    validate();
    if ((format && image.format() != *format) ||
        (shape && (image.height() != (*shape)[0] || image.width() != (*shape)[1] ||
                   (shape->size() == 3 && image.format() != ImageFormat::RGB24))))
        throw std::invalid_argument(
            "image does not match ImageSpec: got " + std::to_string(image.width()) + "x" +
            std::to_string(image.height()) + " " + image_format_name(image.format()) +
            (shape ? ", expected shape=" + serialize_shape(*shape).dump() : "") +
            (format ? ", expected format=" + image_format_name(*format) : ""));
}

Buffer Image::to_buffer() const {
    return to_tensor()->to_buffer();
}

std::shared_ptr<const Image> Image::from_tensor(const Tensor& tensor,
                                                std::optional<ImageFormat> format) {
    return std::make_shared<TensorImage>(tensor, format);
}

std::shared_ptr<const Image> Image::from_tensor(std::shared_ptr<const Tensor> tensor,
                                                std::optional<ImageFormat> format) {
    if (!tensor)
        throw std::invalid_argument("cannot construct Image from null Tensor");
    return std::make_shared<TensorImage>(std::move(tensor), format);
}

std::shared_ptr<const Image> Image::from_buffer(Buffer buffer, std::uint32_t width,
                                                std::uint32_t height, ImageFormat format) {
    const auto expected = image_buffer_size(width, height, format);
    if (buffer.size() != expected)
        throw std::invalid_argument(
            "image Buffer size does not match its format and dimensions: got " +
            std::to_string(buffer.size()) + ", expected " + std::to_string(expected) + " (" +
            std::to_string(width) + "x" + std::to_string(height) + " " +
            image_format_name(format) + ")");
    if (format == ImageFormat::GRAY8 || format == ImageFormat::RGB24)
        return std::make_shared<TensorImage>(width, height, format, std::move(buffer));
    return std::make_shared<BufferImage>(std::move(buffer), width, height, format);
}

TensorImage::TensorImage(std::uint32_t width, std::uint32_t height, ImageFormat format, Buffer data,
                         std::size_t row_stride)
    : data_(std::move(data)), width_(width), height_(height), format_(format), stride_(row_stride) {
    if (!width_ || !height_)
        throw std::invalid_argument("Image dimensions must be positive: " + std::to_string(width_) +
                                    "x" + std::to_string(height_));

    const bool rgb = format_ == ImageFormat::RGB24;
    if (!rgb && format_ != ImageFormat::GRAY8)
        throw std::invalid_argument("TensorImage requires RGB24 or GRAY8: " +
                                    image_format_name(format_));

    const auto row_bytes = static_cast<std::size_t>(width_) * (rgb ? 3u : 1u);
    if (!stride_)
        stride_ = row_bytes;
    if (stride_ < row_bytes || stride_ > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid Image row stride: " + std::to_string(stride_) +
                                    " (row_bytes=" + std::to_string(row_bytes) + ")");
    if (data_.device().type != DeviceType::CPU && data_.device().type != DeviceType::CUDA &&
        data_.device().type != DeviceType::WebGPU)
        throw UnsupportedError("unsupported TensorImage storage device: " +
                               data_.device().serialize());
    if (row_bytes > SIZE_MAX / height_)
        throw std::overflow_error("Image size exceeds addressable memory: " +
                                  std::to_string(width_) + "x" + std::to_string(height_));
    if (static_cast<std::size_t>(height_ - 1) > (SIZE_MAX - row_bytes) / stride_)
        throw std::overflow_error("Image row stride exceeds addressable memory: stride=" +
                                  std::to_string(stride_) + ", height=" + std::to_string(height_));
    const auto required = stride_ * static_cast<std::size_t>(height_ - 1) + row_bytes;
    if (data_.size() < required)
        throw std::invalid_argument("Image storage is smaller than its dimensions: got " +
                                    std::to_string(data_.size()) + ", required " +
                                    std::to_string(required));
}

TensorImage::TensorImage(const Tensor& tensor, std::optional<ImageFormat> format)
    : width_(0), height_(0), format_(ImageFormat::GRAY8), stride_(0) {
    init_from_tensor(tensor, format);
}

TensorImage::TensorImage(std::shared_ptr<const Tensor> tensor, std::optional<ImageFormat> format)
    : source_tensor_(std::move(tensor)), width_(0), height_(0), format_(ImageFormat::GRAY8),
      stride_(0) {
    if (!source_tensor_)
        throw std::invalid_argument("cannot construct image from null tensor");
    init_from_tensor(*source_tensor_, format);
}

void TensorImage::init_from_tensor(const Tensor& tensor, std::optional<ImageFormat> format) {
    std::shared_ptr<DLManagedTensorVersioned> managed(
        tensor.to_dlpack(), [](DLManagedTensorVersioned* p) { p->deleter(p); });
    const auto& view = managed->dl_tensor;
    if (!format) {
        if (view.ndim == 2)
            format = ImageFormat::GRAY8;
        else if (view.ndim == 3 && view.shape[2] == 3)
            format = ImageFormat::RGB24;
        else
            throw std::invalid_argument(
                "cannot infer image pixel format from tensor shape: ndim=" +
                std::to_string(view.ndim) +
                (view.ndim == 3 ? ", channels=" + std::to_string(view.shape[2]) : ""));
    }
    format_ = *format;
    DeviceSpec device;
    if (view.device.device_type == kDLCPU)
        device = {DeviceType::CPU, view.device.device_id};
    else if (view.device.device_type == kDLCUDA)
        device = {DeviceType::CUDA, view.device.device_id};
    else if (view.device.device_type == kDLWebGPU)
        device = {DeviceType::WebGPU, view.device.device_id};
    else
        throw UnsupportedError("TensorImage does not support this DLPack device: device_type=" +
                               std::to_string(view.device.device_type));
    if (tensor.dtype() != TensorDType{TensorDTypeCode::UInt, 8, 1}) {
        const auto dt = tensor.dtype();
        throw std::invalid_argument("TensorImage requires uint8 pixels: code=" +
                                    std::to_string(static_cast<int>(dt.code)) +
                                    ", bits=" + std::to_string(dt.bits) +
                                    ", lanes=" + std::to_string(dt.lanes));
    }
    const bool rgb = format_ == ImageFormat::RGB24;
    if (format_ != ImageFormat::GRAY8 && !rgb)
        throw std::invalid_argument("TensorImage requires RGB24 or GRAY8: " +
                                    image_format_name(format_));
    if (view.ndim != (rgb ? 3 : 2) || view.shape[0] <= 0 || view.shape[1] <= 0 ||
        view.shape[0] > UINT32_MAX || view.shape[1] > UINT32_MAX || (rgb && view.shape[2] != 3))
        throw std::invalid_argument("tensor shape does not match image format: format=" +
                                    image_format_name(format_) +
                                    ", ndim=" + std::to_string(view.ndim));
    const auto width = static_cast<std::uint32_t>(view.shape[1]);
    const auto height = static_cast<std::uint32_t>(view.shape[0]);
    const auto row_bytes = static_cast<std::size_t>(width) * (rgb ? 3 : 1);
    auto row_stride = row_bytes;
    if (view.strides) {
        if (view.strides[view.ndim - 1] != 1 || (rgb && view.strides[1] != 3) ||
            view.strides[0] < 0 || view.strides[0] > std::numeric_limits<int>::max() ||
            static_cast<std::uint64_t>(view.strides[0]) < row_bytes)
            throw std::invalid_argument(
                "tensor image layout requires packed pixels and rows: row_stride=" +
                std::to_string(view.strides[0]) + ", row_bytes=" + std::to_string(row_bytes));
        row_stride = static_cast<std::size_t>(view.strides[0]);
    }
    if (row_stride > std::numeric_limits<int>::max())
        throw std::invalid_argument("tensor image row stride exceeds supported range: " +
                                    std::to_string(row_stride));

    // Shared input retains its Tensor directly. A borrowed Tensor reference
    // needs an independent DLPack owner so the resulting Image can outlive it.
    std::shared_ptr<const void> owner = source_tensor_;
    if (!owner)
        owner = managed;
    const auto* first = reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(view.data) +
                                                      view.byte_offset);
    const auto size = (static_cast<std::size_t>(height) - 1) * row_stride + row_bytes;
    data_ = Buffer::wrap(std::move(owner), first, size, device);
    width_ = width;
    height_ = height;
    stride_ = row_stride;
}

std::shared_ptr<const Tensor> TensorImage::to_tensor() const {
    if (source_tensor_)
        return source_tensor_;
    if (format_ == ImageFormat::RGB24)
        return Tensor::from_buffer(
            data_, {TensorDTypeCode::UInt, 8, 1}, {height_, width_, 3},
            std::vector<std::int64_t>{static_cast<std::int64_t>(stride_), 3, 1});
    return Tensor::from_buffer(data_, {TensorDTypeCode::UInt, 8, 1}, {height_, width_},
                               std::vector<std::int64_t>{static_cast<std::int64_t>(stride_), 1});
}

} // namespace mpds
