#include "mpds/datatypes/image.hpp"
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace mpds {

namespace {
constexpr std::array pixel_formats{
    std::pair{PixelFormat::GRAY8, "gray"},
    std::pair{PixelFormat::RGB24, "rgb24"},
    std::pair{PixelFormat::YUV420P, "yuv420p"},
    std::pair{PixelFormat::NV12, "nv12"},
};
} // namespace

ImageSpec ImageSpec::parse(const jsoncons::ojson& value) {
    ImageSpec spec;
    static_cast<CommonDataSpec&>(spec) = CommonDataSpec::parse(value);
    if (value.contains("shape"))
        spec.shape = parse_shape(value.at("shape"));
    if (value.contains("pixel_format")) {
        const auto& format = value.at("pixel_format");
        if (!format.is_string())
            throw std::invalid_argument("invalid MPDS pixel format");
        const auto name = format.as<std::string>();
        bool matched = false;
        for (const auto& [item, text] : pixel_formats) {
            if (name == text) {
                spec.pixel_format = item;
                matched = true;
                break;
            }
        }
        if (!matched)
            throw std::invalid_argument("unknown MPDS pixel format: " + name);
    }
    spec.validate();
    return spec;
}

jsoncons::ojson ImageSpec::serialize() const {
    validate();
    auto result = CommonDataSpec::serialize();
    if (shape)
        result["shape"] = serialize_shape(*shape);
    if (pixel_format) {
        for (const auto& [item, name] : pixel_formats) {
            if (*pixel_format == item) {
                result["pixel_format"] = name;
                break;
            }
        }
    }
    return result;
}

void ImageSpec::validate() const {
    CommonDataSpec::validate();
    if (type != DataType::Image)
        throw std::invalid_argument("image specification requires the image datatype");
    if (pixel_format && *pixel_format != PixelFormat::RGB24 &&
        *pixel_format != PixelFormat::GRAY8 && *pixel_format != PixelFormat::YUV420P &&
        *pixel_format != PixelFormat::NV12)
        throw std::invalid_argument("unsupported image pixel format");

    if (!shape)
        return;

    const auto& dimensions = *shape;
    const bool rgb = pixel_format == PixelFormat::RGB24;
    if ((dimensions.size() != 2 && dimensions.size() != 3) ||
        (pixel_format && dimensions.size() != (rgb ? 3u : 2u)) || !dimensions[0] ||
        !dimensions[1] || dimensions[0] > std::numeric_limits<std::uint32_t>::max() ||
        dimensions[1] > std::numeric_limits<std::uint32_t>::max() ||
        (dimensions.size() == 3 && dimensions[2] != 3) ||
        (pixel_format && (*pixel_format == PixelFormat::YUV420P ||
                          *pixel_format == PixelFormat::NV12) &&
         (dimensions[0] % 2 || dimensions[1] % 2)))
        throw std::invalid_argument("invalid image shape or pixel-format combination");
}

void ImageSpec::validate(const Image& image) const {
    validate();
    if ((pixel_format && image.pixel_format() != *pixel_format) ||
        (shape && (image.height() != (*shape)[0] || image.width() != (*shape)[1] ||
                   (shape->size() == 3 && image.pixel_format() != PixelFormat::RGB24))))
        throw std::invalid_argument("image does not match ImageSpec");
}

TensorImage::TensorImage(std::uint32_t width, std::uint32_t height, PixelFormat format,
                         Buffer data, std::size_t row_stride)
    : data_(std::move(data)), width_(width), height_(height), format_(format),
      stride_(row_stride) {
    if (!width_ || !height_)
        throw std::invalid_argument("Image dimensions must be positive");

    const bool rgb = format_ == PixelFormat::RGB24;
    if (!rgb && format_ != PixelFormat::GRAY8)
        throw std::invalid_argument("TensorImage requires RGB24 or GRAY8");

    const auto row_bytes = static_cast<std::size_t>(width_) * (rgb ? 3u : 1u);
    if (!stride_)
        stride_ = row_bytes;
    if (stride_ < row_bytes || stride_ > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid Image row stride");
    if (data_.device().type != DeviceType::CPU && data_.device().type != DeviceType::CUDA)
        throw std::invalid_argument("TensorImage requires CPU or CUDA storage");
    if (row_bytes > SIZE_MAX / height_)
        throw std::overflow_error("Image size exceeds addressable memory");
    if (static_cast<std::size_t>(height_ - 1) > (SIZE_MAX - row_bytes) / stride_)
        throw std::overflow_error("Image row stride exceeds addressable memory");
    const auto required = stride_ * static_cast<std::size_t>(height_ - 1) + row_bytes;
    if (data_.size() < required)
        throw std::invalid_argument("Image storage is smaller than its dimensions");
}

TensorImage::TensorImage(const Tensor& tensor, PixelFormat format)
    : width_(0), height_(0), format_(format), stride_(0) {
    const auto& view = tensor.view();
    if (view.device.device_type != kDLCPU && view.device.device_type != kDLCUDA)
        throw std::invalid_argument("TensorImage requires CPU or CUDA storage");
    if (view.dtype.code != kDLUInt || view.dtype.bits != 8 || view.dtype.lanes != 1)
        throw std::invalid_argument("TensorImage requires uint8 pixels");
    const bool rgb = format == PixelFormat::RGB24;
    if (format != PixelFormat::GRAY8 && !rgb)
        throw std::invalid_argument("TensorImage requires RGB24 or GRAY8");
    if (view.ndim != (rgb ? 3 : 2) || view.shape[0] <= 0 || view.shape[1] <= 0 ||
        view.shape[0] > UINT32_MAX || view.shape[1] > UINT32_MAX ||
        (rgb && view.shape[2] != 3))
        throw std::invalid_argument("tensor shape does not match image format");
    const auto width = static_cast<std::uint32_t>(view.shape[1]);
    const auto height = static_cast<std::uint32_t>(view.shape[0]);
    const auto row_bytes = static_cast<std::size_t>(width) * (rgb ? 3 : 1);
    auto row_stride = row_bytes;
    if (view.strides) {
        if (view.strides[view.ndim - 1] != 1 ||
            (rgb && view.strides[1] != 3) ||
            view.strides[0] < 0 ||
            view.strides[0] > std::numeric_limits<int>::max() ||
            static_cast<std::uint64_t>(view.strides[0]) < row_bytes)
            throw std::invalid_argument("tensor image layout requires packed pixels and rows");
        row_stride = static_cast<std::size_t>(view.strides[0]);
    }
    if (row_stride > std::numeric_limits<int>::max())
        throw std::invalid_argument("tensor image row stride exceeds supported range");

    const auto handle = std::shared_ptr<DLManagedTensorVersioned>(
        tensor.to_dlpack(), [](DLManagedTensorVersioned* p) { p->deleter(p); });
    const auto* first = reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(view.data) +
                                                      view.byte_offset);
    const auto size = (static_cast<std::size_t>(height) - 1) * row_stride + row_bytes;
    data_ = Buffer::wrap(handle, first, size,
                         {view.device.device_type == kDLCUDA ? DeviceType::CUDA : DeviceType::CPU,
                          view.device.device_id},
                         tensor.stream());
    width_ = width;
    height_ = height;
    stride_ = row_stride;
}

Tensor TensorImage::tensor() const {
    if (format_ == PixelFormat::RGB24)
        return Tensor(data_, {kDLUInt, 8, 1}, {height_, width_, 3},
                      {static_cast<std::int64_t>(stride_), 3, 1});
    return Tensor(data_, {kDLUInt, 8, 1}, {height_, width_},
                  {static_cast<std::int64_t>(stride_), 1});
}

} // namespace mpds
