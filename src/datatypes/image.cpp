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

const TensorDType kUInt8{TensorDTypeCode::UInt, 8, 1};

std::string image_format_name(ImageFormat format) {
    for (const auto& [item, name] : formats)
        if (format == item)
            return name;
    return std::to_string(static_cast<int>(format));
}

std::string format_strides(const std::int64_t* strides, int ndim) {
    std::string out = "[";
    for (int i = 0; i < ndim; ++i) {
        if (i)
            out += ", ";
        out += std::to_string(strides[i]);
    }
    out += "]";
    return out;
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

struct NormalizedPlane {
    std::shared_ptr<const Tensor> tensor;
    std::uint32_t width;
    std::uint32_t height;
    DeviceSpec device;
};

DeviceSpec dlpack_device(const DLDevice& device) {
    if (device.device_type == kDLCPU)
        return {DeviceType::CPU, device.device_id};
    if (device.device_type == kDLCUDA)
        return {DeviceType::CUDA, device.device_id};
    if (device.device_type == kDLWebGPU)
        return {DeviceType::WebGPU, device.device_id};
    throw UnsupportedError("TensorImage does not support this DLPack device: device_type=" +
                           std::to_string(device.device_type));
}

NormalizedPlane normalize_plane_tensor(const Tensor& tensor, std::shared_ptr<const Tensor> owned,
                                       std::uint32_t channels, ImageFormat format,
                                       std::optional<std::uint32_t> expected_height = std::nullopt,
                                       std::optional<std::uint32_t> expected_width = std::nullopt) {
    std::shared_ptr<DLManagedTensorVersioned> managed(
        tensor.to_dlpack(), [](DLManagedTensorVersioned* p) { p->deleter(p); });
    const auto& view = managed->dl_tensor;
    const auto device = dlpack_device(view.device);
    if (tensor.dtype() != kUInt8) {
        const auto dt = tensor.dtype();
        throw std::invalid_argument("TensorImage requires uint8 pixels: code=" +
                                    std::to_string(static_cast<int>(dt.code)) +
                                    ", bits=" + std::to_string(dt.bits) +
                                    ", lanes=" + std::to_string(dt.lanes));
    }
    const int expected_ndim = channels > 1 ? 3 : 2;
    if (view.ndim != expected_ndim || view.shape[0] <= 0 || view.shape[1] <= 0 ||
        view.shape[0] > UINT32_MAX || view.shape[1] > UINT32_MAX ||
        (channels > 1 && view.shape[2] != static_cast<std::int64_t>(channels)))
        throw std::invalid_argument("tensor shape does not match image format: format=" +
                                    image_format_name(format) +
                                    ", ndim=" + std::to_string(view.ndim));

    const auto height = static_cast<std::uint32_t>(view.shape[0]);
    const auto width = static_cast<std::uint32_t>(view.shape[1]);
    if ((expected_height && height != *expected_height) ||
        (expected_width && width != *expected_width))
        throw std::invalid_argument(
            "image plane dimensions do not match format: got " + std::to_string(width) + "x" +
            std::to_string(height) + ", expected " +
            std::to_string(expected_width.value_or(width)) + "x" +
            std::to_string(expected_height.value_or(height)) + " (" + image_format_name(format) +
            ")");

    const auto row_bytes = static_cast<std::size_t>(width) * channels;
    if (row_bytes > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("tensor image row stride exceeds supported range: " +
                                    std::to_string(row_bytes));

    auto row_stride = row_bytes;
    bool row_packed = true;
    if (view.strides) {
        const bool channel_ok = (channels == 1) || (view.strides[2] == 1);
        const bool pixel_ok =
            (width == 1) || (view.strides[1] == static_cast<std::int64_t>(channels));
        const bool row_ok =
            (height == 1) ||
            (view.strides[0] >= 0 && view.strides[0] <= std::numeric_limits<int>::max() &&
             static_cast<std::uint64_t>(view.strides[0]) >= row_bytes);
        if (channel_ok && pixel_ok && row_ok) {
            row_stride = height == 1 ? row_bytes : static_cast<std::size_t>(view.strides[0]);
        } else {
            row_packed = false;
        }
    }

    if (!row_packed) {
        if (device.type != DeviceType::CPU)
            throw UnsupportedError(
                "repacking non-contiguous tensor image layout requires CPU storage: device=" +
                device.serialize() + ", strides=" + format_strides(view.strides, view.ndim) +
                ", row_bytes=" + std::to_string(row_bytes));
        auto packed = tensor.to_buffer();
        std::vector<std::int64_t> shape =
            channels > 1 ? std::vector<std::int64_t>{height, width, channels}
                         : std::vector<std::int64_t>{height, width};
        return {Tensor::from_buffer(std::move(packed), kUInt8, std::move(shape)), width, height,
                device};
    }

    if (owned)
        return {std::move(owned), width, height, device};

    const auto* first = reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(view.data) +
                                                      view.byte_offset);
    if (static_cast<std::size_t>(height - 1) > (SIZE_MAX - row_bytes) / row_stride)
        throw std::overflow_error("Image row stride exceeds addressable memory: stride=" +
                                  std::to_string(row_stride) + ", height=" +
                                  std::to_string(height));
    const auto size = static_cast<std::size_t>(height - 1) * row_stride + row_bytes;
    auto wrapped = Buffer::wrap(std::move(managed), first, size, device);
    if (channels > 1)
        return {Tensor::from_buffer(std::move(wrapped), kUInt8, {height, width, channels},
                                    std::vector<std::int64_t>{static_cast<std::int64_t>(row_stride),
                                                              static_cast<std::int64_t>(channels),
                                                              1}),
                width, height, device};
    return {Tensor::from_buffer(std::move(wrapped), kUInt8, {height, width},
                                std::vector<std::int64_t>{static_cast<std::int64_t>(row_stride),
                                                          1}),
            width, height, device};
}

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

std::vector<std::shared_ptr<const Tensor>> Image::planes() const {
    return {to_tensor()};
}

Buffer Image::to_buffer() const {
    auto image_planes = planes();
    if (image_planes.empty())
        throw std::logic_error("Image has no planes");
    if (image_planes.size() == 1)
        return image_planes[0]->to_buffer();

    std::vector<Buffer> packed;
    packed.reserve(image_planes.size());
    std::size_t total = 0;
    for (const auto& plane : image_planes) {
        if (!plane)
            throw std::logic_error("Image plane is null");
        auto buf = plane->to_buffer();
        if (buf.size() > SIZE_MAX - total)
            throw std::overflow_error("Image buffer size exceeds addressable memory");
        total += buf.size();
        packed.push_back(std::move(buf));
    }

    // Zero-copy fast path when all packed planes are contiguous in host memory.
    bool contiguous = true;
    for (std::size_t i = 1; i < packed.size(); ++i) {
        if (packed[i].data() != packed[i - 1].data() + packed[i - 1].size()) {
            contiguous = false;
            break;
        }
    }
    if (contiguous) {
        const auto* base = packed[0].data();
        const auto device = packed[0].device();
        auto owners = std::make_shared<std::vector<Buffer>>(std::move(packed));
        return Buffer::wrap(std::move(owners), base, total, device);
    }

    Bytes out;
    out.reserve(total);
    for (const auto& buf : packed) {
        const auto span = buf.bytes();
        out.insert(out.end(), span.begin(), span.end());
    }
    return Buffer::from_vector(std::move(out));
}

std::shared_ptr<const Image> Image::reformat(ImageFormat target) const {
    throw UnsupportedError("Image::reformat is not supported for this Image implementation: " +
                           image_format_name(format()) + " -> " + image_format_name(target));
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

std::shared_ptr<const Image>
Image::from_planes(std::vector<std::shared_ptr<const Tensor>> planes,
                   std::optional<ImageFormat> format) {
    return std::make_shared<TensorImage>(std::move(planes), format);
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

    const auto y_bytes = static_cast<std::size_t>(width) * height;
    const auto cw = static_cast<std::int64_t>(width / 2);
    const auto ch = static_cast<std::int64_t>(height / 2);
    auto y = Tensor::from_buffer(buffer, kUInt8, {height, width}, std::nullopt, 0);
    if (format == ImageFormat::NV12) {
        auto uv = Tensor::from_buffer(buffer, kUInt8, {ch, cw, 2}, std::nullopt, y_bytes);
        return std::make_shared<TensorImage>(
            std::vector<std::shared_ptr<const Tensor>>{std::move(y), std::move(uv)}, format);
    }
    const auto c_bytes = y_bytes / 4;
    auto u = Tensor::from_buffer(buffer, kUInt8, {ch, cw}, std::nullopt, y_bytes);
    auto v = Tensor::from_buffer(buffer, kUInt8, {ch, cw}, std::nullopt, y_bytes + c_bytes);
    return std::make_shared<TensorImage>(
        std::vector<std::shared_ptr<const Tensor>>{std::move(y), std::move(u), std::move(v)},
        format);
}

TensorImage::TensorImage(std::uint32_t width, std::uint32_t height, ImageFormat format, Buffer data,
                         std::size_t row_stride)
    : width_(width), height_(height), format_(format) {
    if (!width_ || !height_)
        throw std::invalid_argument("Image dimensions must be positive: " + std::to_string(width_) +
                                    "x" + std::to_string(height_));

    const bool rgb = format_ == ImageFormat::RGB24;
    if (!rgb && format_ != ImageFormat::GRAY8)
        throw std::invalid_argument("TensorImage requires RGB24 or GRAY8: " +
                                    image_format_name(format_));

    const auto row_bytes = static_cast<std::size_t>(width_) * (rgb ? 3u : 1u);
    if (!row_stride)
        row_stride = row_bytes;
    if (row_stride < row_bytes || row_stride > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid Image row stride: " + std::to_string(row_stride) +
                                    " (row_bytes=" + std::to_string(row_bytes) + ")");
    if (data.device().type != DeviceType::CPU && data.device().type != DeviceType::CUDA &&
        data.device().type != DeviceType::WebGPU)
        throw UnsupportedError("unsupported TensorImage storage device: " +
                               data.device().serialize());
    if (row_bytes > SIZE_MAX / height_)
        throw std::overflow_error("Image size exceeds addressable memory: " +
                                  std::to_string(width_) + "x" + std::to_string(height_));
    if (static_cast<std::size_t>(height_ - 1) > (SIZE_MAX - row_bytes) / row_stride)
        throw std::overflow_error("Image row stride exceeds addressable memory: stride=" +
                                  std::to_string(row_stride) + ", height=" +
                                  std::to_string(height_));
    const auto required = row_stride * static_cast<std::size_t>(height_ - 1) + row_bytes;
    if (data.size() < required)
        throw std::invalid_argument("Image storage is smaller than its dimensions: got " +
                                    std::to_string(data.size()) + ", required " +
                                    std::to_string(required));
    if (rgb)
        planes_.push_back(Tensor::from_buffer(
            std::move(data), kUInt8, {height_, width_, 3},
            std::vector<std::int64_t>{static_cast<std::int64_t>(row_stride), 3, 1}));
    else
        planes_.push_back(Tensor::from_buffer(
            std::move(data), kUInt8, {height_, width_},
            std::vector<std::int64_t>{static_cast<std::int64_t>(row_stride), 1}));
}

TensorImage::TensorImage(const Tensor& tensor, std::optional<ImageFormat> format)
    : width_(0), height_(0), format_(ImageFormat::GRAY8) {
    init_from_tensor(tensor, nullptr, format);
}

TensorImage::TensorImage(std::shared_ptr<const Tensor> tensor, std::optional<ImageFormat> format)
    : width_(0), height_(0), format_(ImageFormat::GRAY8) {
    if (!tensor)
        throw std::invalid_argument("cannot construct image from null tensor");
    auto owned = std::move(tensor);
    init_from_tensor(*owned, owned, format);
}

TensorImage::TensorImage(std::vector<std::shared_ptr<const Tensor>> planes,
                         std::optional<ImageFormat> format)
    : width_(0), height_(0), format_(format.value_or(ImageFormat::GRAY8)) {
    init_from_planes(std::move(planes), format);
}

void TensorImage::init_from_tensor(const Tensor& tensor, std::shared_ptr<const Tensor> owned,
                                   std::optional<ImageFormat> format) {
    if (!format) {
        const auto shape = tensor.shape();
        if (shape.size() == 2)
            format = ImageFormat::GRAY8;
        else if (shape.size() == 3 && shape[2] == 3)
            format = ImageFormat::RGB24;
        else
            throw std::invalid_argument(
                "cannot infer image pixel format from tensor shape: ndim=" +
                std::to_string(shape.size()) +
                (shape.size() == 3 ? ", channels=" + std::to_string(shape[2]) : ""));
    }
    if (*format != ImageFormat::GRAY8 && *format != ImageFormat::RGB24)
        throw std::invalid_argument("TensorImage requires RGB24 or GRAY8: " +
                                    image_format_name(*format));
    const std::uint32_t channels = *format == ImageFormat::RGB24 ? 3u : 1u;
    auto normalized = normalize_plane_tensor(tensor, std::move(owned), channels, *format);
    format_ = *format;
    width_ = normalized.width;
    height_ = normalized.height;
    planes_ = {std::move(normalized.tensor)};
}

void TensorImage::init_from_planes(std::vector<std::shared_ptr<const Tensor>> planes,
                                   std::optional<ImageFormat> format) {
    if (!format) {
        if (planes.size() != 1)
            throw std::invalid_argument(
                "cannot infer multi-plane image format without an explicit ImageFormat: planes=" +
                std::to_string(planes.size()));
        if (!planes[0])
            throw std::invalid_argument("cannot construct Image from null plane Tensor");
        auto first = std::move(planes[0]);
        init_from_tensor(*first, first, std::nullopt);
        return;
    }
    std::size_t expected_count = 0;
    switch (*format) {
    case ImageFormat::GRAY8:
    case ImageFormat::RGB24:
        expected_count = 1;
        break;
    case ImageFormat::NV12:
        expected_count = 2;
        break;
    case ImageFormat::YUV420P:
        expected_count = 3;
        break;
    default:
        throw std::invalid_argument("unsupported image format: " +
                                    std::to_string(static_cast<int>(*format)));
    }
    if (planes.size() != expected_count)
        throw std::invalid_argument("image plane count does not match format: got " +
                                    std::to_string(planes.size()) + ", expected " +
                                    std::to_string(expected_count) + " (" +
                                    image_format_name(*format) + ")");
    for (const auto& plane : planes)
        if (!plane)
            throw std::invalid_argument("cannot construct Image from null plane Tensor");

    if (expected_count == 1) {
        auto first = std::move(planes[0]);
        init_from_tensor(*first, first, *format);
        return;
    }

    auto y = normalize_plane_tensor(*planes[0], planes[0], 1, *format);
    if ((y.width | y.height) & 1)
        throw std::invalid_argument("4:2:0 image dimensions must be even: " +
                                    std::to_string(y.width) + "x" + std::to_string(y.height));
    const auto cw = y.width / 2;
    const auto ch = y.height / 2;

    std::vector<std::shared_ptr<const Tensor>> normalized;
    normalized.reserve(expected_count);
    normalized.push_back(std::move(y.tensor));

    if (*format == ImageFormat::NV12) {
        auto uv = normalize_plane_tensor(*planes[1], planes[1], 2, *format, ch, cw);
        if (uv.device != y.device)
            throw std::invalid_argument("Image planes must reside on the same device: " +
                                        y.device.serialize() + " vs " + uv.device.serialize());
        normalized.push_back(std::move(uv.tensor));
    } else {
        auto u = normalize_plane_tensor(*planes[1], planes[1], 1, *format, ch, cw);
        auto v = normalize_plane_tensor(*planes[2], planes[2], 1, *format, ch, cw);
        if (u.device != y.device || v.device != y.device)
            throw std::invalid_argument("Image planes must reside on the same device");
        normalized.push_back(std::move(u.tensor));
        normalized.push_back(std::move(v.tensor));
    }

    format_ = *format;
    width_ = y.width;
    height_ = y.height;
    planes_ = std::move(normalized);
}

std::shared_ptr<const Tensor> TensorImage::to_tensor() const {
    if (planes_.size() != 1)
        throw std::logic_error("planar Image has no single tensor view: " +
                               image_format_name(format_));
    return planes_[0];
}

std::vector<std::shared_ptr<const Tensor>> TensorImage::planes() const {
    return planes_;
}

std::shared_ptr<const Image> TensorImage::reformat(ImageFormat target) const {
    if (target == format_)
        return std::make_shared<TensorImage>(planes_, format_);
    return Image::reformat(target);
}

} // namespace mpds
