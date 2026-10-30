#include "mpds/datatypes/image.hpp"
#include "mpds/codecs/utils.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mpds {
namespace {
void check(const Tensor& plane, std::initializer_list<std::size_t> dims, bool eight_bit = false) {
    if (plane.shape() != std::vector<std::size_t>(dims))
        throw std::invalid_argument("Image plane shape does not match pixel format");
    if (eight_bit && plane.dtype() != "|u1" && plane.dtype() != "<u1" && plane.dtype() != ">u1" &&
        plane.dtype() != "=u1")
        throw std::invalid_argument("Image YUV planes require 8-bit samples");
    if (plane.device().type != DeviceType::CPU && plane.storage().owner() == nullptr)
        throw std::invalid_argument("Image plane lacks a device owner");
}
} // namespace

Image::Image(std::uint32_t width, std::uint32_t height, PixelFormat format,
             std::vector<Tensor> planes)
    : width_(width), height_(height), format_(format), planes_(std::move(planes)) {
    if (!width_ || !height_)
        throw std::invalid_argument("Image dimensions must be positive");
    const auto w = static_cast<std::size_t>(width_);
    const auto h = static_cast<std::size_t>(height_);
    const auto cw = w / 2 + w % 2, ch = h / 2 + h % 2;
    switch (format_) {
    case PixelFormat::Gray:
    case PixelFormat::RGB:
    case PixelFormat::RGBA: {
        if (planes_.size() != 1)
            throw std::invalid_argument("packed Image needs one plane");
        auto channels = format_ == PixelFormat::Gray ? 1u : format_ == PixelFormat::RGB ? 3u : 4u;
        check(planes_[0], {h, w, channels});
        const auto& dtype = planes_[0].dtype();
        if ((dtype != "|u1" && dtype != "<u1" && dtype != ">u1" && dtype != "=u1" &&
             dtype != "<u2" && dtype != ">u2" && dtype != "=u2"))
            throw std::invalid_argument("packed Image requires 8- or 16-bit unsigned channels");
        break;
    }
    case PixelFormat::YUV420P:
        if (planes_.size() != 3)
            throw std::invalid_argument("YUV420P needs three planes");
        check(planes_[0], {h, w}, true);
        check(planes_[1], {ch, cw}, true);
        check(planes_[2], {ch, cw}, true);
        break;
    case PixelFormat::NV12:
        if (planes_.size() != 2)
            throw std::invalid_argument("NV12 needs Y and UV planes");
        check(planes_[0], {h, w}, true);
        check(planes_[1], {ch, cw, 2}, true);
        break;
    }
    for (std::size_t i = 1; i < planes_.size(); ++i)
        if (planes_[i].device() != planes_[0].device())
            throw std::invalid_argument("Image planes must be on the same device");
}

bool Image::is_packed() const noexcept {
    return format_ == PixelFormat::Gray || format_ == PixelFormat::RGB ||
           format_ == PixelFormat::RGBA;
}

const Tensor& Image::packed_tensor() const {
    if (!is_packed())
        throw std::logic_error("planar Image has no packed Tensor");
    return planes_.front();
}

bool Image::operator==(const Image& other) const {
    return width_ == other.width_ && height_ == other.height_ && format_ == other.format_ &&
           planes_ == other.planes_;
}
} // namespace mpds

namespace mpds::av {

namespace {

std::size_t image_size(std::uint32_t width, std::uint32_t height) {
    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    const auto chroma = static_cast<__uint128_t>(w / 2 + w % 2) * (h / 2 + h % 2);
    const auto total = static_cast<__uint128_t>(w) * h + 2 * chroma;
    if (total > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("raw image dimensions overflow");

    return static_cast<std::size_t>(total);
}

} // namespace

Bytes pack_i420(const mpds::Image& frame) {
    if (frame.format() != mpds::PixelFormat::YUV420P && frame.format() != mpds::PixelFormat::NV12)
        throw std::invalid_argument("I420 packing requires YUV420P or NV12 Image");

    for (const auto& plane : frame.planes()) {
        if (plane.device().type != mpds::DeviceType::CPU)
            throw std::invalid_argument("I420 packing cannot implicitly copy device memory");
    }

    const auto w = static_cast<std::size_t>(frame.width());
    const auto h = static_cast<std::size_t>(frame.height());
    const auto cw = w / 2 + w % 2, ch = h / 2 + h % 2;
    Bytes result(image_size(frame.width(), frame.height()));

    // Share contiguous CPU planes; clone only strided/broadcast views.
    // Tensor::clone handles negative strides and row padding.
    const auto yplane =
        frame.planes()[0].is_contiguous() ? frame.planes()[0] : frame.planes()[0].clone();
    const auto y = yplane.contiguous_bytes();
    std::copy(y.begin(), y.end(), result.begin());

    const auto ysize = w * h;
    const auto csize = cw * ch;
    if (frame.format() == mpds::PixelFormat::YUV420P) {
        for (std::size_t i = 1; i < 3; ++i) {
            const auto copy =
                frame.planes()[i].is_contiguous() ? frame.planes()[i] : frame.planes()[i].clone();
            const auto plane = copy.contiguous_bytes();
            std::copy(plane.begin(), plane.end(), result.begin() + ysize + (i - 1) * csize);
        }
    } else {
        const auto copy =
            frame.planes()[1].is_contiguous() ? frame.planes()[1] : frame.planes()[1].clone();
        const auto uv = copy.contiguous_bytes();
        for (std::size_t i = 0; i < csize; ++i) {
            result[ysize + i] = uv[2 * i];
            result[ysize + csize + i] = uv[2 * i + 1];
        }
    }

    return result;
}

mpds::Image image_from_i420(std::uint32_t width, std::uint32_t height, Bytes bytes) {
    if (!width || !height || bytes.size() != image_size(width, height))
        throw std::invalid_argument("decoded I420 payload has invalid dimensions or byte count");

    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    const auto cw = w / 2 + w % 2, ch = h / 2 + h % 2;
    const auto chroma = cw * ch;

    auto storage = mpds::Buffer::from_vector(std::move(bytes));
    std::vector<mpds::Tensor> planes;
    planes.emplace_back(storage, "|u1", std::vector<std::size_t>{h, w});
    planes.emplace_back(storage, "|u1", std::vector<std::size_t>{ch, cw},
                        std::vector<std::ptrdiff_t>{static_cast<std::ptrdiff_t>(cw), 1}, w * h);
    planes.emplace_back(storage, "|u1", std::vector<std::size_t>{ch, cw},
                        std::vector<std::ptrdiff_t>{static_cast<std::ptrdiff_t>(cw), 1},
                        w * h + chroma);

    return mpds::Image(width, height, mpds::PixelFormat::YUV420P, std::move(planes));
}

} // namespace mpds::av
