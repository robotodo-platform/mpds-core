// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/dataset.hpp"
#include "mpds/datatypes/image.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>

#ifdef __EMSCRIPTEN__
#include "../../src/codecs/av_webcodecs/image.hpp"
#elif defined(MPDS_TEST_GSTREAMER_IMAGE)
#include "../../src/codecs/av_gstreamer/image.hpp"
#endif

namespace mpds::test {

// Test fixture input: use the luma bytes from legacy/reference planar
// samples, not their codec-specific chroma storage.
inline std::shared_ptr<const Image> image_from_luma(std::uint32_t width, std::uint32_t height,
                                                    Bytes bytes,
                                                    ImageFormat mode = ImageFormat::RGB) {
    const auto count = static_cast<std::size_t>(width) * height;
    if (bytes.size() < count)
        throw std::invalid_argument("test image lacks luma pixels");
    if (mode == ImageFormat::L) {
        bytes.resize(count);
        return std::make_shared<TensorImage>(width, height, mode,
                                             Buffer::from_vector(std::move(bytes)));
    }
    Bytes rgb(count * 3);
    for (std::size_t i = 0; i < count; ++i)
        std::fill_n(rgb.data() + 3 * i, 3, bytes[i]);
    return std::make_shared<TensorImage>(width, height, mode, Buffer::from_vector(std::move(rgb)));
}

#if defined(MPDS_TEST_GSTREAMER_IMAGE) && !defined(__EMSCRIPTEN__)
// Native planar fixtures belong to GStreamer rather than TensorImage.
inline std::shared_ptr<const Image> native_planar_image(std::uint32_t width, std::uint32_t height,
                                                        ImageFormat format, Bytes pixels) {
    if ((format != ImageFormat::YUV420P && format != ImageFormat::NV12) || (width % 2) ||
        (height % 2) || pixels.size() != static_cast<std::size_t>(width) * height * 3 / 2)
        throw std::invalid_argument("invalid native planar image fixture");

    GstVideoInfo info{};
    const auto gst_format =
        format == ImageFormat::YUV420P ? GST_VIDEO_FORMAT_I420 : GST_VIDEO_FORMAT_NV12;
    if (!gst_video_info_set_format(&info, gst_format, width, height))
        throw std::invalid_argument("invalid native image dimensions");
    const auto y_size = static_cast<std::size_t>(width) * height;
    info.stride[0] = static_cast<gint>(width);
    info.offset[1] = y_size;
    info.stride[1] = format == ImageFormat::YUV420P ? width / 2 : width;
    if (format == ImageFormat::YUV420P) {
        info.offset[2] = y_size + y_size / 4;
        info.stride[2] = width / 2;
    }
    info.size = pixels.size();

    auto owner = std::make_shared<Bytes>(std::move(pixels));
    auto* keep = new std::shared_ptr<Bytes>(owner);
    auto* raw = gst_buffer_new_wrapped_full(
        GST_MEMORY_FLAG_READONLY, owner->data(), owner->size(), 0, owner->size(), keep,
        [](gpointer ptr) { delete static_cast<std::shared_ptr<Bytes>*>(ptr); });
    if (!raw) {
        delete keep;
        throw std::bad_alloc();
    }
    auto buffer = std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)>(raw, gst_buffer_unref);
    if (!gst_buffer_add_video_meta_full(raw, GST_VIDEO_FRAME_FLAG_NONE, gst_format, width, height,
                                        GST_VIDEO_INFO_N_PLANES(&info), info.offset, info.stride))
        throw std::runtime_error("unable to attach native planar layout");
    auto caps = std::unique_ptr<GstCaps, decltype(&gst_caps_unref)>(gst_video_info_to_caps(&info),
                                                                    gst_caps_unref);
    auto* sample = gst_sample_new(buffer.get(), caps.get(), nullptr, nullptr);
    if (!sample)
        throw std::bad_alloc();
    return std::make_shared<codecs::detail::GStreamerImage>(
        std::shared_ptr<GstSample>(sample, gst_sample_unref), info, format);
}
#endif

inline Bytes image_bytes(const Image& image) {
    const auto width = static_cast<std::size_t>(image.width());
    const auto height = static_cast<std::size_t>(image.height());
    const auto format = image.format();
    const bool planar = format == ImageFormat::YUV420P || format == ImageFormat::NV12;
    const auto channels = format == ImageFormat::RGB24 ? 3u : 1u;
    if (!planar) {
        const auto tensor = image.tensor()->to_cpu();
        const auto& view = tensor->view();
        if (view.device.device_type != kDLCPU || view.dtype.code != kDLUInt ||
            view.dtype.bits != 8 || view.dtype.lanes != 1)
            throw std::runtime_error("test image requires CPU uint8 tensor");
        Bytes result(width * height * channels);
        const auto* first = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
        const auto pitch =
            view.strides ? view.strides[0] : static_cast<std::int64_t>(width * channels);
        for (std::size_t row = 0; row < height; ++row)
            std::memcpy(result.data() + row * width * channels,
                        first + static_cast<std::size_t>(pitch) * row, width * channels);
        return result;
    }
#if defined(MPDS_TEST_GSTREAMER_IMAGE) && !defined(__EMSCRIPTEN__)
    if (auto* native = codecs::detail::native_image_sample(image)) {
        auto* buffer = gst_sample_get_buffer(native);
        GstVideoInfo info{};
        const auto gst_format =
            format == ImageFormat::YUV420P ? GST_VIDEO_FORMAT_I420 : GST_VIDEO_FORMAT_NV12;
        if (!gst_video_info_set_format(&info, gst_format, width, height))
            throw std::runtime_error("test cannot construct native video format");
        GstVideoFrame frame{};
        if (!gst_video_frame_map(&frame, &info, buffer, GST_MAP_READ))
            throw std::runtime_error("test cannot map native video frame");
        const auto unmap = [](GstVideoFrame* value) { gst_video_frame_unmap(value); };
        std::unique_ptr<GstVideoFrame, decltype(unmap)> mapped(&frame, unmap);
        Bytes packed(width * height * 3 / 2);
        std::size_t offset = 0;
        const int planes = format == ImageFormat::YUV420P ? 3 : 2;
        for (int plane = 0; plane < planes; ++plane) {
            const auto rows = plane == 0 ? height : height / 2;
            const auto row_bytes = plane == 0                       ? width
                                   : format == ImageFormat::YUV420P ? width / 2
                                                                    : width;
            for (std::size_t row = 0; row < rows; ++row)
                std::memcpy(packed.data() + offset + row * row_bytes,
                            static_cast<const std::uint8_t*>(
                                GST_VIDEO_FRAME_PLANE_DATA(mapped.get(), plane)) +
                                row * GST_VIDEO_FRAME_PLANE_STRIDE(mapped.get(), plane),
                            row_bytes);
            offset += rows * row_bytes;
        }
        return packed;
    }
#endif
    throw std::invalid_argument("unsupported image backend in test pixel inspection");
}

inline Bytes image_bytes(const std::shared_ptr<const Image>& image) {
    return image_bytes(*image);
}

inline Bytes image_bytes(const Value& value) {
    return image_bytes(std::get<std::shared_ptr<const Image>>(value));
}

} // namespace mpds::test
