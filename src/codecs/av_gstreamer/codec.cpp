// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include <optional>
#include <string>
#include <string_view>

namespace mpds::codecs::detail {

enum class VideoSampleEntry { Avc1, Avc3, Hvc1, Hev1, Av01, Mp4v };

struct VideoCodecIdentifier {
    VideoSampleEntry sample_entry;
    std::string_view parameters;
};

inline std::optional<VideoCodecIdentifier>
parse_video_codec_identifier(std::string_view value) noexcept {
    const auto separator = value.find('.');
    const auto sample_entry = value.substr(0, separator);
    const auto parameters =
        separator == std::string_view::npos ? std::string_view{} : value.substr(separator + 1);
    if (separator != std::string_view::npos && parameters.empty())
        return std::nullopt;

    if (sample_entry == "avc1")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Avc1,
            .parameters = parameters,
        };
    if (sample_entry == "avc3")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Avc3,
            .parameters = parameters,
        };
    if (sample_entry == "hvc1")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Hvc1,
            .parameters = parameters,
        };
    if (sample_entry == "hev1")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Hev1,
            .parameters = parameters,
        };
    if (sample_entry == "av01")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Av01,
            .parameters = parameters,
        };
    if (sample_entry == "mp4v" && parameters == "6C")
        return VideoCodecIdentifier{
            .sample_entry = VideoSampleEntry::Mp4v,
            .parameters = parameters,
        };
    return std::nullopt;
}

inline std::string format_video_codec_identifier(VideoSampleEntry sample_entry,
                                                 std::string_view parameters) {
    std::string result;
    switch (sample_entry) {
    case VideoSampleEntry::Avc1:
        result = "avc1";
        break;
    case VideoSampleEntry::Avc3:
        result = "avc3";
        break;
    case VideoSampleEntry::Hvc1:
        result = "hvc1";
        break;
    case VideoSampleEntry::Hev1:
        result = "hev1";
        break;
    case VideoSampleEntry::Av01:
        result = "av01";
        break;
    case VideoSampleEntry::Mp4v:
        result = "mp4v";
        break;
    }
    if (!parameters.empty()) {
        result.push_back('.');
        result.append(parameters);
    }
    return result;
}

inline bool is_avc(VideoSampleEntry entry) noexcept {
    return entry == VideoSampleEntry::Avc1 || entry == VideoSampleEntry::Avc3;
}

inline bool is_hevc(VideoSampleEntry entry) noexcept {
    return entry == VideoSampleEntry::Hvc1 || entry == VideoSampleEntry::Hev1;
}

} // namespace mpds::codecs::detail

#include "../../utils/async_event.hpp"
#include "../../utils/scope_exit.hpp"

#include "contexts.hpp"
#include "codec_nvidia.hpp"
#include "image.hpp"
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/errors.hpp"
#include "pipeline.hpp"
#include "timestamps.hpp"
#ifdef MPDS_HAS_GSTREAMER_CUDA
#include "../../utils/cuda.hpp"
#endif
#ifdef MPDS_HAS_GSTREAMER_CUDA
#endif
#ifdef MPDS_HAS_GSTREAMER_CUDA
#endif
#include <gpac/bitstream.h>
#include <gpac/mpeg4_odf.h>
#include <gpac/tools.h>
extern "C" {
#include <gpac/internal/media_dev.h>
}
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/pbutils/pbutils.h>
#include <gst/video/video.h>
#include <gst/video/gstvideoencoder.h>
#ifdef MPDS_HAS_GSTREAMER_CUDA
#include <gst/cuda/gstcudacontext.h>
#if __has_include(<gst/cuda/gstcudaconverter.h>)
#include <gst/cuda/gstcudaconverter.h>
#define MPDS_HAS_GST_CUDA_CONVERTER 1
#endif
#include <gst/cuda/gstcudaloader.h>
#include <gst/cuda/gstcudamemory.h>
#include <gst/cuda/gstcudastream.h>
#include <gst/cuda/gstcudautils.h>
#endif
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>

namespace mpds::codecs::detail {
namespace {
GstVideoFormat gst_format_for_image(ImageFormat format) {
    switch (format) {
    case ImageFormat::RGB24:
        return GST_VIDEO_FORMAT_RGB;
    case ImageFormat::GRAY8:
        return GST_VIDEO_FORMAT_GRAY8;
    case ImageFormat::YUV420P:
        return GST_VIDEO_FORMAT_I420;
    case ImageFormat::NV12:
        return GST_VIDEO_FORMAT_NV12;
    }
    throw std::invalid_argument("unsupported image pixel format: " +
                                std::to_string(static_cast<int>(format)));
}

struct ConverterKey {
    GstVideoFormat src_format;
    GstVideoFormat dst_format;
    int width;
    int height;
    int src_range;
    int src_matrix;
    int src_transfer;
    int src_primaries;
    bool operator==(const ConverterKey&) const = default;
};

ConverterKey converter_key(const GstVideoInfo& src, const GstVideoInfo& dst) {
    return {
        .src_format = GST_VIDEO_INFO_FORMAT(&src),
        .dst_format = GST_VIDEO_INFO_FORMAT(&dst),
        .width = GST_VIDEO_INFO_WIDTH(&src),
        .height = GST_VIDEO_INFO_HEIGHT(&src),
        .src_range = static_cast<int>(src.colorimetry.range),
        .src_matrix = static_cast<int>(src.colorimetry.matrix),
        .src_transfer = static_cast<int>(src.colorimetry.transfer),
        .src_primaries = static_cast<int>(src.colorimetry.primaries),
    };
}

GstVideoConverter* cached_cpu_converter(const GstVideoInfo& src, const GstVideoInfo& dst) {
    struct Entry {
        ConverterKey key;
        std::unique_ptr<GstVideoConverter, decltype(&gst_video_converter_free)> converter;
    };
    thread_local std::deque<Entry> cache;
    const auto key = converter_key(src, dst);
    for (auto it = cache.begin(); it != cache.end(); ++it) {
        if (it->key == key)
            return it->converter.get();
    }
    auto* raw = gst_video_converter_new(&src, &dst, nullptr);
    if (!raw)
        throw std::runtime_error("unable to create GStreamer video converter");
    if (cache.size() >= 8)
        cache.pop_front();
    cache.push_back(Entry{key, {raw, &gst_video_converter_free}});
    return cache.back().converter.get();
}

#ifdef MPDS_HAS_GST_CUDA_CONVERTER
GstCudaConverter* cached_cuda_converter(const GstVideoInfo& src, const GstVideoInfo& dst,
                                        GstCudaContext* context, int device_id) {
    struct Entry {
        ConverterKey key;
        int device_id;
        GstCudaContext* context;
        std::unique_ptr<GstCudaConverter, decltype(&gst_object_unref)> converter;
    };
    thread_local std::deque<Entry> cache;
    const auto key = converter_key(src, dst);
    for (auto it = cache.begin(); it != cache.end(); ++it) {
        if (it->key == key && it->device_id == device_id && it->context == context)
            return it->converter.get();
    }
    auto* raw = gst_cuda_converter_new(&src, &dst, context, nullptr);
    if (!raw)
        throw std::runtime_error("unable to create GStreamer CUDA video converter");
    if (cache.size() >= 8)
        cache.pop_front();
    cache.push_back(Entry{key, device_id, context, {raw, &gst_object_unref}});
    return cache.back().converter.get();
}
#endif
} // namespace

std::vector<std::shared_ptr<const Tensor>> GStreamerImage::planes() const {
    auto* caps = gst_sample_get_caps(sample_.get());
    const auto* features = caps ? gst_caps_get_features(caps, 0) : nullptr;
    const bool cuda = features && !gst_caps_features_is_any(features) &&
                      gst_caps_features_contains(features, "memory:CUDAMemory");
    if (!cuda && (!features || gst_caps_features_is_any(features) ||
                  !gst_caps_features_contains(features, GST_CAPS_FEATURE_MEMORY_SYSTEM_MEMORY)))
        throw UnsupportedError("GStreamer Image plane views require system or CUDA memory");

    struct Mapping {
        std::shared_ptr<GstSample> sample;
        GstVideoFrame frame{};
        bool mapped = false;
        explicit Mapping(std::shared_ptr<GstSample> value) : sample(std::move(value)) {}
        ~Mapping() {
            if (mapped)
                gst_video_frame_unmap(&frame);
        }
    };
    auto owner = std::make_shared<Mapping>(sample_);
    DeviceSpec device{DeviceType::CPU, 0};
    GstMapFlags map_flags = GST_MAP_READ;
#ifdef MPDS_HAS_GSTREAMER_CUDA
    CUcontext producer_context = nullptr;
    CUstream producer_stream = nullptr;
    if (cuda) {
        auto* buffer = gst_sample_get_buffer(sample_.get());
        if (!buffer || gst_buffer_n_memory(buffer) != 1)
            throw std::runtime_error(
                "CUDA Image requires one GStreamer CUDA allocation: n_memory=" +
                std::to_string(buffer ? gst_buffer_n_memory(buffer) : 0));
        auto* memory = gst_buffer_peek_memory(buffer, 0);
        if (!gst_is_cuda_memory(memory))
            throw std::runtime_error("CUDA Image caps do not match its allocation");
        auto* gpu = GST_CUDA_MEMORY_CAST(memory);
        int cuda_device = -1;
        g_object_get(gpu->context, "cuda-device-id", &cuda_device, nullptr);
        if (cuda_device < 0)
            throw std::runtime_error("GStreamer CUDA allocation has no device identity: id=" +
                                     std::to_string(cuda_device));
        auto* stream = gst_cuda_memory_get_stream(gpu);
        producer_context = reinterpret_cast<CUcontext>(gst_cuda_context_get_handle(gpu->context));
        producer_stream = stream ? reinterpret_cast<CUstream>(gst_cuda_stream_get_handle(stream))
                                 : nullptr;
        device = {DeviceType::CUDA, cuda_device};
        map_flags = static_cast<GstMapFlags>(GST_MAP_READ | GST_MAP_CUDA);
    }
#else
    if (cuda)
        throw UnsupportedError("GStreamer CUDA memory support was not built");
#endif
    auto info = info_;
    if (!gst_video_frame_map(&owner->frame, &info, gst_sample_get_buffer(sample_.get()), map_flags))
        throw std::runtime_error("unable to map GStreamer image pixels");
    owner->mapped = true;
#ifdef MPDS_HAS_GSTREAMER_CUDA
    if (cuda)
        utils::synchronize_cuda_stream(producer_context, producer_stream);
#endif

    const auto w = static_cast<std::size_t>(width());
    const auto h = static_cast<std::size_t>(height());
    const TensorDType u8{TensorDTypeCode::UInt, 8, 1};

    auto make_plane = [&](std::size_t plane, std::size_t rows, std::size_t cols,
                          std::size_t channels) {
        const auto row_bytes = cols * channels;
        const auto stride = GST_VIDEO_FRAME_PLANE_STRIDE(&owner->frame, plane);
        if (stride <= 0 || static_cast<std::size_t>(stride) < row_bytes)
            throw std::runtime_error("invalid GStreamer image stride: plane=" +
                                     std::to_string(plane) + ", stride=" + std::to_string(stride) +
                                     ", min=" + std::to_string(row_bytes));
        const auto size = (rows - 1) * static_cast<std::size_t>(stride) + row_bytes;
        auto buffer =
            Buffer::wrap(owner, GST_VIDEO_FRAME_PLANE_DATA(&owner->frame, plane), size, device);
        if (channels > 1)
            return Tensor::from_buffer(
                std::move(buffer), u8,
                {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cols),
                 static_cast<std::int64_t>(channels)},
                std::vector<std::int64_t>{stride, static_cast<std::int64_t>(channels), 1});
        return Tensor::from_buffer(
            std::move(buffer), u8,
            {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cols)},
            std::vector<std::int64_t>{stride, 1});
    };

    if (format_ == ImageFormat::RGB24)
        return {make_plane(0, h, w, 3)};
    if (format_ == ImageFormat::GRAY8)
        return {make_plane(0, h, w, 1)};
    if (format_ == ImageFormat::NV12)
        return {make_plane(0, h, w, 1), make_plane(1, h / 2, w / 2, 2)};
    if (format_ == ImageFormat::YUV420P)
        return {make_plane(0, h, w, 1), make_plane(1, h / 2, w / 2, 1),
                make_plane(2, h / 2, w / 2, 1)};
    throw std::invalid_argument("unsupported GStreamer image format: " +
                                std::to_string(static_cast<int>(format_)));
}

std::shared_ptr<const Tensor> GStreamerImage::to_tensor() const {
    if (format_ == ImageFormat::YUV420P || format_ == ImageFormat::NV12)
        throw std::logic_error(
            "planar Image has no single tensor view; color conversion is not implicit");
    return planes()[0];
}

std::shared_ptr<const Image> GStreamerImage::reformat(ImageFormat target) const {
    if (target == format_)
        return std::make_shared<GStreamerImage>(sample_, info_, format_);

    auto* caps = gst_sample_get_caps(sample_.get());
    const auto* features = caps ? gst_caps_get_features(caps, 0) : nullptr;
    const bool cuda = features && !gst_caps_features_is_any(features) &&
                      gst_caps_features_contains(features, "memory:CUDAMemory");
    if (!cuda && (!features || gst_caps_features_is_any(features) ||
                  !gst_caps_features_contains(features, GST_CAPS_FEATURE_MEMORY_SYSTEM_MEMORY)))
        throw UnsupportedError("GStreamer Image reformat requires system or CUDA memory");

    const auto dst_gst_format = gst_format_for_image(target);
    if ((target == ImageFormat::YUV420P || target == ImageFormat::NV12) &&
        ((width() | height()) & 1))
        throw std::invalid_argument("4:2:0 target format requires even dimensions: " +
                                    std::to_string(width()) + "x" + std::to_string(height()));

    GstVideoInfo dst_info{};
    if (!gst_video_info_set_format(&dst_info, dst_gst_format, width(), height()))
        throw std::runtime_error("unable to configure GStreamer target video format");

    if (cuda) {
#ifdef MPDS_HAS_GST_CUDA_CONVERTER
        auto* src_buffer = gst_sample_get_buffer(sample_.get());
        if (!src_buffer || gst_buffer_n_memory(src_buffer) != 1)
            throw std::runtime_error("CUDA Image reformat requires one GStreamer CUDA allocation");
        auto* memory = gst_buffer_peek_memory(src_buffer, 0);
        if (!gst_is_cuda_memory(memory))
            throw std::runtime_error("CUDA Image caps do not match its allocation");
        auto* gpu = GST_CUDA_MEMORY_CAST(memory);
        int cuda_device = -1;
        g_object_get(gpu->context, "cuda-device-id", &cuda_device, nullptr);
        if (cuda_device < 0)
            throw std::runtime_error("GStreamer CUDA allocation has no device identity");
        auto* stream = gst_cuda_memory_get_stream(gpu);
        auto* dst_mem = gst_cuda_allocator_alloc(nullptr, gpu->context, stream, &dst_info);
        if (!dst_mem)
            throw std::runtime_error("unable to allocate GStreamer CUDA output image");
        std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> dst_buf(gst_buffer_new(),
                                                                        &gst_buffer_unref);
        if (!dst_buf) {
            gst_memory_unref(dst_mem);
            throw std::bad_alloc();
        }
        gst_buffer_append_memory(dst_buf.get(), dst_mem);
        gst_buffer_add_video_meta_full(dst_buf.get(), GST_VIDEO_FRAME_FLAG_NONE, dst_gst_format,
                                       width(), height(), GST_VIDEO_INFO_N_PLANES(&dst_info),
                                       dst_info.offset, dst_info.stride);
        GstVideoFrame src_frame{}, dst_frame{};
        auto src_info = info_;
        const auto read_flags = static_cast<GstMapFlags>(GST_MAP_READ | GST_MAP_CUDA);
        const auto write_flags = static_cast<GstMapFlags>(GST_MAP_WRITE | GST_MAP_CUDA);
        if (!gst_video_frame_map(&src_frame, &src_info, src_buffer, read_flags))
            throw std::runtime_error("unable to map source CUDA image for reformat");
        struct Unmap {
            GstVideoFrame* frame;
            ~Unmap() { gst_video_frame_unmap(frame); }
        } unmap_src{&src_frame};
        if (!gst_video_frame_map(&dst_frame, &dst_info, dst_buf.get(), write_flags))
            throw std::runtime_error("unable to map target CUDA image for reformat");
        Unmap unmap_dst{&dst_frame};
        auto* converter = cached_cuda_converter(src_info, dst_info, gpu->context, cuda_device);
        const auto cu_stream =
            stream ? reinterpret_cast<CUstream>(gst_cuda_stream_get_handle(stream)) : nullptr;
        if (!gst_cuda_converter_convert_frame(converter, &src_frame, &dst_frame, cu_stream))
            throw std::runtime_error("GStreamer CUDA image reformat failed");
        std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> dst_caps(
            gst_video_info_to_caps(&dst_info), &gst_caps_unref);
        if (!dst_caps)
            throw std::runtime_error("unable to create target CUDA video caps");
        gst_caps_set_features(dst_caps.get(), 0,
                              gst_caps_features_new("memory:CUDAMemory", nullptr));
        auto* raw_sample = gst_sample_new(dst_buf.get(), dst_caps.get(), nullptr, nullptr);
        if (!raw_sample)
            throw std::bad_alloc();
        std::shared_ptr<GstSample> retained(raw_sample, &gst_sample_unref);
        return std::make_shared<GStreamerImage>(std::move(retained), dst_info, target);
#else
        throw UnsupportedError("GStreamer CUDA image reformat support was not built");
#endif
    }

    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> dst_buf(
        gst_buffer_new_allocate(nullptr, dst_info.size, nullptr), &gst_buffer_unref);
    if (!dst_buf)
        throw std::bad_alloc();
    GstVideoFrame src_frame{}, dst_frame{};
    auto src_info = info_;
    if (!gst_video_frame_map(&src_frame, &src_info, gst_sample_get_buffer(sample_.get()),
                             GST_MAP_READ))
        throw std::runtime_error("unable to map source GStreamer image for reformat");
    struct Unmap {
        GstVideoFrame* frame;
        ~Unmap() { gst_video_frame_unmap(frame); }
    } unmap_src{&src_frame};
    if (!gst_video_frame_map(&dst_frame, &dst_info, dst_buf.get(), GST_MAP_WRITE))
        throw std::runtime_error("unable to map target GStreamer image for reformat");
    Unmap unmap_dst{&dst_frame};

    auto* converter = cached_cpu_converter(src_info, dst_info);
    gst_video_converter_frame(converter, &src_frame, &dst_frame);

    std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> dst_caps(
        gst_video_info_to_caps(&dst_info), &gst_caps_unref);
    if (!dst_caps)
        throw std::runtime_error("unable to create target GStreamer video caps");
    auto* raw_sample = gst_sample_new(dst_buf.get(), dst_caps.get(), nullptr, nullptr);
    if (!raw_sample)
        throw std::bad_alloc();
    std::shared_ptr<GstSample> retained(raw_sample, &gst_sample_unref);
    return std::make_shared<GStreamerImage>(std::move(retained), dst_info, target);
}
} // namespace mpds::codecs::detail

namespace mpds::codecs {
using detail::GStreamerCaps;
using detail::GStreamerElement;
using detail::GStreamerImage;
using detail::GStreamerPipeline;
using detail::NvidiaDtsReconstructor;
using detail::from_gst;
using detail::stream_timestamp;
using detail::to_gst;
#ifdef MPDS_HAS_GSTREAMER_CUDA
class GStreamerCudaContext {
  public:
    explicit GStreamerCudaContext(unsigned int device_id)
        : handle(gst_cuda_context_new(device_id)), device_id(device_id) {
        if (!handle)
            throw std::runtime_error("GStreamer CUDA context creation failed: cuda:" +
                                     std::to_string(device_id));
    }

    ~GStreamerCudaContext() {
        gst_object_unref(handle);
    }

    GStreamerCudaContext(const GStreamerCudaContext&) = delete;
    GStreamerCudaContext& operator=(const GStreamerCudaContext&) = delete;
    GstCudaContext* handle;
    unsigned int device_id;
};
#endif

namespace {
std::string encoded_media_type(std::string_view codec) {
    const auto identifier = codecs::detail::parse_video_codec_identifier(codec);
    if (!identifier)
        throw std::invalid_argument("unsupported GStreamer codec: " + std::string(codec));
    switch (identifier->sample_entry) {
    case codecs::detail::VideoSampleEntry::Avc1:
    case codecs::detail::VideoSampleEntry::Avc3:
        return "video/x-h264";
    case codecs::detail::VideoSampleEntry::Hvc1:
    case codecs::detail::VideoSampleEntry::Hev1:
        return "video/x-h265";
    case codecs::detail::VideoSampleEntry::Av01:
        return "video/x-av1";
    case codecs::detail::VideoSampleEntry::Mp4v:
        return "image/jpeg";
    }
    throw std::invalid_argument("unsupported GStreamer codec: " + std::string(codec));
}

void initialize() {
    static std::once_flag once;
    std::call_once(once, [] { gst_init(nullptr, nullptr); });
}

bool link_elements(GstElement* source, GstElement* sink) {
    // Template-cap checks avoid expensive current-caps queries during pipeline
    // construction; GStreamer negotiates the configured caps when data flows.
    // Fall back to automatic pad selection if the named fast path cannot link.
    constexpr auto checks = static_cast<GstPadLinkCheck>(
        GST_PAD_LINK_CHECK_HIERARCHY | GST_PAD_LINK_CHECK_TEMPLATE_CAPS);
    if (gst_element_link_pads_full(source, "src", sink, "sink", checks))
        return true;
    return gst_element_link(source, sink) != FALSE;
}

GstCaps* build_caps(const GStreamerCaps& spec) {
    if (spec.media_type.empty())
        throw std::invalid_argument("empty GStreamer media type");
    auto* caps = gst_caps_new_empty_simple(spec.media_type.c_str());
    if (!caps)
        throw std::runtime_error("GStreamer caps allocation failed");
    for (const auto& [name, value] : spec.strings)
        gst_caps_set_simple(caps, name.c_str(), G_TYPE_STRING, value.c_str(), nullptr);
    for (const auto& [name, value] : spec.integers)
        gst_caps_set_simple(caps, name.c_str(), G_TYPE_INT, value, nullptr);
    for (const auto& [name, value] : spec.booleans)
        gst_caps_set_simple(caps, name.c_str(), G_TYPE_BOOLEAN, value, nullptr);
    if (spec.memory_feature) {
        if (spec.memory_feature->empty()) {
            gst_caps_unref(caps);
            throw std::invalid_argument("empty GStreamer caps memory feature");
        }
        auto* features = gst_caps_features_new(spec.memory_feature->c_str(), nullptr);
        gst_caps_set_features(caps, 0, features);
    }
    if (spec.framerate) {
        const auto [numerator, denominator] = *spec.framerate;
        if (numerator < 0 || denominator <= 0) {
            gst_caps_unref(caps);
            throw std::invalid_argument("invalid GStreamer framerate: " +
                                        std::to_string(numerator) + "/" +
                                        std::to_string(denominator));
        }
        gst_caps_set_simple(caps, "framerate", GST_TYPE_FRACTION, numerator, denominator, nullptr);
    }
    return caps;
}

void configure_element(GstElement* element, const GStreamerElement& spec) {
    for (const auto& [name, input] : spec.properties) {
        auto* property = g_object_class_find_property(G_OBJECT_GET_CLASS(element), name.c_str());
        if (!property || !(property->flags & G_PARAM_WRITABLE))
            throw std::invalid_argument("unknown or read-only GStreamer property: " + spec.factory +
                                        "." + name);
        const auto type = G_PARAM_SPEC_VALUE_TYPE(property);
        GValue value = G_VALUE_INIT;
        g_value_init(&value, type);
        const bool converted = type == G_TYPE_STRING
                                   ? (g_value_set_string(&value, input.c_str()), true)
                                   : gst_value_deserialize(&value, input.c_str());
        if (!converted) {
            g_value_unset(&value);
            throw std::invalid_argument("invalid GStreamer property value: " + spec.factory + "." +
                                        name + "=" + input);
        }

        // GObject otherwise clamps some out-of-range values (or merely
        // warns for invalid enums) and leaves a pipeline configured
        // differently from the caller's requested hardware parameters.
        if (g_param_value_validate(property, &value)) {
            g_value_unset(&value);
            throw std::invalid_argument("invalid GStreamer property value: " + spec.factory + "." +
                                        name + "=" + input);
        }

        g_object_set_property(G_OBJECT(element), name.c_str(), &value);
        g_value_unset(&value);
    }
}

GstVideoFormat gst_pixel_format(mpds::ImageFormat format) {
    switch (format) {
    case mpds::ImageFormat::RGB24:
        return GST_VIDEO_FORMAT_RGB;
    case mpds::ImageFormat::GRAY8:
        return GST_VIDEO_FORMAT_GRAY8;
    case mpds::ImageFormat::YUV420P:
        return GST_VIDEO_FORMAT_I420;
    case mpds::ImageFormat::NV12:
        return GST_VIDEO_FORMAT_NV12;
    }
    throw std::invalid_argument("unsupported image pixel format: " +
                                std::to_string(static_cast<int>(format)));
}

const char* gst_pixel_format_name(mpds::ImageFormat format) {
    switch (format) {
    case mpds::ImageFormat::RGB24:
        return "RGB";
    case mpds::ImageFormat::GRAY8:
        return "GRAY8";
    case mpds::ImageFormat::YUV420P:
        return "I420";
    case mpds::ImageFormat::NV12:
        return "NV12";
    }
    throw std::invalid_argument("unsupported image pixel format: " +
                                std::to_string(static_cast<int>(format)));
}

mpds::ImageFormat image_pixel_format(GstVideoFormat format) {
    switch (format) {
    case GST_VIDEO_FORMAT_RGB:
        return mpds::ImageFormat::RGB24;
    case GST_VIDEO_FORMAT_GRAY8:
        return mpds::ImageFormat::GRAY8;
    case GST_VIDEO_FORMAT_I420:
        return mpds::ImageFormat::YUV420P;
    case GST_VIDEO_FORMAT_NV12:
        return mpds::ImageFormat::NV12;
    default:
        throw std::runtime_error(std::string("unsupported GStreamer image output: ") +
                                 gst_video_format_to_string(format));
    }
}

struct ImagePlaneView {
    Buffer buffer;
    std::size_t row_stride;
    std::size_t row_bytes;
    std::size_t rows;
    std::size_t cols;
    std::size_t channels;
    bool row_packed = true;
    std::int64_t s0 = 0;
    std::int64_t s1 = 0;
    std::int64_t s2 = 0;
};

struct ImagePlanes {
    std::vector<ImagePlaneView> planes;
    DeviceSpec device;
};

ImagePlanes extract_image_planes(const mpds::Image& image) {
    auto tensors = image.planes();
    if (tensors.empty())
        throw std::invalid_argument("Image has no planes");
    ImagePlanes result{};
    result.planes.reserve(tensors.size());
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& tensor = tensors[i];
        if (!tensor)
            throw std::invalid_argument("Image plane tensor is null");
        auto managed = std::shared_ptr<DLManagedTensorVersioned>(
            tensor->to_dlpack(), [](DLManagedTensorVersioned* value) {
                if (value && value->deleter)
                    value->deleter(value);
            });
        const auto& view = managed->dl_tensor;
        if (view.ndim != 2 && view.ndim != 3)
            throw std::invalid_argument("GStreamer Image plane must be 2D or 3D");
        const auto rows = static_cast<std::size_t>(view.shape[0]);
        const auto cols = static_cast<std::size_t>(view.shape[1]);
        const auto channels = view.ndim == 3 ? static_cast<std::size_t>(view.shape[2]) : 1u;
        const auto row_bytes = cols * channels;
        if (row_bytes > static_cast<std::size_t>(G_MAXINT))
            throw std::invalid_argument("GStreamer plane row width exceeds integer range: " +
                                        std::to_string(row_bytes));
        DeviceSpec device;
        if (view.device.device_type == kDLCPU)
            device = {DeviceType::CPU, view.device.device_id};
        else if (view.device.device_type == kDLCUDA)
            device = {DeviceType::CUDA, view.device.device_id};
        else
            throw UnsupportedError(
                "GStreamer Image input requires CPU or CUDA storage: device_type=" +
                std::to_string(view.device.device_type));
        if (i == 0)
            result.device = device;
        else if (device != result.device)
            throw std::invalid_argument("Image planes must reside on the same device");

        bool row_packed = true;
        std::size_t row_stride = row_bytes;
        std::int64_t s0 = static_cast<std::int64_t>(row_bytes);
        std::int64_t s1 = static_cast<std::int64_t>(channels);
        std::int64_t s2 = 1;
        if (view.strides) {
            s0 = view.strides[0];
            s1 = view.strides[1];
            s2 = view.ndim == 3 ? view.strides[2] : 1;
            const bool channel_ok = (channels == 1) || (s2 == 1);
            const bool pixel_ok = (cols == 1) || (s1 == static_cast<std::int64_t>(channels));
            const bool row_ok =
                (rows == 1) || (s0 >= 0 && s0 <= G_MAXINT &&
                                static_cast<std::uint64_t>(s0) >= row_bytes);
            if (channel_ok && pixel_ok && row_ok) {
                row_stride = rows == 1 ? row_bytes : static_cast<std::size_t>(s0);
            } else {
                row_packed = false;
            }
        }

        if (!row_packed && device.type == DeviceType::CPU) {
            // Lazily pack arbitrary-strided CPU plane into GstVideoMeta-compatible bytes.
            auto packed = tensor->to_buffer();
            result.planes.push_back(ImagePlaneView{
                .buffer = std::move(packed),
                .row_stride = row_bytes,
                .row_bytes = row_bytes,
                .rows = rows,
                .cols = cols,
                .channels = channels,
                .row_packed = true,
                .s0 = static_cast<std::int64_t>(row_bytes),
                .s1 = static_cast<std::int64_t>(channels),
                .s2 = 1,
            });
            continue;
        }

        const auto* address = reinterpret_cast<const void*>(
            reinterpret_cast<std::uintptr_t>(view.data) + view.byte_offset);
        const auto size = row_packed ? (rows - 1) * row_stride + row_bytes : rows * row_bytes;
        result.planes.push_back(ImagePlaneView{
            .buffer = Buffer::wrap(std::move(managed), address, size, device),
            .row_stride = row_stride,
            .row_bytes = row_bytes,
            .rows = rows,
            .cols = cols,
            .channels = channels,
            .row_packed = row_packed,
            .s0 = s0,
            .s1 = s1,
            .s2 = s2,
        });
    }
    return result;
}

#ifdef MPDS_HAS_GSTREAMER_CUDA
constexpr const char* kPackU8Ptx = R"ptx(
.version 6.5
.target sm_50
.address_size 64
.visible .entry mpds_pack_u8_3d(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_channels,
    .param .u64 p_dst_pitch,
    .param .s64 p_s0,
    .param .s64 p_s1,
    .param .s64 p_s2
) {
    .reg .pred %p<2>;
    .reg .b16 %rs<2>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<16>;
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_cols];
    ld.param.u32 %r3, [p_channels];
    ld.param.u64 %rd3, [p_dst_pitch];
    ld.param.s64 %rd4, [p_s0];
    ld.param.s64 %rd5, [p_s1];
    ld.param.s64 %rd6, [p_s2];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r7, %r2;
    @%p1 bra DONE;
    mov.u32 %r8, %ctaid.y;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra DONE;
    mov.u32 %r4, %ctaid.z;
    setp.ge.u32 %p1, %r4, %r3;
    @%p1 bra DONE;
    cvt.u64.u32 %rd7, %r8;
    cvt.u64.u32 %rd8, %r7;
    cvt.u64.u32 %rd9, %r4;
    mul.lo.s64 %rd10, %rd7, %rd4;
    mad.lo.s64 %rd10, %rd8, %rd5, %rd10;
    mad.lo.s64 %rd10, %rd9, %rd6, %rd10;
    add.s64 %rd11, %rd2, %rd10;
    ld.global.u8 %rs1, [%rd11];
    cvt.u64.u32 %rd12, %r3;
    mul.lo.u64 %rd13, %rd7, %rd3;
    mad.lo.u64 %rd13, %rd8, %rd12, %rd13;
    add.u64 %rd13, %rd13, %rd9;
    add.u64 %rd14, %rd1, %rd13;
    st.global.u8 [%rd14], %rs1;
DONE:
    ret;
}
)ptx";

struct CudaInput {
    int device;
    GstCudaContext* context;
    GstCudaStream* stream;
    GstCudaAllocator* allocator;
    CUmodule pack_module = nullptr;
    CUfunction pack_kernel = nullptr;
    explicit CudaInput(int index)
        : device(index), context(gst_cuda_context_new(index)), stream(nullptr), allocator(nullptr) {
        if (!context)
            throw std::runtime_error("GStreamer CUDA input context creation failed: cuda:" +
                                     std::to_string(index));
        stream = gst_cuda_stream_new(context);
        if (!stream) {
            gst_object_unref(context);
            throw std::runtime_error("GStreamer CUDA input stream creation failed: cuda:" +
                                     std::to_string(index));
        }
        allocator = GST_CUDA_ALLOCATOR(g_object_new(GST_TYPE_CUDA_ALLOCATOR, nullptr));
        if (!allocator) {
            gst_cuda_stream_unref(stream);
            gst_object_unref(context);
            throw std::bad_alloc();
        }
    }
    CUfunction ensure_pack_kernel() {
        if (pack_kernel)
            return pack_kernel;
        if (!gst_cuda_context_push(context))
            throw std::runtime_error("unable to push GStreamer CUDA context for strided pack");
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        const CUresult load_rc = cuModuleLoadData(&mod, kPackU8Ptx);
        const CUresult fn_rc =
            load_rc == CUDA_SUCCESS ? cuModuleGetFunction(&fn, mod, "mpds_pack_u8_3d") : load_rc;
        gst_cuda_context_pop(nullptr);
        if (load_rc != CUDA_SUCCESS || fn_rc != CUDA_SUCCESS) {
            if (mod) {
                gst_cuda_context_push(context);
                cuModuleUnload(mod);
                gst_cuda_context_pop(nullptr);
            }
            throw std::runtime_error("unable to load CUDA strided-pack kernel");
        }
        pack_module = mod;
        pack_kernel = fn;
        return pack_kernel;
    }
    ~CudaInput() {
        if (pack_module && gst_cuda_context_push(context)) {
            cuModuleUnload(pack_module);
            gst_cuda_context_pop(nullptr);
        }
        gst_object_unref(allocator);
        gst_cuda_stream_unref(stream);
        gst_object_unref(context);
    }
    CudaInput(const CudaInput&) = delete;
    CudaInput& operator=(const CudaInput&) = delete;
};
#else
struct CudaInput {};
#endif

GstBuffer* wrap_image(const mpds::Image& image, [[maybe_unused]] CudaInput* cuda_input,
                      const ImagePlanes* image_planes) {
    if (auto* native = detail::native_image_sample(image))
        // Copy only the GstBuffer header: timestamp fields must be writable,
        // while the original GstSample keeps ownership of the pixel memory.
        return gst_buffer_copy(gst_sample_get_buffer(native));
    const auto owned_planes = image_planes ? std::optional<ImagePlanes>{} : extract_image_planes(image);
    const auto& planes = image_planes ? *image_planes : *owned_planes;

    GstVideoInfo info{};
    if (!gst_video_info_set_format(&info, gst_pixel_format(image.format()), image.width(),
                                   image.height()))
        throw std::invalid_argument("invalid GStreamer video dimensions: " +
                                    std::to_string(image.width()) + "x" +
                                    std::to_string(image.height()));
    if (planes.planes.size() != GST_VIDEO_INFO_N_PLANES(&info))
        throw std::invalid_argument("Image plane count does not match GStreamer video format");

    if (planes.device.type == DeviceType::CUDA) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
        if (!cuda_input || cuda_input->device != planes.device.id)
            throw std::invalid_argument(
                "CUDA Image device does not match the encoder input: got cuda:" +
                std::to_string(planes.device.id) +
                (cuda_input ? ", expected cuda:" + std::to_string(cuda_input->device)
                            : ", encoder expects CPU"));
        const auto base_addr = static_cast<CUdeviceptr>(
            reinterpret_cast<std::uintptr_t>(planes.planes[0].buffer.opaque_address()));
        const auto pointer_context = utils::validate_cuda_pointer(base_addr, planes.device.id);
        for (std::size_t i = 1; i < planes.planes.size(); ++i) {
            const auto addr = static_cast<CUdeviceptr>(
                reinterpret_cast<std::uintptr_t>(planes.planes[i].buffer.opaque_address()));
            (void)utils::validate_cuda_pointer(addr, planes.device.id);
        }
        // The Tensor/Image API does not carry CUDA stream state; synchronize
        // producer work inside this GStreamer backend before handing off memory.
        utils::synchronize_cuda_context(pointer_context);

        bool single_allocation = true;
        std::size_t span_end = 0;
        for (std::size_t i = 0; i < planes.planes.size(); ++i) {
            if (!planes.planes[i].row_packed) {
                single_allocation = false;
                break;
            }
            const auto addr = reinterpret_cast<std::uintptr_t>(planes.planes[i].buffer.opaque_address());
            if (addr < static_cast<std::uintptr_t>(base_addr)) {
                single_allocation = false;
                break;
            }
            const auto offset = addr - static_cast<std::uintptr_t>(base_addr);
            const auto end = offset + planes.planes[i].buffer.size();
            if (end < offset || end > static_cast<std::size_t>(G_MAXINT)) {
                single_allocation = false;
                break;
            }
            info.offset[i] = offset;
            info.stride[i] = static_cast<gint>(planes.planes[i].row_stride);
            span_end = std::max(span_end, end);
        }

        GstMemory* memory = nullptr;
        if (single_allocation) {
            info.size = span_end;
            auto owners = std::make_shared<std::vector<std::shared_ptr<const void>>>();
            owners->reserve(planes.planes.size());
            for (const auto& p : planes.planes)
                owners->push_back(p.buffer.owner());
            auto* owner_ptr = new std::shared_ptr<std::vector<std::shared_ptr<const void>>>(
                std::move(owners));
            memory = gst_cuda_allocator_alloc_wrapped(
                cuda_input->allocator, cuda_input->context, cuda_input->stream, &info, base_addr,
                owner_ptr, [](gpointer value) {
                    delete static_cast<std::shared_ptr<std::vector<std::shared_ptr<const void>>>*>(
                        value);
                });
            if (!memory) {
                delete owner_ptr;
                throw std::runtime_error("GStreamer cannot wrap external CUDA Image: " +
                                         std::to_string(image.width()) + "x" +
                                         std::to_string(image.height()) + " on cuda:" +
                                         std::to_string(planes.device.id));
            }
        } else {
            // Separate or arbitrary-strided CUDA plane allocations: pack into one CUDA GstMemory.
            gst_video_info_set_format(&info, gst_pixel_format(image.format()), image.width(),
                                      image.height());
            memory = gst_cuda_allocator_alloc(cuda_input->allocator, cuda_input->context,
                                              cuda_input->stream, &info);
            if (!memory)
                throw std::runtime_error("unable to allocate CUDA GstMemory for planar Image");
            GstMapInfo dst_map{};
            if (!gst_memory_map(memory, &dst_map,
                                static_cast<GstMapFlags>(GST_MAP_WRITE | GST_MAP_CUDA))) {
                gst_memory_unref(memory);
                throw std::runtime_error("unable to map CUDA GstMemory for planar Image");
            }
            const auto cu_stream = reinterpret_cast<CUstream>(
                gst_cuda_stream_get_handle(cuda_input->stream));
            const auto dst_base = reinterpret_cast<std::uintptr_t>(dst_map.data);
            for (std::size_t i = 0; i < planes.planes.size(); ++i) {
                const auto& p = planes.planes[i];
                if (p.row_packed) {
                    CUDA_MEMCPY2D copy{};
                    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                    copy.srcDevice = static_cast<CUdeviceptr>(
                        reinterpret_cast<std::uintptr_t>(p.buffer.opaque_address()));
                    copy.srcPitch = p.row_stride;
                    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                    copy.dstDevice = static_cast<CUdeviceptr>(dst_base + info.offset[i]);
                    copy.dstPitch = static_cast<std::size_t>(info.stride[i]);
                    copy.WidthInBytes = p.row_bytes;
                    copy.Height = p.rows;
                    if (cuMemcpy2DAsync(&copy, cu_stream) != CUDA_SUCCESS) {
                        gst_memory_unmap(memory, &dst_map);
                        gst_memory_unref(memory);
                        throw std::runtime_error("cuMemcpy2DAsync failed packing CUDA planar Image");
                    }
                } else {
                    auto fn = cuda_input->ensure_pack_kernel();
                    auto dst_ptr = static_cast<std::uint64_t>(dst_base + info.offset[i]);
                    auto src_ptr = static_cast<std::uint64_t>(
                        reinterpret_cast<std::uintptr_t>(p.buffer.opaque_address()));
                    auto rows_u32 = static_cast<std::uint32_t>(p.rows);
                    auto cols_u32 = static_cast<std::uint32_t>(p.cols);
                    auto ch_u32 = static_cast<std::uint32_t>(p.channels);
                    auto dst_pitch = static_cast<std::uint64_t>(info.stride[i]);
                    std::int64_t s0 = p.s0, s1 = p.s1, s2 = p.s2;
                    void* params[] = {&dst_ptr, &src_ptr, &rows_u32, &cols_u32, &ch_u32,
                                      &dst_pitch, &s0, &s1, &s2};
                    constexpr unsigned int block = 256;
                    const auto grid_x = static_cast<unsigned int>((cols_u32 + block - 1) / block);
                    if (!gst_cuda_context_push(cuda_input->context)) {
                        gst_memory_unmap(memory, &dst_map);
                        gst_memory_unref(memory);
                        throw std::runtime_error("unable to push CUDA context for strided pack");
                    }
                    const CUresult launch_rc = cuLaunchKernel(
                        fn, grid_x, rows_u32, ch_u32, block, 1, 1, 0, cu_stream, params, nullptr);
                    gst_cuda_context_pop(nullptr);
                    if (launch_rc != CUDA_SUCCESS) {
                        gst_memory_unmap(memory, &dst_map);
                        gst_memory_unref(memory);
                        throw std::runtime_error("CUDA strided-pack kernel launch failed");
                    }
                }
            }
            gst_memory_unmap(memory, &dst_map);
        }

        auto* buffer = gst_buffer_new();
        if (!buffer) {
            gst_memory_unref(memory);
            throw std::bad_alloc();
        }
        gst_buffer_append_memory(buffer, memory);
        if (!gst_buffer_add_video_meta_full(
                buffer, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_INFO_FORMAT(&info), image.width(),
                image.height(), GST_VIDEO_INFO_N_PLANES(&info), info.offset, info.stride)) {
            gst_buffer_unref(buffer);
            throw std::runtime_error("unable to attach CUDA Image layout: " +
                                     std::to_string(image.width()) + "x" +
                                     std::to_string(image.height()));
        }
        return buffer;
#else
        throw UnsupportedError("GStreamer CUDA memory support was not built");
#endif
    }

    if (planes.device.type != DeviceType::CPU)
        throw UnsupportedError("GStreamer Image input requires CPU or CUDA storage: " +
                               planes.device.serialize());
    auto* buffer = gst_buffer_new();
    if (!buffer)
        throw std::bad_alloc();
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> pending(buffer, gst_buffer_unref);
    std::size_t running_offset = 0;
    for (std::size_t i = 0; i < planes.planes.size(); ++i) {
        const auto& p = planes.planes[i];
        auto* owner = new std::shared_ptr<const void>(p.buffer.owner());
        auto* mem = gst_memory_new_wrapped(
            GST_MEMORY_FLAG_READONLY, const_cast<std::uint8_t*>(p.buffer.data()), p.buffer.size(),
            0, p.buffer.size(), owner,
            [](gpointer data) { delete static_cast<std::shared_ptr<const void>*>(data); });
        if (!mem) {
            delete owner;
            throw std::bad_alloc();
        }
        gst_buffer_append_memory(buffer, mem);
        info.offset[i] = running_offset;
        info.stride[i] = static_cast<gint>(p.row_stride);
        running_offset += p.buffer.size();
    }
    if (!gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE,
                                        GST_VIDEO_INFO_FORMAT(&info), image.width(),
                                        image.height(), GST_VIDEO_INFO_N_PLANES(&info),
                                        info.offset, info.stride))
        throw std::runtime_error("unable to attach native Image layout: " +
                                 std::to_string(image.width()) + "x" +
                                 std::to_string(image.height()));
    return pending.release();
}

std::optional<VideoConfig> output_config_from_caps(const GstCaps* caps, std::string_view codec) {
    if (caps == nullptr || gst_caps_is_empty(caps))
        return std::nullopt;
    const auto requested = codecs::detail::parse_video_codec_identifier(codec);
    if (!requested)
        return std::nullopt;
    const auto* structure = gst_caps_get_structure(caps, 0);
    const auto* media = gst_structure_get_name(structure);
    const auto* format = gst_structure_get_string(structure, "stream-format");
    if (const auto expected = encoded_media_type(codec); expected != media)
        throw std::runtime_error("GStreamer output caps do not match configured codec: expected " +
                                 expected + ", got " + std::string(media ? media : "<null>"));
    if (requested->sample_entry == codecs::detail::VideoSampleEntry::Av01 && format &&
        g_strcmp0(format, "obu-stream") != 0)
        throw std::runtime_error("GStreamer AV1 output is not in OBU stream format: " +
                                 std::string(format));

    // Let GStreamer interpret the negotiated codec configuration. pbutils
    // does not preserve MP4 sample-entry variants, which are identified by
    // the negotiated stream-format field rather than the encoder request.
    std::string identity = std::string(codec);
#if GST_CHECK_VERSION(1, 20, 0)
    std::unique_ptr<gchar, decltype(&g_free)> discovered(
        gst_codec_utils_caps_get_mime_codec(const_cast<GstCaps*>(caps)), &g_free);
    if (!discovered)
        throw std::runtime_error("GStreamer did not negotiate a supported codec identity for " +
                                 std::string(codec));
    identity = discovered.get();
#endif
    if (requested->sample_entry == codecs::detail::VideoSampleEntry::Mp4v && identity == "mjpg")
        identity = "mp4v.6C";
    else if (const auto negotiated = codecs::detail::parse_video_codec_identifier(identity)) {
        if (g_strcmp0(format, "avc3") == 0 &&
            negotiated->sample_entry == codecs::detail::VideoSampleEntry::Avc1) {
            identity = codecs::detail::format_video_codec_identifier(
                codecs::detail::VideoSampleEntry::Avc3, negotiated->parameters);
        } else if (g_strcmp0(format, "hvc1") == 0 &&
                   negotiated->sample_entry == codecs::detail::VideoSampleEntry::Hev1) {
            identity = codecs::detail::format_video_codec_identifier(
                codecs::detail::VideoSampleEntry::Hvc1, negotiated->parameters);
        }
    }
    VideoConfig description{
        .codec_id = std::move(identity),
        .codec_privdata = {},
    };
    int width = 0, height = 0;
    if (gst_structure_get_int(structure, "width", &width) && width > 0)
        description.width = static_cast<std::uint32_t>(width);
    if (gst_structure_get_int(structure, "height", &height) && height > 0)
        description.height = static_cast<std::uint32_t>(height);
    const auto* codec_data = gst_structure_get_value(structure, "codec_data");
    const bool in_band_nal = (codecs::detail::is_avc(requested->sample_entry) ||
                              codecs::detail::is_hevc(requested->sample_entry)) &&
                             g_strcmp0(format, "byte-stream") == 0;
    if (!in_band_nal && codec_data != nullptr && GST_VALUE_HOLDS_BUFFER(codec_data)) {
        auto* bytes = gst_value_get_buffer(codec_data);
        GstMapInfo map{};
        if (bytes != nullptr && gst_buffer_map(bytes, &map, GST_MAP_READ)) {
            description.codec_privdata.assign(map.data, map.data + map.size);
            gst_buffer_unmap(bytes, &map);
        }
    }

    return description;
}

// GStreamer need not provide an av1C record in its caps. GPAC already owns
// AV1 bitstream parsing and MP4 decoder-configuration serialization.
std::vector<std::uint8_t> av1_config_from_packet(const std::uint8_t* data, std::size_t size) {
    auto config = std::unique_ptr<GF_AV1Config, decltype(&gf_odf_av1_cfg_del)>(
        gf_odf_av1_cfg_new(), &gf_odf_av1_cfg_del);
    auto stream = std::unique_ptr<GF_BitStream, decltype(&gf_bs_del)>(
        gf_bs_new(data, size, GF_BITSTREAM_READ), &gf_bs_del);
    if (!config || !stream)
        throw std::bad_alloc();

    AV1State state{};
    gf_av1_init_state(&state);
    state.config = config.get();
    utils::ScopeExit reset([&] { gf_av1_reset_state(&state, GF_TRUE); });

    while (gf_bs_available(stream.get())) {
        const auto offset = gf_bs_get_position(stream.get());
        u64 length = gf_bs_available(stream.get());
        ObuType type = OBU_RESERVED_0;
        if (const auto err = gf_av1_parse_obu(stream.get(), &type, &length, nullptr, &state);
            err != GF_OK || !length)
            throw std::invalid_argument("invalid AV1 encoded OBU stream at offset " +
                                        std::to_string(offset) + ": " + gf_error_to_string(err));
        if (type != OBU_SEQUENCE_HEADER)
            continue;

        u8* encoded = nullptr;
        u32 encoded_size = 0;
        const auto result = gf_odf_av1_cfg_write(config.get(), &encoded, &encoded_size);
        std::unique_ptr<u8, decltype(&gf_free)> owned(encoded, &gf_free);
        if (result != GF_OK || !owned)
            throw std::runtime_error(
                std::string("GPAC failed to serialize AV1 decoder configuration: ") +
                gf_error_to_string(result));
        std::vector<std::uint8_t> bytes(owned.get(), owned.get() + encoded_size);
        bytes.insert(bytes.end(), data + offset, data + offset + length);
        return bytes;
    }
    throw std::invalid_argument("AV1 encoded sample lacks sequence header OBU: size=" +
                                std::to_string(size) + " bytes");
}
} // namespace

namespace gstreamer_detail {
namespace {

// The native backend uses GStreamer's own task pool for deferred completions.
// No Dataset-owned worker or application GLib main loop is required.
utils::Schedule backend_schedule() {
    static auto pool = [] {
        initialize();
        auto owner = std::shared_ptr<GstTaskPool>(gst_task_pool_new(), [](GstTaskPool* p) {
            gst_task_pool_cleanup(p);
            gst_object_unref(p);
        });
        GError* error = nullptr;
        gst_task_pool_prepare(owner.get(), &error);
        if (error) {
            std::string message = error->message;
            g_error_free(error);
            throw std::runtime_error("GStreamer task pool initialization failed: " + message);
        }
        return owner;
    }();

    return [owner = pool](std::function<void()> callback) {
        auto* work = new std::function<void()>(std::move(callback));
        GError* error = nullptr;
        auto* handle = gst_task_pool_push(
            owner.get(),
            [](void* data) {
                std::unique_ptr<std::function<void()>> callback(
                    static_cast<std::function<void()>*>(data));
                (*callback)();
            },
            work, &error);
        if (error) {
            delete work;
            std::string message = error->message;
            g_error_free(error);
            throw std::runtime_error("GStreamer task dispatch failed: " + message);
        }
        // The default GstTaskPool returns no handle. Avoid the newer
        // gst_task_pool_dispose_handle API to retain GStreamer 1.x compatibility.
        (void)handle;
    };
}

struct EncoderInput {
    VideoFrame frame;
    bool key_frame = false;
};

template <bool Encoding> class Pipeline {

  public:
    using Input = std::conditional_t<Encoding, EncoderInput, Packet>;
    using Output = std::conditional_t<Encoding, Packet, VideoFrame>;

  private:
    GStreamerPipeline config;
    std::string encoder_codec;
    std::shared_ptr<GstCaps> input_caps;
    static constexpr bool image_output = !Encoding;
    GstElement* pipeline = nullptr;
    GstElement* source = nullptr;
    GstElement* sink = nullptr;
    GstCaps* sync_caps = nullptr;
    bool sync_segment_needed = true;
    bool sync_stream_started = false;
    bool sync_caps_dirty = true;
    bool finishing = false;
    bool eos = false;
    std::optional<std::string> bus_error;
    bool input_started = false;
    utils::Fraction input_shift;
    std::optional<utils::Fraction> output_threshold;
    std::atomic<GstClockTime> drop_before{GST_CLOCK_TIME_NONE};
    std::atomic<std::size_t> pending_inputs_{0};

    struct TimestampMapping {
        utils::Fraction exact;
        std::optional<utils::Fraction> duration;
        std::size_t pending = 0;
    };

    std::map<GstClockTime, TimestampMapping> timestamp_remap;
    std::unique_ptr<NvidiaDtsReconstructor> nvidia_dts_;
    std::mutex key_request_mutex;
    std::unordered_set<GstClockTime> key_requests;
    mutable std::mutex description_mutex;
    std::shared_ptr<GstCaps> negotiated_caps;
    std::optional<VideoConfig> output_config_;
    std::shared_ptr<GstCaps> last_decoded_caps_;
    GstVideoInfo last_decoded_info_{};
    mpds::ImageFormat last_decoded_format_ = mpds::ImageFormat::RGB24;
    std::optional<std::string> expected_input_format_;
    std::optional<int> expected_input_width_;
    std::optional<int> expected_input_height_;
    std::shared_ptr<utils::AsyncEvent> activity_ =
        std::make_shared<utils::AsyncEvent>();
#ifdef MPDS_HAS_GSTREAMER_CUDA
    std::unique_ptr<CudaInput> cuda_input_;
#endif

  public:
    Pipeline(GStreamerPipeline c, std::string codec)
        : config(std::move(c)), encoder_codec(std::move(codec)) {
        initialize();
        start();
    }

    ~Pipeline() {
        close();
    }

    std::uint64_t activity_version() const {
        return activity_->version();
    }

    std::shared_ptr<utils::AsyncEvent> activity_event() const {
        return activity_;
    }

    utils::Task<void> wait_for_activity(std::uint64_t observed,
                                       const utils::Schedule& schedule) {
        co_await activity_->wait(observed, schedule);
    }

    void wake() {
        activity_->signal();
    }

    std::size_t pending_inputs() const noexcept {
        return pending_inputs_.load(std::memory_order_acquire);
    }

    void update_drop_before() {
        if constexpr (!Encoding) {
            const auto boundary = output_threshold && input_started
                                      ? to_gst(*output_threshold + input_shift)
                                      : GST_CLOCK_TIME_NONE;
            drop_before.store(boundary, std::memory_order_relaxed);
        }
    }

    void set_output_timestamp_threshold(std::optional<utils::Fraction> timestamp) {
        if constexpr (!Encoding) {
            output_threshold = std::move(timestamp);
            // Frames discarded at the converter never reach drain_filtered().
            // Discard stale exact-PTS associations when the seek target moves.
            if (output_threshold) {
                for (auto it = timestamp_remap.begin(); it != timestamp_remap.end();) {
                    if (it->second.exact - input_shift < *output_threshold)
                        it = timestamp_remap.erase(it);
                    else
                        ++it;
                }
            }
            update_drop_before();
        }
    }

    void send_direct_events(GstPad* pad) {
        if (!sync_stream_started) {
            if (!gst_pad_push_event(pad, gst_event_new_stream_start("mpds-sync")))
                throw std::runtime_error("synchronous stream-start failed");
            sync_stream_started = true;
        }
        if (sync_caps_dirty) {
            if (!gst_pad_push_event(pad, gst_event_new_caps(sync_caps)))
                throw std::runtime_error("synchronous input caps rejected");
            sync_caps_dirty = false;
        }
        if (sync_segment_needed) {
            GstSegment segment;
            gst_segment_init(&segment, GST_FORMAT_TIME);
            if (!gst_pad_push_event(pad, gst_event_new_segment(&segment)))
                throw std::runtime_error("synchronous segment rejected");
            sync_segment_needed = false;
        }
    }

    void close() {
        if (pipeline) {
            // The synchronous bus callback borrows Pipeline. Detach it before
            // tearing down the graph so no streaming thread can signal a
            // destroyed GStreamer pipeline.
            auto* bus = gst_element_get_bus(pipeline);
            gst_bus_set_sync_handler(bus, nullptr, nullptr, nullptr);
            gst_object_unref(bus);
            gst_element_set_state(pipeline, GST_STATE_NULL);
        }
        if (sync_caps) {
            gst_caps_unref(sync_caps);
            sync_caps = nullptr;
        }
        input_caps.reset();
        sync_segment_needed = true;
        sync_stream_started = false;
        sync_caps_dirty = true;
        if (source)
            gst_object_unref(source);
        if (sink)
            gst_object_unref(sink);
        if (pipeline)
            gst_object_unref(pipeline);
        source = sink = pipeline = nullptr;
        pending_inputs_.store(0, std::memory_order_relaxed);
        finishing = false;
        eos = false;
        bus_error.reset();
        input_started = false;
        input_shift = {};
        output_threshold.reset();
        drop_before.store(GST_CLOCK_TIME_NONE, std::memory_order_relaxed);
        timestamp_remap.clear();
        nvidia_dts_.reset();
        {
            std::lock_guard lock(key_request_mutex);
            key_requests.clear();
        }
        {
            std::lock_guard lock(description_mutex);
            output_config_.reset();
            negotiated_caps.reset();
        }
        last_decoded_caps_.reset();
        expected_input_format_.reset();
        expected_input_width_.reset();
        expected_input_height_.reset();
    }

    void check_bus() {
        if (!pipeline)
            return;
        if (bus_error)
            throw std::runtime_error("GStreamer pipeline: " + *bus_error);

        auto* bus = gst_element_get_bus(pipeline);
        while (auto* msg = gst_bus_pop_filtered(
                   bus, static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS))) {
            if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_EOS) {
                eos = true;
            } else {
                GError* error = nullptr;
                gchar* debug = nullptr;
                gst_message_parse_error(msg, &error, &debug);
                const std::string reason = error ? error->message : "unknown GStreamer error";
                if (error)
                    g_error_free(error);
                g_free(debug);
                gst_message_unref(msg);
                gst_object_unref(bus);
                bus_error = reason;
                throw std::runtime_error("GStreamer pipeline: " + *bus_error);
            }
            gst_message_unref(msg);
        }
        gst_object_unref(bus);
    }

    void start() {
        pipeline = gst_pipeline_new(nullptr);
        if (!pipeline)
            throw std::bad_alloc();

        // An asynchronous pipeline error may arrive after submit() returns,
        // without a new sample or appsink EOS. Wake the codec waiter on
        // ERROR as well as EOS; check_bus() still owns message consumption
        // and propagates the original failure to the caller.
        auto* bus = gst_element_get_bus(pipeline);
        gst_bus_set_sync_handler(
            bus,
            [](GstBus*, GstMessage* message, gpointer context) -> GstBusSyncReply {
                detail::cuda_contexts().handle(message);
                if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR ||
                    GST_MESSAGE_TYPE(message) == GST_MESSAGE_EOS) {
                    static_cast<Pipeline*>(context)->wake();
                }
                return GST_BUS_PASS;
            },
            this, nullptr);
        gst_object_unref(bus);

        try {
            source = gst_element_factory_make("identity", nullptr);
            sink = gst_element_factory_make("appsink", nullptr);
            if (!source || !sink)
                throw std::runtime_error("GStreamer identity/appsink factory unavailable");
            // Retain references after GStreamer takes ownership of the elements.
            if (!gst_bin_add(GST_BIN(pipeline), source))
                throw std::runtime_error("GStreamer identity insertion failed");
            gst_object_ref(source);
            if (!gst_bin_add(GST_BIN(pipeline), sink))
                throw std::runtime_error("GStreamer appsink insertion failed");
            gst_object_ref(sink);
            g_object_set(sink, "sync", FALSE, nullptr);
            g_object_set(sink, "async", FALSE, "wait-on-eos", FALSE, nullptr);

            GstElement* previous = source;
            auto insert = [&](GstElement* element, std::string_view label = {}) {
                if (!element)
                    throw std::runtime_error("GStreamer element factory unavailable: " +
                                             std::string(label));
                const std::string name =
                    !label.empty()
                        ? std::string(label)
                        : std::string(GST_OBJECT_NAME(element) ? GST_OBJECT_NAME(element) : "");
                if (!gst_bin_add(GST_BIN(pipeline), element)) {
                    gst_object_unref(element);
                    throw std::runtime_error("GStreamer element insertion failed: " + name);
                }
                if (!link_elements(previous, element))
                    throw std::runtime_error("GStreamer element link failed: " +
                                             std::string(GST_OBJECT_NAME(previous)) + " -> " +
                                             name);
                previous = element;
            };
            auto insert_caps = [&](const GStreamerCaps& spec) {
                auto* filter = gst_element_factory_make("capsfilter", nullptr);
                if (!filter)
                    throw std::runtime_error("GStreamer capsfilter factory unavailable");
                GstCaps* caps = nullptr;
                try {
                    caps = build_caps(spec);
                } catch (...) {
                    gst_object_unref(filter);
                    throw;
                }
                g_object_set(filter, "caps", caps, nullptr);
                gst_caps_unref(caps);
                insert(filter, "capsfilter(" + spec.media_type + ")");
            };
            {
                // Let GStreamer schedule downstream codec work independently
                // of the caller, without an MPDS-managed worker.
                auto* queue = gst_element_factory_make("queue", nullptr);
                if (!queue)
                    throw std::runtime_error("GStreamer queue factory unavailable");
                g_object_set(queue, "max-size-buffers", 4,
                             "max-size-bytes", 0,
                             "max-size-time", static_cast<guint64>(0), nullptr);
                insert(queue, "queue");
                if constexpr (!Encoding) {
                    // A serialized marker following each packet crosses the
                    // queue's src pad only after the preceding push returns.
                    // Queue level alone excludes the packet being processed.
                    auto* pad = gst_element_get_static_pad(queue, "src");
                    if (!pad)
                        throw std::runtime_error("GStreamer queue has no src pad");
                    const auto probe = gst_pad_add_probe(
                        pad, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM,
                        [](GstPad*, GstPadProbeInfo* info, gpointer data) {
                            auto* event = GST_PAD_PROBE_INFO_EVENT(info);
                            if (GST_EVENT_TYPE(event) != GST_EVENT_CUSTOM_DOWNSTREAM ||
                                !gst_event_has_name(event, "mpds-input-complete"))
                                return GST_PAD_PROBE_OK;
                            auto* self = static_cast<Pipeline*>(data);
                            self->pending_inputs_.fetch_sub(1, std::memory_order_acq_rel);
                            self->wake();
                            return GST_PAD_PROBE_DROP;
                        },
                        this, nullptr);
                    gst_object_unref(pad);
                    if (!probe)
                        throw std::runtime_error("GStreamer input completion probe failed");
                }
            }
            for (const auto& spec : config.elements) {
                auto* element = gst_element_factory_make(spec.factory.c_str(), nullptr);
                if (!element)
                    throw UnsupportedError("GStreamer factory unavailable: " + spec.factory);
                if constexpr (!Encoding) {
                    if (spec.factory == "videoconvert" || spec.factory == "cudaconvert") {
                        // Reference frames still reach the decoder, but discarded
                        // preroll need not be color-converted. Compare in stream
                        // time: timestamps on this pad may have a segment offset.
                        auto* pad = gst_element_get_static_pad(element, "sink");
                        if (!pad) {
                            gst_object_unref(element);
                            throw std::runtime_error("GStreamer converter has no sink pad: " +
                                                     spec.factory);
                        }
                        const auto probe = gst_pad_add_probe(
                            pad, GST_PAD_PROBE_TYPE_BUFFER,
                            [](GstPad* pad, GstPadProbeInfo* info, gpointer data) {
                                auto* self = static_cast<Pipeline*>(data);
                                const auto boundary =
                                    self->drop_before.load(std::memory_order_relaxed);
                                const auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
                                if (!GST_CLOCK_TIME_IS_VALID(boundary) ||
                                    !GST_BUFFER_PTS_IS_VALID(buffer))
                                    return GST_PAD_PROBE_OK;
                                auto* event = gst_pad_get_sticky_event(pad, GST_EVENT_SEGMENT, 0);
                                if (!event)
                                    return GST_PAD_PROBE_OK;
                                const GstSegment* segment = nullptr;
                                gst_event_parse_segment(event, &segment);
                                guint64 magnitude = 0;
                                const gint sign = segment && segment->format == GST_FORMAT_TIME
                                                      ? gst_segment_to_stream_time_full(
                                                            segment, GST_FORMAT_TIME,
                                                            GST_BUFFER_PTS(buffer), &magnitude)
                                                      : 0;
                                gst_event_unref(event);
                                return sign && (sign < 0 || magnitude < boundary)
                                           ? GST_PAD_PROBE_DROP
                                           : GST_PAD_PROBE_OK;
                            },
                            this, nullptr);
                        gst_object_unref(pad);
                        if (!probe) {
                            gst_object_unref(element);
                            throw std::runtime_error("GStreamer decoder output probe failed");
                        }
                    }
                }
                try {
                    if constexpr (Encoding) {
                        // Encoders exposing this control otherwise synthesize
                        // capture timestamps from a nominal frame rate. MPDS
                        // supplies exact PTS, including variable frame timing.
                        if (GST_IS_VIDEO_ENCODER(element) &&
                            !spec.properties.contains("copy-timestamp")) {
                            const auto* control = g_object_class_find_property(
                                G_OBJECT_GET_CLASS(element), "copy-timestamp");
                            if (control && G_PARAM_SPEC_VALUE_TYPE(control) == G_TYPE_BOOLEAN &&
                                (control->flags & G_PARAM_WRITABLE))
                                g_object_set(element, "copy-timestamp", TRUE, nullptr);
                        }
                    }
                    configure_element(element, spec);
                } catch (...) {
                    gst_object_unref(element);
                    throw;
                }
                insert(element, spec.factory);
                if constexpr (Encoding) {
                    if (auto timing = NvidiaDtsReconstructor::install(element))
                        nvidia_dts_ = std::move(timing);
                }
                if (spec.output_caps)
                    insert_caps(*spec.output_caps);
            }
            if (config.output_caps) {
                // appsink has an output-caps constraint already; a terminal
                // capsfilter duplicates it and adds another element/pad pair.
                auto* output_caps = build_caps(*config.output_caps);
                gst_app_sink_set_caps(GST_APP_SINK(sink), output_caps);
                gst_caps_unref(output_caps);
            }
            if (!link_elements(previous, sink))
                throw std::runtime_error("GStreamer appsink link failed: " +
                                         std::string(GST_OBJECT_NAME(previous)) + " -> appsink");
            input_caps = std::shared_ptr<GstCaps>(build_caps(config.input_caps), gst_caps_unref);
            auto* caps = input_caps.get();
            sync_caps = gst_caps_ref(caps);
            if constexpr (Encoding) {
                const auto* s = gst_caps_get_structure(caps, 0);
                if (const auto* fmt = gst_structure_get_string(s, "format"))
                    expected_input_format_ = fmt;
                int w = 0, h = 0;
                if (gst_structure_get_int(s, "width", &w))
                    expected_input_width_ = w;
                if (gst_structure_get_int(s, "height", &h))
                    expected_input_height_ = h;
            }
            if (std::strcmp(gst_structure_get_name(gst_caps_get_structure(caps, 0)),
                            "video/x-raw") == 0) {
                // Apply an explicit keyframe request on the input pad immediately
                // before the matching buffer reaches the encoder.
                auto* pad = gst_element_get_static_pad(source, "src");
                gst_pad_add_probe(
                    pad, GST_PAD_PROBE_TYPE_BUFFER,
                    [](GstPad* src, GstPadProbeInfo* info, gpointer data) {
                        auto* self = static_cast<Pipeline*>(data);
                        auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
                        const auto timestamp = GST_BUFFER_PTS(buffer);
                        bool requested;
                        {
                            std::lock_guard lock(self->key_request_mutex);
                            requested = self->key_requests.erase(timestamp) != 0;
                        }
                        if (requested && !gst_pad_push_event(
                                             src, gst_video_event_new_downstream_force_key_unit(
                                                      timestamp, timestamp, timestamp, TRUE, 0))) {
                            GST_ELEMENT_ERROR(self->source, CORE, FAILED,
                                              ("encoder rejected key-frame request"), (nullptr));
                        }
                        return GST_PAD_PROBE_OK;
                    },
                    this, nullptr);
                gst_object_unref(pad);
            }
            gst_app_sink_set_drop(GST_APP_SINK(sink), FALSE);
            GstAppSinkCallbacks callbacks{};
            callbacks.new_sample = [](GstAppSink*, gpointer data) -> GstFlowReturn {
                static_cast<Pipeline*>(data)->wake();
                return GST_FLOW_OK;
            };
            callbacks.eos = [](GstAppSink*, gpointer data) {
                static_cast<Pipeline*>(data)->wake();
            };
            gst_app_sink_set_callbacks(GST_APP_SINK(sink), &callbacks, this, nullptr);
            if (config.cuda_context) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
                auto* context = gst_context_new_cuda_context(config.cuda_context->handle);
                gst_element_set_context(pipeline, context);
                gst_context_unref(context);
#else
                throw UnsupportedError("GStreamer CUDA context support not built");
#endif
            }
            if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE)
                throw std::runtime_error("GStreamer state change failed");
        } catch (...) {
            close();
            throw;
        }
    }
void submit(Input input) {
    check_bus();
    if (finishing)
        throw std::logic_error("submit after finish");

    const mpds::Image* image = nullptr;
    const std::vector<std::uint8_t>* bytes = nullptr;
    utils::Fraction timestamp;
    std::optional<utils::Fraction> decode_timestamp, duration;
    bool keyframe;
    if constexpr (Encoding) {
        image = input.frame.image.get();
        timestamp = input.frame.timestamp;
        duration = input.frame.duration;
        keyframe = input.key_frame;
        if (!image || image->width() == 0 || image->height() == 0)
            throw std::invalid_argument(
                !image ? "invalid raw video frame: null image"
                       : "invalid raw video frame: " + std::to_string(image->width()) + "x" +
                             std::to_string(image->height()));
        // Validate the image's pixel layout. GStreamer handles the memory
        // domain from the native sample caps when it receives the sample.
        const char* expected_format = gst_pixel_format_name(image->format());
        if (auto* native = detail::native_image_sample(*image)) {
            auto* source_caps = gst_sample_get_caps(native);
            if (!source_caps || !gst_caps_is_fixed(source_caps))
                throw std::invalid_argument("native Image requires fixed raw-video caps");
            GstVideoInfo source_info{};
            if (!gst_video_info_from_caps(&source_info, source_caps) ||
                GST_VIDEO_INFO_FORMAT(&source_info) != gst_pixel_format(image->format()) ||
                GST_VIDEO_INFO_WIDTH(&source_info) != image->width() ||
                GST_VIDEO_INFO_HEIGHT(&source_info) != image->height())
                throw std::invalid_argument(
                    "native Image metadata conflicts with sample caps: image=" +
                    std::to_string(image->width()) + "x" + std::to_string(image->height()) + " " +
                    expected_format);
        }
        if (!expected_input_format_)
            throw std::invalid_argument("Image input requires an explicit raw-video format");
        if (*expected_input_format_ != expected_format)
            throw std::invalid_argument("Image format does not match raw-video caps: got " +
                                        std::string(expected_format) + ", expected " +
                                        *expected_input_format_);
        if ((expected_input_width_ &&
             (*expected_input_width_ <= 0 ||
              image->width() != static_cast<std::uint32_t>(*expected_input_width_))) ||
            (expected_input_height_ &&
             (*expected_input_height_ <= 0 ||
              image->height() != static_cast<std::uint32_t>(*expected_input_height_))))
            throw std::invalid_argument(
                "Image dimensions do not match raw-video caps: got " +
                std::to_string(image->width()) + "x" + std::to_string(image->height()) +
                ", expected " + std::to_string(expected_input_width_.value_or(0)) + "x" +
                std::to_string(expected_input_height_.value_or(0)));
    } else {
        bytes = &input.data;
        timestamp = input.timestamp;
        decode_timestamp = input.decode_timestamp;
        duration = input.duration;
        keyframe = input.type == PacketType::Key;
    }

    auto shift = input_shift;
    if (!input_started) {
        const auto earliest =
            decode_timestamp && *decode_timestamp < timestamp ? *decode_timestamp : timestamp;
        if (earliest < utils::Fraction{})
            shift = utils::Fraction{} - earliest;
    }
    // Validate transport clock before allocating the GstBuffer or committing
    // the first-frame timestamp mapping. Rational PTS remain exact.
    const auto pts = to_gst(timestamp + shift);
    const auto dts =
        to_gst(decode_timestamp ? std::optional(*decode_timestamp + shift) : std::nullopt);
    const auto gst_duration = to_gst(duration);
    const auto [it, inserted] =
        timestamp_remap.try_emplace(
            pts, TimestampMapping{.exact = timestamp + shift, .duration = duration});
    auto& [transport_time, mapping] = *it;
    if (!inserted && mapping.exact != timestamp + shift)
        throw std::invalid_argument("distinct presentation times collide on GstClockTime: pts=" +
                                    std::to_string(pts));
    ++mapping.pending;
    std::optional<ImagePlanes> image_planes;
    if (image && !detail::native_image_sample(*image))
        image_planes = extract_image_planes(*image);
    CudaInput* input_context = nullptr;
#ifdef MPDS_HAS_GSTREAMER_CUDA
    if constexpr (Encoding) {
        if (image_planes && image_planes->device.type == DeviceType::CUDA) {
            const int device = image_planes->device.id;
            if (!cuda_input_)
                cuda_input_ = std::make_unique<CudaInput>(device);
            else if (cuda_input_->device != device)
                throw std::invalid_argument(
                    "encoder received CUDA frames from multiple devices: expected cuda:" +
                    std::to_string(cuda_input_->device) + ", got cuda:" + std::to_string(device));
        }
    }
    input_context = cuda_input_.get();
#endif
    auto* buffer = image ? wrap_image(*image, input_context,
                                      image_planes ? &*image_planes : nullptr)
                         : gst_buffer_new_allocate(nullptr, bytes->size(), nullptr);
    if (!buffer)
        throw std::bad_alloc();
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> pending(buffer, &gst_buffer_unref);
    if (bytes && !bytes->empty())
        gst_buffer_fill(buffer, 0, bytes->data(), bytes->size());
    GST_BUFFER_PTS(buffer) = pts;
    GST_BUFFER_DTS(buffer) = dts;
    GST_BUFFER_DURATION(buffer) = gst_duration;
    if constexpr (!Encoding) {
        if (!keyframe)
            GST_BUFFER_FLAG_SET(buffer, GST_BUFFER_FLAG_DELTA_UNIT);
    }
    const bool first_input = !input_started;
    if constexpr (Encoding) {
        if (nvidia_dts_)
            nvidia_dts_->submit(pts, timestamp + shift);
    }
    if (first_input) {
        input_started = true;
        input_shift = shift;
        update_drop_before();
    }
    if constexpr (Encoding) {
        if (keyframe && !first_input) {
            std::lock_guard lock(key_request_mutex);
            key_requests.insert(pts);
        }
    }
    GstFlowReturn status;
    std::shared_ptr<GstCaps> frame_caps;
    if constexpr (Encoding) {
        if (auto* native = detail::native_image_sample(*image))
            frame_caps.reset(gst_caps_ref(gst_sample_get_caps(native)), gst_caps_unref);
#ifdef MPDS_HAS_GSTREAMER_CUDA
        else if (image_planes && image_planes->device.type == DeviceType::CUDA) {
            frame_caps.reset(gst_caps_copy(input_caps.get()), gst_caps_unref);
            gst_caps_set_features(frame_caps.get(), 0,
                                  gst_caps_features_new("memory:CUDAMemory", nullptr));
        }
#endif
        else
            frame_caps = input_caps;
    }
    auto* pad = gst_element_get_static_pad(source, "src");
    try {
        if constexpr (Encoding) {
            // Native Image caps travel through the same pad as frame data.
            if (!gst_caps_is_equal(sync_caps, frame_caps.get())) {
                gst_caps_unref(sync_caps);
                sync_caps = gst_caps_ref(frame_caps.get());
                sync_caps_dirty = true;
            }
        }
        send_direct_events(pad);
    } catch (...) {
        gst_object_unref(pad);
        throw;
    }
    if constexpr (!Encoding)
        pending_inputs_.fetch_add(1, std::memory_order_release);
    status = gst_pad_push(pad, pending.release());
    bool marked = true;
    if constexpr (!Encoding) {
        if (status == GST_FLOW_OK)
            marked = gst_pad_push_event(
                pad, gst_event_new_custom(GST_EVENT_CUSTOM_DOWNSTREAM,
                                          gst_structure_new_empty("mpds-input-complete")));
    }
    gst_object_unref(pad);
    if (status != GST_FLOW_OK) {
        check_bus();
        throw std::runtime_error(std::string("GStreamer push failed: ") +
                                 gst_flow_get_name(status));
    }
    if (!marked) {
        check_bus();
        throw std::runtime_error("GStreamer input completion marker rejected");
    }
}

std::optional<Output>
drain() {
    return drain_filtered(std::nullopt);
}

std::optional<Output>
drain_at_or_after(utils::Fraction min_pts) {
    return drain_filtered(min_pts);
}

std::optional<Output>
drain_filtered(std::optional<utils::Fraction> min_pts) {
    check_bus();
    while (true) {
        // Avoid blocking the serial codec dispatcher on GStreamer output.
        auto* pulled = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 0);
        if (!pulled) {
            check_bus();
            return std::nullopt;
        }
        std::unique_ptr<GstSample, decltype(&gst_sample_unref)> sample(pulled, &gst_sample_unref);
        if constexpr (Encoding) {
            auto* caps = gst_sample_get_caps(sample.get());
            if (!caps)
                throw std::runtime_error("GStreamer encoded sample has no negotiated caps");
            std::lock_guard lock(description_mutex);
            if (!negotiated_caps || !gst_caps_is_equal(negotiated_caps.get(), caps)) {
                output_config_ = output_config_from_caps(caps, encoder_codec);
                negotiated_caps = std::shared_ptr<GstCaps>(gst_caps_ref(caps), gst_caps_unref);
            }
        }
        auto* buffer = gst_sample_get_buffer(sample.get());
        const auto* segment = gst_sample_get_segment(sample.get());
        auto pts = stream_timestamp(segment, GST_BUFFER_PTS(buffer));
        if (!pts)
            throw std::runtime_error("GStreamer output has no presentation timestamp");
        auto dts = stream_timestamp(segment, GST_BUFFER_DTS(buffer));
        auto duration = from_gst(GST_BUFFER_DURATION(buffer));
        const auto transport_pts = to_gst(*pts);
        auto mapping = timestamp_remap.find(transport_pts);
        if constexpr (Encoding) {
            if (mapping == timestamp_remap.end())
                throw std::runtime_error(
                    "GStreamer encoder output PTS does not match an input frame: pts=" +
                    std::to_string(transport_pts));
            if (nvidia_dts_)
                dts = nvidia_dts_->receive(transport_pts, dts);
        }
        *pts = *pts - input_shift;
        if (dts)
            *dts = *dts - input_shift;
        if (mapping != timestamp_remap.end()) {
            auto& metadata = mapping->second;
            // Identical transport DTS/PTS represent the same exact source instant.
            if (dts && *dts == *pts)
                *dts = metadata.exact - input_shift;
            *pts = metadata.exact - input_shift;
            if (metadata.duration)
                duration = metadata.duration;
            if (--metadata.pending == 0)
                timestamp_remap.erase(mapping);
        }
        // Discard preroll before materializing any pixel payload.
        if (min_pts && *pts < *min_pts)
            continue;
        if constexpr (!Encoding) {
            auto* caps = gst_sample_get_caps(sample.get());
            if (!caps)
                throw std::runtime_error("decoded GStreamer frame has invalid video caps");
            if (!last_decoded_caps_ || last_decoded_caps_.get() != caps) {
                GstVideoInfo info{};
                if (!gst_video_info_from_caps(&info, caps))
                    throw std::runtime_error("decoded GStreamer frame has invalid video caps");
                last_decoded_info_ = info;
                last_decoded_format_ = image_pixel_format(GST_VIDEO_INFO_FORMAT(&info));
                last_decoded_caps_ =
                    std::shared_ptr<GstCaps>(gst_caps_ref(caps), &gst_caps_unref);
            }
            auto retained =
                std::shared_ptr<GstSample>(gst_sample_ref(sample.get()), &gst_sample_unref);
            return VideoFrame{.image = std::make_shared<GStreamerImage>(
                                  std::move(retained), last_decoded_info_, last_decoded_format_),
                              .timestamp = *pts,
                              .duration = duration};
        } else {
            GstMapInfo map{};
            if (!gst_buffer_map(buffer, &map, GST_MAP_READ))
                throw std::runtime_error("GStreamer map failed");
            auto unmap = [&map](GstBuffer* b) { gst_buffer_unmap(b, &map); };
            std::unique_ptr<GstBuffer, decltype(unmap)> mapped(buffer, unmap);
            if (encoder_codec.starts_with("av01")) {
                std::lock_guard lock(description_mutex);
                if (output_config_ && output_config_->codec_privdata.empty())
                    output_config_->codec_privdata = av1_config_from_packet(map.data, map.size);
            }
            return Packet{.data = std::vector<std::uint8_t>(map.data, map.data + map.size),
                          .timestamp = *pts,
                          .duration = duration,
                          .type = GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_DELTA_UNIT)
                                      ? PacketType::Delta
                                      : PacketType::Key,
                          .decode_timestamp = dts};
        }
    }
}


void finish() {
    check_bus();
    if (!finishing) {
        auto* pad = gst_element_get_static_pad(source, "src");
        bool ok = false;
        try {
            send_direct_events(pad);
            ok = gst_pad_push_event(pad, gst_event_new_eos());
        } catch (...) {
            gst_object_unref(pad);
            throw;
        }
        gst_object_unref(pad);
        if (!ok)
            throw std::runtime_error("GStreamer EOS failed");
        finishing = true;
    }
}


bool drained() {
    check_bus();
    const bool complete = finishing && gst_app_sink_is_eos(GST_APP_SINK(sink));
    if constexpr (Encoding) {
        if (complete && nvidia_dts_)
            nvidia_dts_->finish();
    }
    return complete;
}


bool rewind() {
    if (!image_output || bus_error)
        return false;
    check_bus();
    auto* pad = gst_element_get_static_pad(source, "src");
    if (!pad)
        throw std::runtime_error("GStreamer decoder source pad unavailable");
    const bool started = gst_pad_push_event(pad, gst_event_new_flush_start());
    const bool stopped = started && gst_pad_push_event(pad, gst_event_new_flush_stop(TRUE));
    gst_object_unref(pad);
    if (!stopped)
        throw std::runtime_error("GStreamer decoder flush failed");

    // Clear decoder state and start a fresh segment without destroying the graph.
    pending_inputs_.store(0, std::memory_order_relaxed);
    sync_segment_needed = true;
    finishing = false;
    eos = false;
    input_started = false;
    input_shift = {};
    set_output_timestamp_threshold(std::nullopt);
    timestamp_remap.clear();
    {
        std::lock_guard lock(key_request_mutex);
        key_requests.clear();
    }
    return true;
}

std::optional<VideoConfig> output_config() const {
    std::lock_guard lock(description_mutex);
    return output_config_;
}

void configure_input(const VideoConfig& source_config) {
    const auto identifier = codecs::detail::parse_video_codec_identifier(source_config.codec_id);
    if (!identifier)
        throw std::invalid_argument("unsupported GStreamer input codec: " + source_config.codec_id);

    auto* caps = gst_caps_copy(input_caps.get());
    const auto* structure = gst_caps_get_structure(caps, 0);
    const auto* media = gst_structure_get_name(structure);
    const auto* format = gst_structure_get_string(structure, "stream-format");
    bool compatible = encoded_media_type(source_config.codec_id) == media;
    if (compatible && codecs::detail::is_avc(identifier->sample_entry)) {
        const bool byte_stream = g_strcmp0(format, "byte-stream") == 0;
        const auto* expected =
            identifier->sample_entry == codecs::detail::VideoSampleEntry::Avc3 ? "avc3" : "avc";
        compatible = source_config.codec_privdata.empty()
                         ? byte_stream
                         : (!byte_stream && (!format || g_strcmp0(format, expected) == 0));
    } else if (compatible && codecs::detail::is_hevc(identifier->sample_entry)) {
        const bool byte_stream = g_strcmp0(format, "byte-stream") == 0;
        const auto* expected =
            identifier->sample_entry == codecs::detail::VideoSampleEntry::Hev1 ? "hev1" : "hvc1";
        compatible = source_config.codec_privdata.empty()
                         ? byte_stream
                         : (!byte_stream && (!format || g_strcmp0(format, expected) == 0));
    } else if (compatible && identifier->sample_entry == codecs::detail::VideoSampleEntry::Av01) {
        compatible = !format || g_strcmp0(format, "obu-stream") == 0;
    }
    if (!compatible) {
        gst_caps_unref(caps);
        throw std::invalid_argument("GStreamer input codec mismatch: codec=" +
                                    source_config.codec_id + ", pipeline_media=" +
                                    std::string(media ? media : "<null>") +
                                    (format ? ", stream_format=" + std::string(format) : ""));
    }
    if (!source_config.codec_privdata.empty() &&
        (codecs::detail::is_avc(identifier->sample_entry) ||
         codecs::detail::is_hevc(identifier->sample_entry) ||
         identifier->sample_entry == codecs::detail::VideoSampleEntry::Av01)) {
        auto* bytes = gst_buffer_new_allocate(nullptr, source_config.codec_privdata.size(), nullptr);
        if (bytes == nullptr) {
            gst_caps_unref(caps);
            throw std::bad_alloc();
        }
        gst_buffer_fill(bytes, 0, source_config.codec_privdata.data(), source_config.codec_privdata.size());
        gst_caps_set_simple(caps, "codec_data", GST_TYPE_BUFFER, bytes, nullptr);
        gst_buffer_unref(bytes);
    }
    if (!sync_caps || !gst_caps_is_equal(sync_caps, caps)) {
        if (sync_caps)
            gst_caps_unref(sync_caps);
        sync_caps = gst_caps_ref(caps);
        sync_caps_dirty = true;
    }
    gst_caps_unref(caps);
}

};

std::exception_ptr aborted() {
    return std::make_exception_ptr(std::runtime_error("codec operation aborted"));
}

template <class Input, class Output>
using PipelineType = Pipeline<std::is_same_v<Input, EncoderInput>>;

class Flush {
  public:
    std::shared_ptr<utils::AsyncEvent> changed = std::make_shared<utils::AsyncEvent>();
    bool done = false;
    std::exception_ptr error;
};

template <class Input, class Output> struct Reconfigure {
    std::function<std::unique_ptr<PipelineType<Input, Output>>()> create;
    std::optional<VideoConfig> decoder;
    std::optional<VideoConfig> encoder;
};

template <class Input, class Output>
class Codec : public std::enable_shared_from_this<Codec<Input, Output>> {
  public:
    using Pipeline = PipelineType<Input, Output>;

    struct Received {
        Output buffer;
        std::optional<VideoConfig> parameters;
        std::shared_ptr<const VideoConfig> requested;
        std::size_t generation = 0;
    };

    using Change = Reconfigure<Input, Output>;

    explicit Codec(utils::Schedule schedule) {
        if (!schedule) {
            // Our task-pool dispatcher is deferred by construction. Do not
            // dispatch a throwaway task to validate it for every codec.
            schedule_ = backend_schedule();
            return;
        }
        schedule_ = std::move(schedule);
        const auto caller = std::this_thread::get_id();
        auto dispatching = std::make_shared<std::atomic<bool>>(true);
        try {
            schedule_([dispatching, caller] {
                if (dispatching->load() && std::this_thread::get_id() == caller)
                    throw std::invalid_argument("codec schedule must dispatch asynchronously");
            });
        } catch (...) {
            dispatching->store(false);
            throw;
        }
        dispatching->store(false);
    }

    ~Codec() {
        close();
    }

    CodecState state() const noexcept {
        std::lock_guard lock(mutex_);
        return state_;
    }

    std::size_t queue_size() const noexcept {
        std::lock_guard lock(mutex_);
        if constexpr (std::is_same_v<Input, Packet>)
            return queued_inputs_ + (pipeline_ ? pipeline_->pending_inputs() : 0);
        else
            return queued_inputs_;
    }

    void configure(std::function<std::unique_ptr<Pipeline>()> factory,
                   std::optional<VideoConfig> source = {},
                   std::optional<VideoConfig> requested = {}) {
        if (state() == CodecState::Closed)
            throw std::logic_error("codec is closed");

        reset();

        // A rewound decoder can only be reused with the same codec headers.
        // A different codec or codec_data requires a newly negotiated graph.
        const bool compatible = spare_ && source && spare_source_ && *spare_source_ == *source;
        if (!compatible)
            spare_.reset();

        auto pipeline = compatible ? std::move(spare_) : factory();
        spare_.reset();
        spare_source_.reset();
        if (source)
            pipeline->configure_input(*source);

        auto restart = [factory = std::move(factory), source]() {
            auto pipeline = factory();
            if (source)
                pipeline->configure_input(*source);
            return pipeline;
        };

        {
            std::lock_guard lock(mutex_);
            pipeline_ = std::move(pipeline);
            source_ = std::move(source);
            restart_ = std::move(restart);
            requested_ = requested ? std::make_shared<VideoConfig>(std::move(*requested)) : nullptr;
            generation_ = 0;
            queued_inputs_ = 0;
            threshold_.reset();
            needs_key_ = true;
            idle_ = false;
            error_ = {};
            state_ = CodecState::Configured;
        }

        if constexpr (std::is_same_v<Input, EncoderInput>)
            start_pump();
    }

    void reconfigure(std::function<std::unique_ptr<Pipeline>()> factory,
                     std::optional<VideoConfig> source = {},
                     std::optional<VideoConfig> requested = {}) {
        bool start = false;
        {
            std::lock_guard lock(mutex_);
            check();
            // Ordered reconfiguration still needs the existing drain barrier.
            start = !task_;
            if (start)
                prepare_pump();
            commands_.emplace_back(
                Change{std::move(factory), std::move(source), std::move(requested)});
            idle_ = false;
            if constexpr (std::is_same_v<Input, Packet>)
                needs_key_ = true;
            pipeline_->wake();
        }
        if (start)
            task_->start();
    }

    void send(Input input) {
        std::lock_guard lock(mutex_);
        check();
        if constexpr (std::is_same_v<Input, Packet>) {
            if (needs_key_ && input.type != PacketType::Key)
                throw std::invalid_argument("decoder requires a key chunk after configure/flush");
        }
        idle_ = false;
        if (!task_) {
            // Submit directly to GStreamer's native input queue.
            try {
                pipeline_->submit(std::move(input));
            } catch (...) {
                auto failure = std::current_exception();
                abort(CodecState::Closed, failure);
                std::rethrow_exception(failure);
            }
        } else {
            commands_.emplace_back(std::move(input));
            ++queued_inputs_;
            pipeline_->wake();
        }
        if constexpr (std::is_same_v<Input, Packet>)
            needs_key_ = false;
    }

    std::optional<Received> try_receive() {
        std::lock_guard lock(mutex_);
        check();
        if (!outputs_.empty()) {
            auto output = std::move(outputs_.front());
            outputs_.pop_front();
            return output;
        }
        if (!task_) {
            try {
                auto output = threshold_ ? pipeline_->drain_at_or_after(*threshold_)
                                         : pipeline_->drain();
                if (output)
                    return Received{std::move(*output), pipeline_->output_config(), requested_,
                                    generation_};
            } catch (...) {
                auto failure = std::current_exception();
                abort(CodecState::Closed, failure);
                std::rethrow_exception(failure);
            }
        }
        return std::nullopt;
    }

    utils::Task<void> wait_for_output() {
        auto self = this->shared_from_this();
        if (!task_) {
            co_await wait_direct_output(std::move(self));
            co_return;
        }
        const auto observed = self->changed_->version();
        bool idle;
        {
            std::lock_guard lock(self->mutex_);
            self->check();
            if (!self->outputs_.empty())
                co_return;
            idle = self->idle_;
            if constexpr (std::is_same_v<Input, Packet>) {
                if (self->commands_.empty() && !self->flushing_ &&
                    self->pipeline_->pending_inputs() == 0 && !idle)
                    co_return;
            }
        }

        // A completed flush may have signalled before its waiter resumed.
        // Yield once so that pending flush continuations cannot be starved.
        if (idle)
            co_await utils::schedule_on(self->schedule_);
        else
            co_await self->changed_->wait(observed, self->schedule_);

        std::lock_guard lock(self->mutex_);
        self->check();
    }

    utils::Task<void> flush() {
        std::shared_ptr<Flush> ticket;
        bool start = false;
        {
            std::lock_guard lock(mutex_);
            check();
            ticket = std::make_shared<Flush>();
            start = !task_;
            if (start)
                prepare_pump();
            commands_.emplace_back(ticket);
            idle_ = false;
            needs_key_ = true;
            pipeline_->wake();
        }
        if (start)
            task_->start();
        return wait_flush(this->shared_from_this(), std::move(ticket));
    }

    void threshold(std::optional<utils::Fraction> timestamp) {
        if (timestamp)
            (void)timestamp->numerator();

        std::lock_guard lock(mutex_);
        check();
        threshold_ = timestamp;
        if constexpr (std::is_same_v<Input, Packet>)
            pipeline_->set_output_timestamp_threshold(timestamp);
        pipeline_->wake();
    }

    void reset() {
        if (state() == CodecState::Closed)
            throw std::logic_error("codec is closed");
        discard(CodecState::Unconfigured);
    }

    void close() noexcept {
        discard(CodecState::Closed);
    }

  private:
    void prepare_pump() {
        task_ = std::make_unique<utils::Task<void>>(pump(this->shared_from_this()));
    }

    void start_pump() {
        prepare_pump();
        task_->start();
    }

    static utils::Task<void> wait_direct_output(std::shared_ptr<Codec> codec) {
        std::shared_ptr<utils::AsyncEvent> activity;
        std::uint64_t observed;
        {
            std::lock_guard lock(codec->mutex_);
            codec->check();
            activity = codec->pipeline_->activity_event();
            observed = activity->version();
            try {
                auto output = codec->threshold_
                                  ? codec->pipeline_->drain_at_or_after(*codec->threshold_)
                                  : codec->pipeline_->drain();
                if (output) {
                    codec->deliver(std::move(*output), codec->pipeline_->output_config());
                    co_return;
                }
                // The packet can finish without producing a frame (e.g.
                // decoder reordering), including before this waiter starts.
                if (codec->pipeline_->pending_inputs() == 0)
                    co_return;
            } catch (...) {
                auto failure = std::current_exception();
                codec->abort(CodecState::Closed, failure);
                std::rethrow_exception(failure);
            }
        }
        co_await activity->wait(observed, codec->schedule_);
        std::lock_guard lock(codec->mutex_);
        codec->check();
        // Surface asynchronous bus errors, even if no sample arrived.
        try {
            codec->pipeline_->check_bus();
        } catch (...) {
            auto failure = std::current_exception();
            codec->abort(CodecState::Closed, failure);
            std::rethrow_exception(failure);
        }
    }

    void check() const {
        if (error_)
            std::rethrow_exception(error_);
        if (state_ != CodecState::Configured)
            throw std::logic_error("codec is not configured");
    }

    void complete(const std::shared_ptr<Flush>& ticket, std::exception_ptr failure = {}) {
        ticket->error = failure;
        ticket->done = true;
        ticket->changed->signal();
    }

    void abort(CodecState next, std::exception_ptr failure) {
        state_ = next;
        error_ = failure;
        if (pipeline_)
            pipeline_->wake();
        if (flushing_)
            complete(std::exchange(flushing_, {}), failure);
        for (auto& command : commands_)
            if (auto* ticket = std::get_if<std::shared_ptr<Flush>>(&command))
                complete(*ticket, failure);
        commands_.clear();
        reconfiguring_.reset();
        outputs_.clear();
        queued_inputs_ = 0;
        pipeline_.reset();
        changed_->signal();
    }

    void deliver(Output output, std::optional<VideoConfig> parameters) {
        if constexpr (std::is_same_v<Input, EncoderInput>) {
            if (!parameters)
                throw std::runtime_error("GStreamer encoder output omitted codec configuration");
            if (requested_ && !requested_->codec_id.empty() &&
                parameters->codec_id != requested_->codec_id)
                throw std::runtime_error("GStreamer encoder did not satisfy requested codec " +
                                         requested_->codec_id + "; produced " + parameters->codec_id);
        }

        if (!threshold_ || output.timestamp >= *threshold_) {
            outputs_.push_back(
                {std::move(output), std::move(parameters), requested_, generation_});
            changed_->signal();
        }
    }

    void fail(std::exception_ptr failure) {
        std::lock_guard lock(mutex_);
        if (state_ == CodecState::Configured)
            abort(CodecState::Closed, failure);
    }

    static utils::Task<void> pump(std::shared_ptr<Codec> codec) {
        co_await utils::schedule_on(codec->schedule_);
        try {
            while (true) {
                std::uint64_t observed;
                {
                    std::lock_guard lock(codec->mutex_);
                    if (codec->state_ != CodecState::Configured)
                        co_return;

                    observed = codec->pipeline_->activity_version();
                    while (auto output = codec->threshold_
                                             ? codec->pipeline_->drain_at_or_after(*codec->threshold_)
                                             : codec->pipeline_->drain())
                        codec->deliver(std::move(*output), codec->pipeline_->output_config());

                    if (codec->flushing_) {
                        if (codec->pipeline_->drained()) {
                            if (codec->reconfiguring_) {
                                auto change = std::move(*codec->reconfiguring_);
                                auto next = change.create();
                                if (change.decoder)
                                    next->configure_input(*change.decoder);
                                codec->pipeline_ = std::move(next);
                                codec->restart_ = [change]() {
                                    auto pipeline = change.create();
                                    if (change.decoder)
                                        pipeline->configure_input(*change.decoder);
                                    return pipeline;
                                };
                                codec->source_ = change.decoder;
                                codec->requested_ =
                                    change.encoder
                                        ? std::make_shared<VideoConfig>(std::move(*change.encoder))
                                        : nullptr;
                                ++codec->generation_;
                                codec->reconfiguring_.reset();
                            } else if (!codec->pipeline_->rewind()) {
                                // Preserve native decoder workers when safe.
                                codec->pipeline_ = codec->restart_();
                            }

                            codec->idle_ = codec->commands_.empty();
                            if (auto ticket = std::exchange(codec->flushing_, {}))
                                codec->complete(ticket);
                            codec->changed_->signal();
                            continue;
                        }
                    } else if (!codec->commands_.empty()) {
                        auto command = std::move(codec->commands_.front());
                        codec->commands_.pop_front();
                        if (auto* input = std::get_if<Input>(&command)) {
                            --codec->queued_inputs_;
                            codec->pipeline_->submit(std::move(*input));
                            if constexpr (std::is_same_v<Input, Packet>)
                                codec->changed_->signal();
                        } else if (auto* ticket = std::get_if<std::shared_ptr<Flush>>(&command)) {
                            codec->flushing_ = std::move(*ticket);
                            codec->pipeline_->finish();
                        } else {
                            codec->reconfiguring_ =
                                std::get<Change>(std::move(command));
                            codec->pipeline_->finish();
                            // A configuration change shares the drain barrier
                            // but has no external completion ticket.
                            codec->flushing_ = std::make_shared<Flush>();
                        }
                        continue;
                    }
                    if constexpr (std::is_same_v<Input, Packet>) {
                        if (!codec->flushing_ && codec->pipeline_->pending_inputs() == 0)
                            codec->changed_->signal();
                    }
                }

                // reset/close cancel the pump before releasing the pipeline.
                co_await codec->pipeline_->wait_for_activity(observed, codec->schedule_);
            }
        } catch (...) {
            codec->fail(std::current_exception());
        }
    }

    static utils::Task<void> wait_flush(std::shared_ptr<Codec> codec,
                                        std::shared_ptr<Flush> ticket) {
        while (true) {
            const auto observed = ticket->changed->version();
            {
                std::lock_guard lock(codec->mutex_);
                if (ticket->done) {
                    if (ticket->error)
                        std::rethrow_exception(ticket->error);
                    co_return;
                }
            }
            co_await ticket->changed->wait(observed, codec->schedule_);
        }
    }

    void discard(CodecState next) noexcept {
        task_.reset();
        std::lock_guard lock(mutex_);
        if (next == CodecState::Unconfigured && pipeline_ && !error_) {
            try {
                if (pipeline_->rewind()) {
                    spare_source_ = source_;
                    spare_ = std::move(pipeline_);
                }
            } catch (...) {
                // A failed rewind cannot prevent pending flush cancellation.
                // Destroy this pipeline and construct a new one next time.
            }
        }

        try {
            abort(next, aborted());
        } catch (...) {
            state_ = next;
            pipeline_.reset();
        }

        if (next == CodecState::Closed) {
            spare_.reset();
            spare_source_.reset();
        }
    }

    mutable std::recursive_mutex mutex_;
    CodecState state_ = CodecState::Unconfigured;
    std::unique_ptr<Pipeline> pipeline_;
    std::function<std::unique_ptr<Pipeline>()> restart_;
    std::optional<VideoConfig> source_;
    utils::Schedule schedule_;

    std::deque<Received> outputs_;
    std::shared_ptr<utils::AsyncEvent> changed_ = std::make_shared<utils::AsyncEvent>();
    std::deque<std::variant<Input, std::shared_ptr<Flush>, Change>> commands_;
    std::shared_ptr<Flush> flushing_;
    std::optional<Change> reconfiguring_;
    std::shared_ptr<const VideoConfig> requested_;
    std::size_t generation_ = 0;
    std::size_t queued_inputs_ = 0;
    std::optional<utils::Fraction> threshold_;
    bool needs_key_ = true;
    bool idle_ = false;
    std::exception_ptr error_;

    std::unique_ptr<Pipeline> spare_;
    std::optional<VideoConfig> spare_source_;
    std::unique_ptr<utils::Task<void>> task_;
};


class Decoder final : public VideoDecoder {
  public:
    Decoder(
        utils::Schedule init,
        std::function<std::unique_ptr<Pipeline<false>>(const VideoConfig&, ImageFormat)> factory)
        : factory_(std::move(factory)),
          codec_(std::make_shared<Codec<Packet, VideoFrame>>(std::move(init))) {}

    ~Decoder() {
        close();
    }

    CodecState state() const noexcept override {
        return codec_->state();
    }

    std::size_t decode_queue_size() const noexcept override {
        return codec_->queue_size();
    }

    void decode(VideoSample sample) override {
        if (!sample.config && !sample.packet)
            throw std::invalid_argument("empty video sample");
        if (sample.config) {
            auto config = std::move(*sample.config);
            auto factory = factory_;
            auto create = [factory, config, mode = output_format_] {
                return factory(config, mode);
            };
            if (codec_->state() == CodecState::Configured)
                codec_->reconfigure(std::move(create), config);
            else {
                codec_->configure(std::move(create), config);
                if (threshold_)
                    codec_->threshold(threshold_);
            }
        }
        if (!sample.packet)
            return;
        auto& chunk = *sample.packet;
        (void)chunk.timestamp.numerator();
        if (chunk.duration && *chunk.duration < utils::Fraction{})
            throw std::invalid_argument("chunk duration must not be negative: " +
                                        std::to_string(chunk.duration->numerator()) + "/" +
                                        std::to_string(chunk.duration->denominator()));
        codec_->send(std::move(chunk));
    }

    std::optional<VideoFrame> try_receive() override {
        if (codec_->state() == CodecState::Unconfigured)
            return std::nullopt;
        auto output = codec_->try_receive();
        if (!output)
            return std::nullopt;
        return std::move(output->buffer);
    }

    utils::Task<void> wait_for_output() override {
        return codec_->wait_for_output();
    }

    utils::Task<void> flush() override {
        return codec_->flush();
    }

    void reset() override {
        codec_->reset();
        threshold_.reset();
    }

    void close() noexcept override {
        codec_->close();
    }

    void set_output_timestamp_threshold(std::optional<utils::Fraction> timestamp) override {
        if (codec_->state() == CodecState::Closed)
            throw std::logic_error("codec is closed");
        threshold_ = timestamp;
        if (codec_->state() == CodecState::Configured)
            codec_->threshold(timestamp);
    }

    void set_output_format(ImageFormat mode) override {
        if (codec_->state() != CodecState::Unconfigured)
            throw std::logic_error("decoder output pixel format must be selected before configure");
        output_format_ = mode;
    }

  private:
    std::function<std::unique_ptr<Pipeline<false>>(const VideoConfig&, ImageFormat)> factory_;
    ImageFormat output_format_ = ImageFormat::RGB;
    std::optional<utils::Fraction> threshold_;
    std::shared_ptr<Codec<Packet, VideoFrame>> codec_;
};

class Encoder final : public VideoEncoder {
  public:
    Encoder(utils::Schedule init,
            std::function<std::unique_ptr<Pipeline<true>>(const VideoConfig&)> factory)
        : factory_(std::move(factory)),
          codec_(std::make_shared<Codec<EncoderInput, Packet>>(std::move(init))) {}

    ~Encoder() {
        close();
    }

    CodecState state() const noexcept override {
        return codec_->state();
    }

    std::size_t encode_queue_size() const noexcept override {
        return codec_->queue_size();
    }

    void configure(VideoConfig config) override {
        if (!config.width || !config.height)
            throw std::invalid_argument("invalid video encoder configuration: " +
                                        std::to_string(config.width) + "x" +
                                        std::to_string(config.height));
        auto factory = factory_;
        auto create = [factory, config] { return factory(config); };
        if (codec_->state() == CodecState::Configured)
            codec_->reconfigure(std::move(create), {}, config);
        else
            codec_->configure(std::move(create), {}, config);
        config_ = std::move(config);
    }

    void encode(VideoFrame frame, bool key_frame) override {
        (void)frame.timestamp.numerator();
        if (frame.duration && *frame.duration < utils::Fraction{})
            throw std::invalid_argument("frame duration must not be negative: " +
                                        std::to_string(frame.duration->numerator()) + "/" +
                                        std::to_string(frame.duration->denominator()));
        if (!frame.image || frame.image->width() != config_.width ||
            frame.image->height() != config_.height ||
            frame.image->format() != config_.input_format)
            throw std::invalid_argument(
                !frame.image
                    ? "frame image is null"
                    : "frame dimensions or format do not match encoder configuration: got " +
                          std::to_string(frame.image->width()) + "x" +
                          std::to_string(frame.image->height()) + " " +
                          gst_pixel_format_name(frame.image->format()) + ", expected " +
                          std::to_string(config_.width) + "x" + std::to_string(config_.height) +
                          " " + gst_pixel_format_name(config_.input_format));
        codec_->send(EncoderInput{std::move(frame), key_frame});
    }

    std::optional<VideoSample> try_receive() override {
        auto output = codec_->try_receive();
        if (!output)
            return std::nullopt;
        auto& packet = output->buffer;
        auto& parameters = output->parameters;
        if (!parameters)
            throw std::runtime_error("encoder did not provide encoded data/config");
        auto description = *parameters;
        VideoSample sample;
        if (!metadata_ || *metadata_ != description || !last_generation_ ||
            *last_generation_ != output->generation) {
            sample.config = description;
            metadata_ = std::move(description);
        }
        last_generation_ = output->generation;
        sample.packet = std::move(packet);
        return sample;
    }

    utils::Task<void> wait_for_output() override {
        return codec_->wait_for_output();
    }

    utils::Task<void> flush() override {
        return codec_->flush();
    }

    void reset() override {
        codec_->reset();
        metadata_.reset();
        last_generation_.reset();
    }

    void close() noexcept override {
        codec_->close();
    }

  private:
    std::function<std::unique_ptr<Pipeline<true>>(const VideoConfig&)> factory_;
    VideoConfig config_;
    std::optional<VideoConfig> metadata_;
    std::optional<std::size_t> last_generation_;
    std::shared_ptr<Codec<EncoderInput, Packet>> codec_;
};

std::unique_ptr<VideoDecoder> make_decoder(
    utils::Schedule init,
    std::function<std::unique_ptr<Pipeline<false>>(const VideoConfig&, ImageFormat)> factory) {
    return std::make_unique<Decoder>(std::move(init), std::move(factory));
}

std::unique_ptr<VideoEncoder>
make_encoder(utils::Schedule init,
             std::function<std::unique_ptr<Pipeline<true>>(const VideoConfig&)> factory) {
    return std::make_unique<Encoder>(std::move(init), std::move(factory));
}

} // namespace

} // namespace gstreamer_detail

namespace detail {
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init) {
    if (pipeline.input_caps.media_type == "video/x-raw")
        throw std::invalid_argument("decoder pipeline requires encoded video input: " +
                                    pipeline.input_caps.media_type);
    return gstreamer_detail::make_decoder(
        std::move(init), [pipeline = std::move(pipeline)](const VideoConfig&, ImageFormat mode) {
            auto configured = pipeline;
            configured.elements.push_back(GStreamerElement{.factory = "videoconvert"});
            configured.output_caps = GStreamerCaps{
                .media_type = "video/x-raw", .strings = {{"format", gst_pixel_format_name(mode)}}};
            return std::make_unique<gstreamer_detail::Pipeline<false>>(std::move(configured), std::string{});
        });
}

std::unique_ptr<VideoEncoder> make_gstreamer_encoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init) {
    if (pipeline.input_caps.media_type != "video/x-raw")
        throw std::invalid_argument("encoder pipeline requires raw video input: " +
                                    pipeline.input_caps.media_type);
    return gstreamer_detail::make_encoder(std::move(init), [pipeline = std::move(pipeline)](
                                                               const VideoConfig& config) {
        // This private pipeline already declares the output media type.
        // With no requested codec, derive only the family needed to interpret
        // negotiated caps; do not impose a particular profile or level.
        std::string codec = config.codec_id;
        if (codec.empty()) {
            if (!pipeline.output_caps)
                throw std::invalid_argument("custom encoder requires codec or output caps");
            const auto& media = pipeline.output_caps->media_type;
            codec = media == "video/x-h264"   ? "avc1"
                    : media == "video/x-h265" ? "hvc1"
                    : media == "video/x-av1"  ? "av01"
                    : media == "image/jpeg"   ? "mp4v.6C"
                                              : "";
        }
        (void)encoded_media_type(codec);
        const auto identifier = codecs::detail::parse_video_codec_identifier(config.codec_id);
        auto configured = pipeline;
        if (identifier && codecs::detail::is_avc(identifier->sample_entry) &&
            !identifier->parameters.empty()) {
            const auto parameters = identifier->parameters;
            const auto is_hex = [](char value) {
                return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f') ||
                       (value >= 'A' && value <= 'F');
            };
            if (parameters.size() != 6 ||
                !std::all_of(parameters.begin(), parameters.end(), is_hex))
                throw std::invalid_argument("invalid AVC codec string: " + config.codec_id);
            const auto profile = parameters.substr(0, 2);
            const char* name = profile == "42"                        ? "baseline"
                               : (profile == "4d" || profile == "4D") ? "main"
                               : profile == "64"                      ? "high"
                                                                      : nullptr;
            if (!name)
                throw std::invalid_argument("unsupported AVC encoding profile: " + config.codec_id);
            if (!configured.output_caps) {
                configured.output_caps = GStreamerCaps{};
                configured.output_caps->media_type = "video/x-h264";
            }
            if (configured.output_caps->media_type != "video/x-h264")
                throw std::invalid_argument("encoder output caps conflict with requested codec: " +
                                            configured.output_caps->media_type + " vs " +
                                            config.codec_id);
            bool found = false;
            for (const auto& [key, value] : configured.output_caps->strings) {
                if (key == "profile") {
                    if (value != name)
                        throw std::invalid_argument(
                            "encoder profile conflicts with configuration: " + value + " vs " +
                            name);
                    found = true;
                }
            }
            if (!found)
                configured.output_caps->strings.emplace_back("profile", name);
        }
        auto& caps = configured.input_caps;
        bool width = false, height = false;
        for (auto& [key, value] : caps.integers) {
            if (key == "width") {
                value = static_cast<int>(config.width);
                width = true;
            }
            if (key == "height") {
                value = static_cast<int>(config.height);
                height = true;
            }
        }
        if (!width)
            caps.integers.emplace_back("width", static_cast<int>(config.width));
        if (!height)
            caps.integers.emplace_back("height", static_cast<int>(config.height));
        if (config.width > INT_MAX || config.height > INT_MAX)
            throw std::invalid_argument("GStreamer frame dimensions exceed caps limits: " +
                                        std::to_string(config.width) + "x" +
                                        std::to_string(config.height));
        return std::make_unique<gstreamer_detail::Pipeline<true>>(std::move(configured), codec);
    });
}
} // namespace detail

static std::string gstreamer_encoder_codec(std::string_view plugin) {
    initialize();
    auto* factory = gst_element_factory_find(std::string(plugin).c_str());
    if (!factory)
        throw UnsupportedError("GStreamer encoder element not found: " + std::string(plugin));
    std::unique_ptr<GstElementFactory, decltype(&gst_object_unref)> owned(factory,
                                                                          &gst_object_unref);

    std::string codec;
    for (const auto* item = gst_element_factory_get_static_pad_templates(factory); item;
         item = item->next) {
        auto* pad = static_cast<GstStaticPadTemplate*>(item->data);
        if (pad->direction != GST_PAD_SRC)
            continue;
        auto* caps = gst_static_pad_template_get_caps(pad);
        if (!caps)
            continue;
        std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> owned_caps(caps, &gst_caps_unref);
        for (guint i = 0; i < gst_caps_get_size(caps); ++i) {
            const std::string_view type = gst_structure_get_name(gst_caps_get_structure(caps, i));
            const std::string_view resolved = type == "video/x-h264"   ? "avc1"
                                              : type == "video/x-h265" ? "hvc1"
                                              : type == "video/x-av1"  ? "av01"
                                              : type == "image/jpeg"   ? "mp4v.6C"
                                                                       : "";
            if (resolved.empty())
                continue;
            if (!codec.empty() && codec != resolved)
                throw std::invalid_argument("ambiguous GStreamer encoder output: " +
                                            std::string(plugin));
            codec = resolved;
        }
    }
    if (codec.empty())
        throw std::invalid_argument("unsupported GStreamer encoder output: " + std::string(plugin));
    return codec;
}

namespace {

template <typename Options> void validate_cuda_context(const Options& options) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
    if (options.device && options.cuda_context &&
        (options.device->type != DeviceType::CUDA ||
         options.device->id < 0 ||
         static_cast<unsigned>(options.device->id) != options.cuda_context->device_id))
        throw std::invalid_argument("selected device conflicts with shared CUDA context: context=cuda:" +
                                    std::to_string(options.cuda_context->device_id) +
                                    ", device=" + options.device->serialize());
#else
    (void)options;
#endif
}

std::string select_device_plugin(std::string plugin, std::optional<DeviceSpec> device) {
    if (!device)
        return plugin;
    if (device->id < 0)
        throw std::invalid_argument("device index must be nonnegative: " +
                                    std::to_string(device->id));
    if (device->type == DeviceType::CPU) {
        // CPU is the data placement, not a restriction on explicit codec selection.
        if (device->id != 0)
            throw std::invalid_argument("invalid CPU device index: " + std::to_string(device->id));
        return plugin;
    }
    if (device->type != DeviceType::CUDA)
        throw std::invalid_argument("GStreamer codec does not support this device type: " +
                                    device->serialize());
    return detail::select_nvidia_device_plugin(std::move(plugin), device->id);
}

std::string select_factory(std::string_view media, bool encoding, std::optional<DeviceSpec> device,
                           const VideoConfig& config) {
    initialize();
    if (config.width > INT_MAX || config.height > INT_MAX)
        throw std::invalid_argument("GStreamer frame dimensions exceed caps limits: " +
                                    std::to_string(config.width) + "x" +
                                    std::to_string(config.height));
    if (device && (device->id < 0 || (device->type == DeviceType::CPU && device->id != 0)))
        throw std::invalid_argument("invalid GStreamer device index: " +
                                    std::to_string(device->id));
    if (device && device->type != DeviceType::CPU && device->type != DeviceType::CUDA)
        throw std::invalid_argument("GStreamer codec does not support this device type: " +
                                    device->serialize());
    using Factories = std::unique_ptr<GList, decltype(&gst_plugin_feature_list_free)>;
    using Caps = std::unique_ptr<GstCaps, decltype(&gst_caps_unref)>;
    const auto types =
        (encoding ? GST_ELEMENT_FACTORY_TYPE_ENCODER : GST_ELEMENT_FACTORY_TYPE_DECODER) |
        GST_ELEMENT_FACTORY_TYPE_MEDIA_VIDEO | GST_ELEMENT_FACTORY_TYPE_MEDIA_IMAGE;
    Factories factories(gst_element_factory_list_get_elements(types, GST_RANK_NONE),
                        &gst_plugin_feature_list_free);
    Caps encoded(gst_caps_from_string(media.empty()
                                          ? "video/x-h264;video/x-h265;video/x-av1;image/jpeg"
                                          : std::string(media).c_str()),
                 &gst_caps_unref);
    if (!media.empty() && media != "image/jpeg") {
#if GST_CHECK_VERSION(1, 22, 0)
        std::unique_ptr<gchar, decltype(&g_free)> discovered(nullptr, &g_free);
        if (!encoding && !config.codec_privdata.empty() &&
            (media == "video/x-h264" || media == "video/x-h265")) {
            auto* data = gst_buffer_new_allocate(nullptr, config.codec_privdata.size(), nullptr);
            if (!data)
                throw std::bad_alloc();
            gst_buffer_fill(data, 0, config.codec_privdata.data(), config.codec_privdata.size());
            gst_caps_set_simple(encoded.get(), "codec_data", GST_TYPE_BUFFER, data, nullptr);
            gst_buffer_unref(data);
            discovered.reset(gst_codec_utils_caps_get_mime_codec(encoded.get()));
        }
        Caps described(gst_codec_utils_caps_from_mime_codec(
                           discovered ? discovered.get() : config.codec_id.c_str()),
                       &gst_caps_unref);
        if (described)
            encoded.reset(gst_caps_intersect(encoded.get(), described.get()));
#endif
    }
    Caps raw(gst_caps_from_string("video/x-raw(ANY)"), &gst_caps_unref);
    if (config.width)
        gst_caps_set_simple(raw.get(), "width", G_TYPE_INT, static_cast<int>(config.width), nullptr);
    if (config.height)
        gst_caps_set_simple(raw.get(), "height", G_TYPE_INT, static_cast<int>(config.height), nullptr);
    // MPDS-local ranks; never modify the GStreamer registry.
    static const std::map<std::string_view, guint> rank_overrides{
        {"rav1enc", GST_RANK_PRIMARY + 1},
        {"svtav1enc", GST_RANK_NONE}, // Timestamp overflow: mpds-core #6.
    };
    const auto rank = [](GstElementFactory* factory) {
        auto* feature = GST_PLUGIN_FEATURE(factory);
        const auto it = rank_overrides.find(gst_plugin_feature_get_name(feature));
        return it == rank_overrides.end() ? gst_plugin_feature_get_rank(feature) : it->second;
    };
    std::vector<GstElementFactory*> candidates;
    for (auto* item = factories.get(); item; item = item->next) {
        auto* factory = GST_ELEMENT_FACTORY(item->data);
        if (rank(factory) >= GST_RANK_MARGINAL)
            candidates.push_back(factory);
    }
    std::stable_sort(candidates.begin(), candidates.end(), [&](auto* a, auto* b) {
        return rank(a) > rank(b);
    });
    // Stop at the first usable factory instead of constructing matching lists.
    for (auto* factory : candidates) {
        const auto* name = gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory));
        const bool nvidia = detail::is_nvidia_factory(name);
        const auto* klass = gst_element_factory_get_metadata(factory, GST_ELEMENT_METADATA_KLASS);
        const bool hardware = klass && std::strstr(klass, GST_ELEMENT_FACTORY_KLASS_HARDWARE);
        // A hardware factory can be registered even when its device cannot
        // negotiate this stream. Use software unless CUDA was requested.
        if (!device || device->type == DeviceType::CPU) {
            if (nvidia || hardware)
                continue;
        } else if (!nvidia) {
            continue;
        }
        const bool accepts_encoded = encoding
            ? gst_element_factory_can_src_any_caps(factory, encoded.get())
            : gst_element_factory_can_sink_any_caps(factory, encoded.get());
        if (!accepts_encoded)
            continue;
        const bool accepts_raw = encoding
            ? gst_element_factory_can_sink_any_caps(factory, raw.get())
            : gst_element_factory_can_src_any_caps(factory, raw.get());
        if (!accepts_raw)
            continue;
        std::string selected;
        try {
            selected = select_device_plugin(name, device);
        } catch (const std::invalid_argument&) {
            continue;
        }
        // Registry entries can outlive a plugin's availability (for example,
        // when GPU visibility changes). Load its feature without constructing
        // an element or transitioning a throwaway decoder through READY/NULL.
        std::unique_ptr<GstElementFactory, decltype(&gst_object_unref)> selected_factory(
            gst_element_factory_find(selected.c_str()), gst_object_unref);
        std::unique_ptr<GstPluginFeature, decltype(&gst_object_unref)> loaded(
            selected_factory ? gst_plugin_feature_load(GST_PLUGIN_FEATURE(selected_factory.get()))
                             : nullptr,
            gst_object_unref);
        if (!loaded)
            continue;
        return selected;
    }
    throw UnsupportedError(std::string("no GStreamer ") + (encoding ? "encoder" : "decoder") +
                           " available for " +
                           (media.empty() ? "supported MP4 video caps" : std::string(media)) +
                           (device ? " on " + device->serialize() : ""));
}

GStreamerPipeline encoder_pipeline(const VideoConfig& config,
                                   const GStreamerEncoderOptions& options,
                                   const std::string& requested_plugin) {
    initialize();
    validate_cuda_context(options);
    const auto media = encoded_media_type(config.codec_id);
    const auto plugin = select_device_plugin(
        requested_plugin.empty() ? select_factory(media, true, options.device, config)
                                 : requested_plugin,
        options.device);
    if (config.width > INT_MAX || config.height > INT_MAX)
        throw std::invalid_argument("GStreamer frame dimensions exceed caps limits: " +
                                    std::to_string(config.width) + "x" +
                                    std::to_string(config.height));
    const auto* format = gst_pixel_format_name(config.input_format);
    GStreamerCaps raw{
        .media_type = "video/x-raw",
        .strings = {{"format", format}},
        .integers = {{"width", static_cast<int>(config.width)},
                     {"height", static_cast<int>(config.height)}},
        .framerate = options.framerate.value_or(std::pair{25, 1}),
    };
    GStreamerPipeline pipeline{
        .input_caps = std::move(raw),
        .cuda_context = options.cuda_context,
    };
    if (options.pixel_format &&
        gst_video_format_from_string(options.pixel_format->c_str()) == GST_VIDEO_FORMAT_UNKNOWN)
        throw std::invalid_argument("unknown GStreamer encoder pixel format: " +
                                    *options.pixel_format);
    if (!detail::append_nvidia_encoder(pipeline, plugin, options, config.input_format)) {
        std::unique_ptr<GstElementFactory, decltype(&gst_object_unref)> factory(
            gst_element_factory_find(plugin.c_str()), gst_object_unref);
        GStreamerCaps converted{.media_type = "video/x-raw"};
        if (options.pixel_format)
            converted.strings.emplace_back("format", *options.pixel_format);
        auto incoming = std::unique_ptr<GstCaps, decltype(&gst_caps_unref)>(
            build_caps(pipeline.input_caps), gst_caps_unref);
        const bool accepts_input = factory &&
            gst_element_factory_can_sink_all_caps(factory.get(), incoming.get());
        if (!accepts_input || (options.pixel_format && *options.pixel_format != format))
            pipeline.elements.push_back(GStreamerElement{
                .factory = "videoconvert",
                .output_caps = options.pixel_format ? std::optional(converted) : std::nullopt,
            });
        pipeline.elements.push_back(GStreamerElement{.factory = plugin,
                                                      .properties = options.properties});
    }
    GStreamerCaps output{.media_type = media};
    const auto identifier = codecs::detail::parse_video_codec_identifier(config.codec_id);
    if (media == "video/x-h264") {
        output.strings = {{"stream-format", identifier && identifier->sample_entry ==
                                                              codecs::detail::VideoSampleEntry::Avc3
                                                ? "avc3"
                                                : "avc"},
                          {"alignment", "au"}};
    } else if (media == "video/x-h265") {
        output.strings = {{"stream-format", identifier && identifier->sample_entry ==
                                                              codecs::detail::VideoSampleEntry::Hev1
                                                ? "hev1"
                                                : "hvc1"},
                          {"alignment", "au"}};
    } else if (media == "video/x-av1") {
        output.strings = {{"stream-format", "obu-stream"}, {"alignment", "tu"}};
        // GStreamer 1.16 has no av1parse; direct temporal-unit output
        // remains supported when that plugin is unavailable.
        std::unique_ptr<GstElementFactory, decltype(&gst_object_unref)> parser(
            gst_element_factory_find("av1parse"), gst_object_unref);
        if (parser)
            pipeline.elements.push_back(GStreamerElement{.factory = "av1parse"});
    }
    // The parser negotiates access-unit alignment and MP4 NAL framing with
    // appsink. Its passthrough path leaves compatible encoder output unchanged.
    if (media == "video/x-h264" || media == "video/x-h265")
        pipeline.elements.push_back(GStreamerElement{
            .factory = media == "video/x-h264" ? "h264parse" : "h265parse"});
    pipeline.output_caps = std::move(output);
    return pipeline;
}

GStreamerPipeline decoder_pipeline(const VideoConfig& config,
                                   const GStreamerDecoderOptions& options,
                                   const std::string& requested_plugin, ImageFormat mode) {
    initialize();
    validate_cuda_context(options);
    const auto media = encoded_media_type(config.codec_id);
    const auto plugin = select_device_plugin(
        requested_plugin.empty() ? select_factory(media, false, options.device, config) : requested_plugin,
        options.device);
    const auto identifier = codecs::detail::parse_video_codec_identifier(config.codec_id);
    GStreamerCaps input{.media_type = media};
    if (media == "video/x-h264")
        input.strings = {
            {"stream-format", config.codec_privdata.empty() ? "byte-stream"
                              : identifier->sample_entry == codecs::detail::VideoSampleEntry::Avc3
                                  ? "avc3"
                                  : "avc"},
            {"alignment", "au"}};
    else if (media == "video/x-h265")
        input.strings = {
            {"stream-format", config.codec_privdata.empty() ? "byte-stream"
                              : identifier->sample_entry == codecs::detail::VideoSampleEntry::Hev1
                                  ? "hev1"
                                  : "hvc1"},
            {"alignment", "au"}};
    else if (media == "image/jpeg")
        input.booleans = {{"parsed", true}};
    GStreamerPipeline pipeline{
        .input_caps = std::move(input),
        .output_caps =
            GStreamerCaps{
                .media_type = "video/x-raw",
                .strings = {{"format", gst_pixel_format_name(mode)}},
            },
        .cuda_context = options.cuda_context,
    };
    // GStreamer negotiates decoder input framing through the parser, without
    // choosing elements from pad-template capabilities ahead of negotiation.
    if (media == "video/x-h264" || media == "video/x-h265")
        pipeline.elements.push_back(GStreamerElement{
            .factory = media == "video/x-h264" ? "h264parse" : "h265parse"});
    else if (media == "video/x-av1") {
        std::unique_ptr<GstElementFactory, decltype(&gst_object_unref)> parser(
            gst_element_factory_find("av1parse"), gst_object_unref);
        if (parser)
            pipeline.elements.push_back(GStreamerElement{.factory = "av1parse"});
    }
    if (!detail::append_nvidia_decoder(pipeline, plugin, options)) {
        pipeline.elements.push_back(
            GStreamerElement{.factory = plugin, .properties = options.properties});
        pipeline.elements.push_back(GStreamerElement{.factory = "videoconvert"});
    }
    return pipeline;
}
} // namespace

namespace {
std::unique_ptr<VideoEncoder> make_gstreamer_encoder_for_codec(
    std::string_view plugin, std::string_view codec_id, GStreamerEncoderOptions options,
    utils::Schedule schedule = {}) {
    if (options.device && options.device->type == DeviceType::Auto)
        options.device.reset();
    return gstreamer_detail::make_encoder(
        std::move(schedule), [options = std::move(options), plugin = std::string(plugin),
                              codec = std::string(codec_id)](const VideoConfig& config) {
            auto negotiated = config;
            if (!codec.empty()) {
                if (!negotiated.codec_id.empty() && negotiated.codec_id != codec)
                    throw std::invalid_argument(
                        "requested video codec conflicts with encoder facade: requested " +
                        negotiated.codec_id + ", facade " + codec);
                negotiated.codec_id = codec;
            }
            auto selected = plugin;
            if (selected.empty())
                selected = select_factory(
                    negotiated.codec_id.empty() ? std::string_view{}
                                                : encoded_media_type(negotiated.codec_id),
                    true, options.device, negotiated);
            if (negotiated.codec_id.empty()) {
                negotiated.codec_id = gstreamer_encoder_codec(selected);
            }
            auto pipeline = encoder_pipeline(negotiated, options, selected);
            return std::make_unique<gstreamer_detail::Pipeline<true>>(std::move(pipeline),
                                                                      negotiated.codec_id);
        });
}

std::pair<int, int> default_framerate(std::optional<utils::Fraction> time_base) {
    const auto tb = time_base.value_or(utils::Fraction(1, 1'000'000)).reduce();
    const auto num = tb.denominator();
    const auto den = tb.numerator();
    if (num > 0 && den > 0 && num <= INT_MAX && den <= INT_MAX && num >= den && num <= 240 * den)
        return {static_cast<int>(num), static_cast<int>(den)};
    return {25, 1};
}

GStreamerEncoderOptions encoder_settings(const ColumnCreateOptions& options) {
    return {
        .properties = options.encoder_options,
        .device = options.device,
        .framerate = default_framerate(options.time_base),
    };
}
} // namespace

std::unique_ptr<VideoEncoder> make_gstreamer_encoder(std::string_view plugin,
                                                     GStreamerEncoderOptions options,
                                                     utils::Schedule schedule) {
    return make_gstreamer_encoder_for_codec(plugin, {}, std::move(options), std::move(schedule));
}

std::unique_ptr<VideoDecoder> make_gstreamer_decoder(std::string_view plugin,
                                                     GStreamerDecoderOptions options,
                                                     utils::Schedule schedule) {
    if (options.device && options.device->type == DeviceType::Auto)
        options.device.reset();
    return gstreamer_detail::make_decoder(
        std::move(schedule), [options = std::move(options), plugin = std::string(plugin)](
                                 const VideoConfig& config, ImageFormat mode) {
            return std::make_unique<gstreamer_detail::Pipeline<false>>(
                decoder_pipeline(config, options, plugin, mode), std::string{});
        });
}

void register_av_gstreamer(DatasetCodecRegistry& registry) {
    registry.register_encoder(
        "gstreamer:",
        EncoderRegistration{
            .codecs = {"avc1", "avc3", "hvc1", "hev1", "av01", "mp4v.6C"},
            .factory = [](std::string_view plugin, const ColumnCreateOptions& options) {
                return make_gstreamer_encoder_for_codec(plugin, {}, encoder_settings(options));
            },
        });
    registry.register_decoder(
        "gstreamer:",
        DecoderRegistration{
            .codecs = {"avc1", "avc3", "hvc1", "hev1", "av01", "mp4v.6C"},
            .factory = [](std::string_view plugin, const ColumnOpenOptions& options) {
                return make_gstreamer_decoder(
                    plugin, {.properties = options.decoder_options, .device = options.device});
            },
        });
    const auto register_format = [&registry](std::string name, std::string codec,
                                             std::vector<std::string> identifiers) {
        registry.register_encoder(
            name,
            EncoderRegistration{
                .codecs = identifiers,
                .factory = [codec = std::move(codec)](
                               std::string_view, const ColumnCreateOptions& options) -> Encoder {
                    return make_gstreamer_encoder_for_codec({}, codec, encoder_settings(options));
                },
            });
        registry.register_decoder(
            name, DecoderRegistration{
                      .codecs = std::move(identifiers),
                      .factory = [](std::string_view, const ColumnOpenOptions& options) -> Decoder {
                          return make_gstreamer_decoder({}, {.properties = options.decoder_options,
                                                             .device = options.device});
                      },
                  });
    };
    register_format("h264", "avc1", {"avc1", "avc3"});
    register_format("h265", "hvc1", {"hvc1", "hev1"});
    register_format("av1", "av01", {"av01"});
    register_format("jpeg", "mp4v.6C", {"mp4v.6C"});
    registry.register_default_encoder(DataType::Image, "gstreamer:");
    registry.register_default_decoder(DataType::Image, "gstreamer:");
}

std::shared_ptr<GStreamerCudaContext> make_gstreamer_cuda_context(unsigned int device_id) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
    initialize();
    if (!gst_cuda_load_library())
        throw std::runtime_error("GStreamer CUDA driver initialization failed");
    return std::make_shared<GStreamerCudaContext>(device_id);
#else
    (void)device_id;
    throw UnsupportedError("GStreamer CUDA context support not built");
#endif
}

} // namespace mpds::codecs
