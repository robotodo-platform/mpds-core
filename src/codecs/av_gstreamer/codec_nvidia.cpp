// SPDX-License-Identifier: Apache-2.0
#include "codec_nvidia.hpp"
#include "timestamps.hpp"
#include <algorithm>
#include <gst/video/gstvideoencoder.h>
#include <stdexcept>

namespace mpds::codecs::detail {
namespace {

enum class NvidiaBackend { None, NvCodec, V4L2 };

NvidiaBackend nvidia_backend(std::string_view factory_name) {
    auto* factory = gst_element_factory_find(std::string(factory_name).c_str());
    if (!factory) {
        if (factory_name == "nvh264enc" || factory_name == "nvh265enc" ||
            factory_name == "nvh264dec" || factory_name == "nvh265dec" ||
            factory_name == "nvav1enc" || factory_name == "nvav1dec")
            return NvidiaBackend::NvCodec;
        if (factory_name == "nvv4l2h264enc" || factory_name == "nvv4l2h265enc" ||
            factory_name == "nvv4l2decoder")
            return NvidiaBackend::V4L2;
        return NvidiaBackend::None;
    }
    const auto* name = gst_plugin_feature_get_plugin_name(GST_PLUGIN_FEATURE(factory));
    const std::string_view plugin = name ? name : "";
    const auto backend = plugin == "nvcodec"          ? NvidiaBackend::NvCodec
                         : plugin == "nvvideo4linux2" ? NvidiaBackend::V4L2
                                                     : NvidiaBackend::None;
    gst_object_unref(factory);
    return backend;
}

bool plugin_available(std::string_view plugin) {
    auto* factory = gst_element_factory_find(std::string(plugin).c_str());
    if (!factory)
        return false;
    gst_object_unref(factory);
    return true;
}

#ifdef MPDS_HAS_GSTREAMER_CUDA
std::shared_ptr<GStreamerCudaContext> default_cuda_context(int device) {
    static std::mutex mutex;
    static std::map<int, std::shared_ptr<GStreamerCudaContext>> contexts;
    std::lock_guard lock(mutex);
    auto& context = contexts[device];
    if (!context)
        context = make_gstreamer_cuda_context(static_cast<unsigned int>(device));
    return context;
}
#endif

void select_cuda_context(GStreamerPipeline& pipeline, std::optional<DeviceSpec> device,
                         NvidiaBackend backend) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
    if (!pipeline.cuda_context && device && device->type == DeviceType::CUDA &&
        backend == NvidiaBackend::NvCodec)
        pipeline.cuda_context = default_cuda_context(device->id);
#else
    (void)pipeline;
    (void)device;
    (void)backend;
#endif
}

unsigned reorder_bound(GstElement* encoder) {
    const auto* factory = gst_element_get_factory(encoder);
    const auto* plugin = gst_plugin_feature_get_plugin_name(GST_PLUGIN_FEATURE(factory));
    const char* name = g_strcmp0(plugin, "nvvideo4linux2") == 0 ? "num-B-Frames" : "bframes";
    const auto* property = g_object_class_find_property(G_OBJECT_GET_CLASS(encoder), name);
    // NVENC only exposes this property on devices supporting B-frames.
    // Explicitly requesting an absent property is rejected by configure_element.
    if (!property)
        return 0;
    if (!(property->flags & G_PARAM_READABLE))
        throw std::runtime_error(std::string("NVIDIA encoder has no readable B-frame count: ") +
                                 name);
    GValue value = G_VALUE_INIT;
    g_value_init(&value, G_PARAM_SPEC_VALUE_TYPE(property));
    g_object_get_property(G_OBJECT(encoder), name, &value);
    const auto count = G_VALUE_HOLDS_UINT(&value)
                           ? static_cast<std::int64_t>(g_value_get_uint(&value))
                       : G_VALUE_HOLDS_INT(&value) ? g_value_get_int(&value)
                                                   : -1;
    g_value_unset(&value);
    if (count < 0)
        throw std::runtime_error("unsupported NVIDIA encoder B-frame count: " +
                                 std::to_string(count));
    return static_cast<unsigned>(count);
}

std::int64_t signed_ticks(utils::Fraction timestamp) {
    return timestamp < utils::Fraction{}
               ? -static_cast<std::int64_t>(to_gst(utils::Fraction{} - timestamp))
               : static_cast<std::int64_t>(to_gst(timestamp));
}

GstClockTime segment_position(const GstSegment* segment, utils::Fraction timestamp) {
    // Our encoder segments have unit applied rate. GstSegment supports
    // negative stream times, but its inverse accepts unsigned stream time.
    const auto ticks = signed_ticks(timestamp);
    guint64 position = 0;
    const auto sign = gst_segment_position_from_stream_time_full(
        segment, GST_FORMAT_TIME, ticks < 0 ? 0 : ticks, &position);
    if (sign != 1 || !GST_CLOCK_TIME_IS_VALID(position))
        throw std::runtime_error("NVIDIA DTS cannot be represented in the encoder segment: " +
                                 std::to_string(timestamp.numerator()) + "/" +
                                 std::to_string(timestamp.denominator()));
    if (ticks < 0) {
        const auto magnitude = static_cast<guint64>(-ticks);
        if (segment->applied_rate != 1.0 || position < magnitude)
            throw std::runtime_error(
                "NVIDIA encoder segment lacks negative DTS headroom: position=" +
                std::to_string(position) + ", needed=" + std::to_string(magnitude));
        position -= magnitude;
    }
    return position;
}

} // namespace

bool is_nvidia_factory(std::string_view factory) {
    return nvidia_backend(factory) != NvidiaBackend::None;
}

std::string select_nvidia_device_plugin(std::string plugin, int device) {
    const auto backend = nvidia_backend(plugin);
    if (backend == NvidiaBackend::V4L2) {
        // V4L2 selects NVIDIA hardware, but does not select a GPU by index.
        return plugin;
    }
    if (backend != NvidiaBackend::NvCodec)
        throw std::invalid_argument(
            "selected GStreamer codec cannot target the requested CUDA device: " + plugin +
            " (cuda:" + std::to_string(device) + ")");

    // nvcodec registers per-device factories; cuda-device-id is read-only.
    struct DeviceFactory {
        std::string_view factory;
        std::string_view device_prefix;
        std::string_view suffix;
    };
    constexpr DeviceFactory factories[] = {
        {"nvh264enc", "nvh264device", "enc"},
        {"nvh264dec", "nvh264device", "dec"},
        {"nvh265enc", "nvh265device", "enc"},
        {"nvh265dec", "nvh265device", "dec"},
        {"nvav1enc", "nvav1device", "enc"},
        {"nvav1dec", "nvav1device", "dec"},
    };
    for (const auto& factory : factories) {
        const auto selected = std::string(factory.device_prefix) +
                              std::to_string(device) + std::string(factory.suffix);
        if (plugin == selected)
            return plugin;
        if (plugin != factory.factory)
            continue;
        if (device == 0)
            return plugin;
        if (!plugin_available(selected))
            throw std::invalid_argument("GStreamer CUDA device factory unavailable: " + selected);
        return selected;
    }
    throw std::invalid_argument(
        "selected GStreamer codec cannot target the requested CUDA device: " + plugin +
        " (cuda:" + std::to_string(device) + ")");
}

bool append_nvidia_encoder(GStreamerPipeline& pipeline, const std::string& plugin,
                           const GStreamerEncoderOptions& options, ImageFormat input_format) {
    const auto backend = nvidia_backend(plugin);
    if (backend == NvidiaBackend::None)
        return false;
    select_cuda_context(pipeline, options.device, backend);

    GStreamerCaps converted{.media_type = "video/x-raw"};
    if (options.pixel_format)
        converted.strings.emplace_back("format", *options.pixel_format);
    if (backend == NvidiaBackend::NvCodec) {
        if (input_format == ImageFormat::GRAY8)
            pipeline.elements.push_back(GStreamerElement{.factory = "videoconvert"});
        std::map<std::string, std::string> cuda_properties;
        if (options.device && options.device->type == DeviceType::CUDA)
            cuda_properties.emplace("cuda-device-id", std::to_string(options.device->id));
        pipeline.elements.push_back(
            GStreamerElement{.factory = "cudaupload", .properties = cuda_properties});
        converted.memory_feature = "memory:CUDAMemory";
        pipeline.elements.push_back(GStreamerElement{
            .factory = "cudaconvert", .properties = std::move(cuda_properties),
            .output_caps = std::move(converted),
        });
    } else {
        pipeline.elements.push_back(GStreamerElement{.factory = "videoconvert"});
        converted.memory_feature = "memory:NVMM";
        pipeline.elements.push_back(GStreamerElement{
            .factory = "nvvidconv", .output_caps = std::move(converted),
        });
    }
    pipeline.elements.push_back(GStreamerElement{.factory = plugin,
                                                  .properties = options.properties});
    return true;
}

bool append_nvidia_decoder(GStreamerPipeline& pipeline, const std::string& plugin,
                           const GStreamerDecoderOptions& options) {
    const auto backend = nvidia_backend(plugin);
    if (backend == NvidiaBackend::None)
        return false;
    select_cuda_context(pipeline, options.device, backend);
    pipeline.elements.push_back(GStreamerElement{.factory = plugin,
                                                  .properties = options.properties});
    if (backend == NvidiaBackend::V4L2) {
        // Jetson NVMM is not a CUDA allocation; use CPU output.
        pipeline.elements.push_back(GStreamerElement{
            .factory = "nvvidconv",
            .output_caps = GStreamerCaps{.media_type = "video/x-raw"},
        });
    } else if (options.device && options.device->type == DeviceType::CUDA) {
        pipeline.output_caps->memory_feature = "memory:CUDAMemory";
        pipeline.elements.push_back(GStreamerElement{
            .factory = "cudaconvert",
            .output_caps = pipeline.output_caps,
        });
        return true;
    } else {
        pipeline.elements.push_back(GStreamerElement{.factory = "cudadownload"});
    }
    pipeline.elements.push_back(GStreamerElement{.factory = "videoconvert"});
    return true;
}

NvidiaDtsReconstructor::NvidiaDtsReconstructor(unsigned reorder)
    : reorder_(reorder) {
    window_.reserve(static_cast<std::size_t>(reorder) + 1);
}

std::unique_ptr<NvidiaDtsReconstructor>
NvidiaDtsReconstructor::install(GstElement* encoder) {
    if (!GST_IS_VIDEO_ENCODER(encoder))
        return {};
    auto* factory = gst_element_get_factory(encoder);
    if (!factory || !is_nvidia_factory(gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory))))
        return {};
    std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> h26x(
        gst_caps_from_string("video/x-h264;video/x-h265"), gst_caps_unref);
    if (!gst_element_factory_can_src_any_caps(factory, h26x.get()))
        return {};
    const auto reorder = reorder_bound(encoder);
    if (!reorder)
        return {};
    auto clock =
        std::unique_ptr<NvidiaDtsReconstructor>(new NvidiaDtsReconstructor(reorder));
    auto* pad = gst_element_get_static_pad(encoder, "src");
    if (!pad)
        throw std::runtime_error("NVIDIA encoder has no source pad");
    const auto probe = gst_pad_add_probe(
        pad, static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER |
                                         GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM),
        [](GstPad* pad, GstPadProbeInfo* info, gpointer data) {
            try {
                auto* clock = static_cast<NvidiaDtsReconstructor*>(data);
                if (GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM) {
                    if (GST_EVENT_TYPE(GST_PAD_PROBE_INFO_EVENT(info)) == GST_EVENT_SEGMENT)
                        clock->adjust_segment(info);
                } else {
                    clock->reconstruct(info);
                }
                return GST_PAD_PROBE_OK;
            } catch (const std::exception& error) {
                auto* element = gst_pad_get_parent_element(pad);
                if (element) {
                    GST_ELEMENT_ERROR(element, STREAM, FAILED, ("%s", error.what()), (nullptr));
                    gst_object_unref(element);
                }
                return GST_PAD_PROBE_DROP;
            }
        },
        clock.get(), nullptr);
    gst_object_unref(pad);
    if (!probe)
        throw std::runtime_error("NVIDIA DTS reconstruction probe installation failed");
    return clock;
}

void NvidiaDtsReconstructor::submit(GstClockTime pts, utils::Fraction exact_pts) {
    std::lock_guard lock(mutex_);
    if (last_input_ && exact_pts <= *last_input_)
        throw std::invalid_argument("encoder input PTS must be strictly increasing: " +
                                    std::to_string(exact_pts.numerator()) + "/" +
                                    std::to_string(exact_pts.denominator()) + " <= " +
                                    std::to_string(last_input_->numerator()) + "/" +
                                    std::to_string(last_input_->denominator()));
    if (!pending_.emplace(pts, exact_pts).second)
        throw std::invalid_argument("duplicate encoder input PTS: " + std::to_string(pts));
    if (!first_input_)
        first_input_ = exact_pts;
    if (!input_interval_ && last_input_)
        input_interval_ = exact_pts - *last_input_;
    last_input_ = exact_pts;
}

void NvidiaDtsReconstructor::adjust_segment(GstPadProbeInfo* info) {
    auto* event = GST_PAD_PROBE_INFO_EVENT(info);
    gst_event_copy_segment(event, &encoder_segment_);
    if (encoder_segment_.format != GST_FORMAT_TIME || encoder_segment_.applied_rate != 1.0)
        throw std::runtime_error("NVIDIA encoder requires a unit-rate time segment: format=" +
                                 std::to_string(static_cast<int>(encoder_segment_.format)) +
                                 ", applied_rate=" + std::to_string(encoder_segment_.applied_rate));
    parser_segment_ = encoder_segment_;
    // Match nvcodec's native negative-DTS reserve, but shift only the
    // output segment. Jetson must receive the original input timestamps.
    constexpr GstClockTime reserve = 1000 * 60 * 60 * GST_SECOND;
    segment_shift_ = encoder_segment_.start < reserve ? reserve - encoder_segment_.start : 0;
    if (!segment_shift_)
        return;
    for (auto* field : {&parser_segment_.start, &parser_segment_.stop,
                        &parser_segment_.position}) {
        if (!GST_CLOCK_TIME_IS_VALID(*field))
            continue;
        if (*field >= GST_CLOCK_TIME_NONE - segment_shift_)
            throw std::overflow_error("NVIDIA output segment exceeds GstClockTime: value=" +
                                      std::to_string(*field) +
                                      ", shift=" + std::to_string(segment_shift_));
        *field += segment_shift_;
    }
    auto* adjusted = gst_event_new_segment(&parser_segment_);
    gst_event_set_seqnum(adjusted, gst_event_get_seqnum(event));
    gst_event_unref(event);
    GST_PAD_PROBE_INFO_DATA(info) = adjusted;
}

void NvidiaDtsReconstructor::reconstruct(GstPadProbeInfo* info) {
    auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    const auto* segment = &parser_segment_;
    const auto pts = stream_timestamp(&encoder_segment_, GST_BUFFER_PTS(buffer));
    if (!pts)
        throw std::runtime_error("NVIDIA encoder output has no PTS");
    const auto key = to_gst(pts);
    std::lock_guard lock(mutex_);
    const auto pending = pending_.find(key);
    if (pending == pending_.end())
        throw std::runtime_error("NVIDIA encoder output PTS does not match an input frame: pts=" +
                                 std::to_string(key));
    // Like FFmpeg's DTS generator, prime a bounded ordered PTS window with
    // extrapolated decode instants preceding the first presentation instant.
    // The first observed interval is only a startup step, not a time base.
    if (!last_dts_) {
        auto anchor = std::min(*first_input_, pending->second);
        const auto available = segment_position(segment, anchor);
        const auto max_ticks = std::min<guint64>(available, INT64_MAX) / reorder_;
        if (!max_ticks)
            throw std::runtime_error("NVIDIA encoder segment lacks DTS headroom: available=" +
                                     std::to_string(available) +
                                     ", reorder=" + std::to_string(reorder_));
        const auto tick = utils::Fraction(1, GST_SECOND);
        const auto step = std::clamp(input_interval_.value_or(tick), tick,
                                     utils::Fraction(max_ticks, GST_SECOND));
        for (unsigned i = 0; i < reorder_; ++i) {
            anchor = anchor - step;
            window_.push_back(anchor);
        }
        std::reverse(window_.begin(), window_.end());
    }
    window_.insert(std::lower_bound(window_.begin(), window_.end(), pending->second),
                   pending->second);
    const auto dts = window_.front();
    window_.erase(window_.begin());
    if ((last_dts_ && dts <= *last_dts_) || dts > pending->second)
        throw std::runtime_error("NVIDIA encoder exceeded configured decode reorder bound: reorder=" +
                                 std::to_string(reorder_));
    if (last_dts_ && signed_ticks(dts) <= signed_ticks(*last_dts_))
        throw std::runtime_error("NVIDIA decode timestamps collide on GstClockTime: ticks=" +
                                 std::to_string(signed_ticks(dts)));
    const auto position = segment_position(segment, dts);
    buffer = gst_buffer_make_writable(buffer);
    GST_PAD_PROBE_INFO_DATA(info) = buffer;
    if (!buffer)
        throw std::bad_alloc();
    if (GST_BUFFER_PTS(buffer) >= GST_CLOCK_TIME_NONE - segment_shift_)
        throw std::overflow_error("NVIDIA output PTS exceeds GstClockTime: pts=" +
                                  std::to_string(GST_BUFFER_PTS(buffer)) +
                                  ", shift=" + std::to_string(segment_shift_));
    GST_BUFFER_PTS(buffer) += segment_shift_;
    GST_BUFFER_DTS(buffer) = position;
    // A nominal encoder duration is not the reconstructed decode interval.
    GST_BUFFER_DURATION(buffer) = GST_CLOCK_TIME_NONE;
    output_.push_back({key, dts});
    pending_.erase(pending);
    last_dts_ = dts;
}

utils::Fraction NvidiaDtsReconstructor::receive(GstClockTime pts,
                                                std::optional<utils::Fraction> transport_dts) {
    std::lock_guard lock(mutex_);
    if (output_.empty() || output_.front().pts != pts)
        throw std::runtime_error(
            "GStreamer parser changed NVIDIA encoder output PTS or order: got=" +
            std::to_string(pts) +
            (output_.empty() ? ", expected none"
                             : ", expected=" + std::to_string(output_.front().pts)));
    const auto dts = output_.front().dts;
    if (!transport_dts || signed_ticks(*transport_dts) != signed_ticks(dts))
        throw std::runtime_error(
            "GStreamer parser changed reconstructed NVIDIA DTS: expected=" +
            std::to_string(signed_ticks(dts)) +
            (transport_dts ? ", got=" + std::to_string(signed_ticks(*transport_dts))
                           : ", got none"));
    output_.pop_front();
    return dts;
}

void NvidiaDtsReconstructor::finish() {
    std::lock_guard lock(mutex_);
    if (!pending_.empty())
        throw std::runtime_error(
            "NVIDIA encoder failed to emit every submitted video frame: missing=" +
            std::to_string(pending_.size()));
    if (!output_.empty())
        throw std::runtime_error(
            "GStreamer parser failed to emit every encoded video frame: remaining=" +
            std::to_string(output_.size()));
}

} // namespace mpds::codecs::detail
