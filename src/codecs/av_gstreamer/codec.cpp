#include "backend.hpp"
#include "image.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/gstreamer.hpp"
#include "pipeline.hpp"
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gst/pbutils/pbutils.h>
#include <gst/video/video.h>
#ifdef MPDS_HAS_GSTREAMER_CUDA
#include <gst/cuda/gstcudacontext.h>
#include <gst/cuda/gstcudaloader.h>
#include <gst/cuda/gstcudautils.h>
#endif
#include <atomic>
#include <climits>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace mpds::av::detail {
Tensor GStreamerImage::tensor() const {
    auto* caps = gst_sample_get_caps(sample_.get());
    const auto* features = caps ? gst_caps_get_features(caps, 0) : nullptr;
    if (!features || gst_caps_features_is_any(features) ||
        !gst_caps_features_contains(features, GST_CAPS_FEATURE_MEMORY_SYSTEM_MEMORY))
        throw std::logic_error("tensor() cannot implicitly download hardware video memory");

    if (format_ == PixelFormat::YUV420P || format_ == PixelFormat::NV12) {
        auto target = std::unique_ptr<GstCaps, decltype(&gst_caps_unref)>(
            gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "RGB",
                                "width", G_TYPE_INT, static_cast<int>(width()),
                                "height", G_TYPE_INT, static_cast<int>(height()), nullptr),
            gst_caps_unref);
        GError* error = nullptr;
        auto* converted = gst_video_convert_sample(sample_.get(), target.get(),
                                                   5 * GST_SECOND, &error);
        if (!converted) {
            const std::string reason = error ? error->message : "unknown error";
            if (error)
                g_error_free(error);
            throw std::runtime_error("GStreamer tensor color conversion failed: " + reason);
        }
        auto owner = std::shared_ptr<GstSample>(converted, gst_sample_unref);
        GstVideoInfo info{};
        if (!gst_video_info_from_caps(&info, gst_sample_get_caps(owner.get())))
            throw std::runtime_error("converted Image has invalid caps");
        return GStreamerImage(std::move(owner), info, PixelFormat::RGB24).tensor();
    }

    struct Mapping {
        std::shared_ptr<GstSample> sample;
        GstVideoFrame frame{};
        bool mapped = false;
        explicit Mapping(std::shared_ptr<GstSample> owner) : sample(std::move(owner)) {}
        ~Mapping() {
            if (mapped)
                gst_video_frame_unmap(&frame);
        }
    };
    auto owner = std::make_shared<Mapping>(sample_);
    if (!gst_video_frame_map(&owner->frame, &info_, gst_sample_get_buffer(sample_.get()),
                             GST_MAP_READ))
        throw std::runtime_error("unable to map GStreamer image pixels");
    owner->mapped = true;
    const auto stride = GST_VIDEO_FRAME_PLANE_STRIDE(&owner->frame, 0);
    const auto width_bytes = static_cast<std::size_t>(width()) *
                             (format_ == PixelFormat::RGB24 ? 3u : 1u);
    if (stride <= 0 || static_cast<std::size_t>(stride) < width_bytes)
        throw std::runtime_error("invalid GStreamer RGB/Gray frame stride");
    const auto size = static_cast<std::size_t>(height() - 1) * stride + width_bytes;
    auto buffer = Buffer::wrap(owner, GST_VIDEO_FRAME_PLANE_DATA(&owner->frame, 0), size);
    if (format_ == PixelFormat::RGB24)
        return Tensor(std::move(buffer), {kDLUInt, 8, 1}, {height(), width(), 3},
                      {stride, 3, 1});
    return Tensor(std::move(buffer), {kDLUInt, 8, 1}, {height(), width()}, {stride, 1});
}
} // namespace mpds::av::detail

namespace mpds::av {
using detail::GStreamerCaps;
using detail::GStreamerElement;
using detail::GStreamerInputMode;
using detail::GStreamerImage;
using detail::GStreamerPipeline;
#ifdef MPDS_HAS_GSTREAMER_CUDA
class GStreamerCudaContext {
  public:
    explicit GStreamerCudaContext(unsigned int device_id)
        : handle(gst_cuda_context_new(device_id)), device_id(device_id) {
        if (!handle)
            throw std::runtime_error("GStreamer CUDA context creation failed");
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
bool is_codec(std::string_view codec, std::string_view prefix) {
    // GStreamer reports bare codec families for elementary byte-stream
    // output without a codec initialization record.
    return codec.starts_with(prefix) ||
           (prefix.ends_with('.') && codec == prefix.substr(0, prefix.size() - 1));
}

bool is_jpeg_codec(std::string_view codec) {
    return codec == "mp4v.6C";
}

std::string encoded_media_type(std::string_view codec) {
    if (is_codec(codec, "avc1.") || is_codec(codec, "avc3."))
        return "video/x-h264";
    if (is_codec(codec, "hvc1.") || is_codec(codec, "hev1."))
        return "video/x-h265";
    if (is_codec(codec, "av01."))
        return "video/x-av1";
    if (is_jpeg_codec(codec))
        return "image/jpeg";
    throw std::invalid_argument("unsupported GStreamer codec: " + std::string(codec));
}

void initialize() {
    static std::once_flag once;
    std::call_once(once, [] { gst_init(nullptr, nullptr); });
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
            throw std::invalid_argument("invalid GStreamer framerate");
        }
        gst_caps_set_simple(caps, "framerate", GST_TYPE_FRACTION, numerator, denominator, nullptr);
    }
    return caps;
}

void configure_element(GstElement* element, const GStreamerElement& spec) {
    for (const auto& [name, input] : spec.properties) {
        auto* property = g_object_class_find_property(G_OBJECT_GET_CLASS(element), name.c_str());
        if (!property || !(property->flags & G_PARAM_WRITABLE))
            throw std::invalid_argument("unknown or read-only GStreamer property: " + name);
        const auto type = G_PARAM_SPEC_VALUE_TYPE(property);
        GValue value = G_VALUE_INIT;
        g_value_init(&value, type);
        const bool converted = std::visit(
            [&](const auto& v) -> bool {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, std::string>) {
                    if (type == G_TYPE_STRING) {
                        g_value_set_string(&value, v.c_str());
                        return true;
                    }
                    return gst_value_deserialize(&value, v.c_str());
                } else if constexpr (std::is_same_v<T, bool>) {
                    if (type != G_TYPE_BOOLEAN)
                        return false;
                    g_value_set_boolean(&value, v);
                    return true;
                } else if constexpr (std::is_same_v<T, double>) {
                    if (type == G_TYPE_DOUBLE)
                        g_value_set_double(&value, v);
                    else if (type == G_TYPE_FLOAT)
                        g_value_set_float(&value, static_cast<float>(v));
                    else
                        return false;
                    return true;
                } else {
                    if (G_TYPE_IS_ENUM(type) && v >= INT_MIN && v <= INT_MAX)
                        g_value_set_enum(&value, static_cast<int>(v));
                    else if (G_TYPE_IS_FLAGS(type) && v >= 0 && v <= UINT_MAX)
                        g_value_set_flags(&value, static_cast<guint>(v));
                    else if (type == G_TYPE_UINT && v >= 0 && v <= UINT_MAX)
                        g_value_set_uint(&value, static_cast<guint>(v));
                    else if (type == G_TYPE_INT && v >= INT_MIN && v <= INT_MAX)
                        g_value_set_int(&value, static_cast<int>(v));
                    else if (type == G_TYPE_INT64)
                        g_value_set_int64(&value, v);
                    else if (type == G_TYPE_UINT64 && v >= 0)
                        g_value_set_uint64(&value, static_cast<guint64>(v));
                    else if (type == G_TYPE_BOOLEAN)
                        g_value_set_boolean(&value, v != 0);
                    else
                        return false;
                    return true;
                }
            },
            input.value);
        if (!converted) {
            g_value_unset(&value);
            throw std::invalid_argument("unsupported GStreamer property type: " + name);
        }

        // GObject otherwise clamps some out-of-range values (or merely
        // warns for invalid enums) and leaves a pipeline configured
        // differently from the caller's requested hardware parameters.
        if (g_param_value_validate(property, &value)) {
            g_value_unset(&value);
            throw std::invalid_argument("invalid GStreamer property value: " + name);
        }

        g_object_set_property(G_OBJECT(element), name.c_str(), &value);
        g_value_unset(&value);
    }
}

GstClockTime to_gst(std::optional<utils::Fraction> t) {
    if (!t.has_value())
        return GST_CLOCK_TIME_NONE;
    if (t->numerator() < 0)
        throw std::invalid_argument("negative timestamps are not representable in GstClockTime");
    // MP4 timescales such as 30 fps are not exactly representable as
    // nanoseconds. Only the codec transport clock is rounded; decoder output
    // presentation timestamps are restored to their original rational values.
    const auto scaled = static_cast<__int128_t>(t->numerator()) * 1'000'000'000;
    const auto rounded =
        (scaled + static_cast<__int128_t>(t->denominator()) / 2) / t->denominator();
    if (rounded > std::numeric_limits<std::int64_t>::max())
        throw std::overflow_error("GStreamer timestamp exceeds signed range");
    return static_cast<GstClockTime>(rounded);
}

std::optional<utils::Fraction> from_gst(GstClockTime t) {
    if (!GST_CLOCK_TIME_IS_VALID(t))
        return std::nullopt;
    if (t > INT64_MAX)
        throw std::overflow_error("GStreamer timestamp exceeds signed range");
    return utils::Fraction::nanoseconds(static_cast<std::int64_t>(t));
}

GstVideoFormat gst_pixel_format(mpds::PixelFormat format) {
    switch (format) {
    case mpds::PixelFormat::RGB24:
        return GST_VIDEO_FORMAT_RGB;
    case mpds::PixelFormat::GRAY8:
        return GST_VIDEO_FORMAT_GRAY8;
    case mpds::PixelFormat::YUV420P:
        return GST_VIDEO_FORMAT_I420;
    case mpds::PixelFormat::NV12:
        return GST_VIDEO_FORMAT_NV12;
    }
    throw std::invalid_argument("unsupported image pixel format");
}

const char* gst_pixel_format_name(mpds::PixelFormat format) {
    switch (format) {
    case mpds::PixelFormat::RGB24:
        return "RGB";
    case mpds::PixelFormat::GRAY8:
        return "GRAY8";
    case mpds::PixelFormat::YUV420P:
        return "I420";
    case mpds::PixelFormat::NV12:
        return "NV12";
    }
    throw std::invalid_argument("unsupported image pixel format");
}

mpds::PixelFormat image_pixel_format(GstVideoFormat format) {
    switch (format) {
    case GST_VIDEO_FORMAT_RGB:
        return mpds::PixelFormat::RGB24;
    case GST_VIDEO_FORMAT_GRAY8:
        return mpds::PixelFormat::GRAY8;
    case GST_VIDEO_FORMAT_I420:
        return mpds::PixelFormat::YUV420P;
    case GST_VIDEO_FORMAT_NV12:
        return mpds::PixelFormat::NV12;
    default:
        throw std::runtime_error("unsupported GStreamer image output");
    }
}

// Describe the external CPU Image layout when wrapping its allocation.
GstVideoInfo cpu_video_info(mpds::PixelFormat format, std::uint32_t width,
                            std::uint32_t height, std::size_t row_stride = 0) {
    GstVideoInfo info{};
    if (!gst_video_info_set_format(&info, gst_pixel_format(format), width, height))
        throw std::invalid_argument("invalid GStreamer video dimensions");

    const auto pixels = static_cast<std::size_t>(width) * height;
    const bool planar = format == mpds::PixelFormat::YUV420P || format == mpds::PixelFormat::NV12;
    if (planar && (width % 2 || height % 2))
        throw std::invalid_argument("subsampled GStreamer CPU frames require even dimensions");
    const auto row_bytes = static_cast<std::size_t>(width) *
                           (format == mpds::PixelFormat::RGB24 ? 3u : 1u);
    const auto stride = row_stride ? row_stride : row_bytes;
    if (stride > G_MAXINT)
        throw std::invalid_argument("GStreamer row stride exceeds integer range");
    info.stride[0] = static_cast<gint>(stride);
    if (planar) {
        info.offset[1] = pixels;
        info.stride[1] = format == mpds::PixelFormat::YUV420P ? width / 2 : width;
        if (format == mpds::PixelFormat::YUV420P) {
            info.offset[2] = pixels + pixels / 4;
            info.stride[2] = width / 2;
        }
        info.size = pixels + pixels / 2;
    } else {
        info.size = stride * (height - 1) + row_bytes;
    }
    return info;
}

GstBuffer* wrap_image(const mpds::Image& image) {
    if (auto* native = detail::native_image_sample(image))
        // Copy only the GstBuffer header: timestamp fields must be writable,
        // while the original GstSample keeps ownership of the pixel memory.
        return gst_buffer_copy(gst_sample_get_buffer(native));
    const auto* cpu = dynamic_cast<const mpds::TensorImage*>(&image);
    if (!cpu)
        throw std::invalid_argument("GStreamer encoder requires CPU Image or native GstSample");
    const auto& pixels = cpu->buffer();

    auto info = cpu_video_info(image.pixel_format(), image.width(), image.height(),
                               cpu->row_stride());
    auto* owner = new std::shared_ptr<const void>(pixels.owner());
    auto* buffer = gst_buffer_new_wrapped_full(
        GST_MEMORY_FLAG_READONLY, const_cast<std::uint8_t*>(pixels.data()), pixels.size(), 0,
        info.size, owner, [](gpointer data) {
            delete static_cast<std::shared_ptr<const void>*>(data);
        });
    if (!buffer) {
        delete owner;
        throw std::bad_alloc();
    }
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> pending(buffer, gst_buffer_unref);
    if (!gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE,
                                        GST_VIDEO_INFO_FORMAT(&info), image.width(),
                                        image.height(), GST_VIDEO_INFO_N_PLANES(&info),
                                        info.offset, info.stride))
        throw std::runtime_error("unable to attach native Image layout");
    return pending.release();
}

// Hardware encoders can report an otherwise exact frame-grid DTS one
// nanosecond below its nominal value. Preserve the caller's exact rational
// clock instead of leaking GStreamer's rounded transport nanoseconds into
// MP4, but never quantize arbitrary timestamps beyond a 2 ns tolerance.
utils::Fraction restore_encoder_clock(utils::Fraction observed, utils::Fraction first_input,
                                      std::pair<int, int> framerate) {
    const auto [num, den] = framerate;
    if (num <= 0 || den <= 0)
        return observed;
    try {
        const auto delta = observed - first_input;
        const auto scaled = static_cast<__int128_t>(delta.numerator()) * num;
        const auto divisor = static_cast<__int128_t>(delta.denominator()) * den;
        auto step = scaled / divisor;
        if (scaled < 0 && scaled % divisor != 0)
            --step;
        for (const auto index : {step, step + 1}) {
            const auto ticks = index * den;
            if (ticks < INT64_MIN || ticks > INT64_MAX)
                continue;
            const auto candidate =
                first_input + utils::Fraction(static_cast<std::int64_t>(ticks), num);
            const auto error = observed - candidate;
            if (error >= utils::Fraction::nanoseconds(-2) &&
                error <= utils::Fraction::nanoseconds(2))
                return candidate;
        }
    } catch (const std::overflow_error&) {
        // A large or irregular timestamp is not a frame-grid candidate.
    }
    return observed;
}

std::optional<VideoDecoderConfig> output_config_from_caps(const GstCaps* caps,
                                                          std::string_view codec) {
    if (caps == nullptr || gst_caps_is_empty(caps))
        return std::nullopt;
    if (codec.empty())
        return std::nullopt;
    const auto* structure = gst_caps_get_structure(caps, 0);
    const auto* media = gst_structure_get_name(structure);
    const auto* format = gst_structure_get_string(structure, "stream-format");
    if (encoded_media_type(codec) != media)
        throw std::runtime_error("GStreamer output caps do not match configured codec");
    if (is_codec(codec, "av01.") && format && g_strcmp0(format, "obu-stream") != 0)
        throw std::runtime_error("GStreamer AV1 output is not in OBU stream format");

    // Let GStreamer interpret the negotiated codec configuration. pbutils
    // does not preserve MP4 sample-entry variants, which are identified by
    // the negotiated stream-format field rather than the encoder request.
    std::unique_ptr<gchar, decltype(&g_free)> discovered(
        gst_codec_utils_caps_get_mime_codec(const_cast<GstCaps*>(caps)), &g_free);
    if (!discovered)
        throw std::runtime_error("GStreamer did not negotiate a supported codec identity");
    std::string identity = discovered.get();
    if (codec == "mp4v.6C" && identity == "mjpg")
        identity = "mp4v.6C";
    else if (g_strcmp0(format, "avc3") == 0 && identity.starts_with("avc1"))
        identity.replace(0, 4, "avc3");
    else if (g_strcmp0(format, "hvc1") == 0 && identity.starts_with("hev1"))
        identity.replace(0, 4, "hvc1");
    VideoDecoderConfig description{std::move(identity)};
    int width = 0, height = 0;
    if (gst_structure_get_int(structure, "width", &width) && width > 0)
        description.coded_width = static_cast<std::uint32_t>(width);
    if (gst_structure_get_int(structure, "height", &height) && height > 0)
        description.coded_height = static_cast<std::uint32_t>(height);
    const auto* codec_data = gst_structure_get_value(structure, "codec_data");
    const bool in_band_nal = (is_codec(codec, "avc1.") || is_codec(codec, "avc3.") ||
                              is_codec(codec, "hvc1.") || is_codec(codec, "hev1.")) &&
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
} // namespace

template <bool Encoding> class gstreamer_detail::Backend<Encoding>::Impl {
  public:
    Backend* owner;
    GStreamerPipeline config;
    std::string encoder_codec;
    std::shared_ptr<GstCaps> input_caps;
    static constexpr bool image_output = !Encoding;
    GstElement* pipeline = nullptr;
    GstElement* source = nullptr;
    GstElement* sink = nullptr;
    bool sync_feed = config.input_mode == GStreamerInputMode::Direct;
    GstCaps* sync_caps = nullptr;
    bool sync_segment_needed = true;
    bool sync_stream_started = false;
    bool sync_caps_dirty = true;
    bool finishing = false;
    bool eos = false;
    std::optional<std::string> bus_error;
    std::optional<utils::Fraction> first_input_pts;
    utils::Fraction input_shift;
    std::optional<utils::Fraction> output_threshold;
    std::atomic<GstClockTime> drop_before{GST_CLOCK_TIME_NONE};
    std::optional<utils::Fraction> output_shift;

    struct TimestampMapping {
        utils::Fraction exact;
        std::size_t pending = 0;
    };

    std::unordered_map<GstClockTime, TimestampMapping> timestamp_remap;
    std::mutex key_request_mutex;
    std::unordered_set<GstClockTime> key_requests;
    std::mutex description_mutex;
    std::shared_ptr<GstCaps> negotiated_caps;
    std::optional<VideoDecoderConfig> output_config;

    Impl(Backend* o, GStreamerPipeline c, std::string codec)
        : owner(o), config(std::move(c)), encoder_codec(std::move(codec)) {}

    void update_drop_before() {
        GstClockTime boundary = GST_CLOCK_TIME_NONE;
        if (!Encoding && output_threshold) {
            const auto relative = *output_threshold + input_shift;
            if (relative >= utils::Fraction{}) {
                try {
                    boundary = to_gst(relative);
                } catch (const std::overflow_error&) {
                    // The codec session still enforces the exact rational
                    // threshold when it drains decoded frames.
                }
            }
        }
        drop_before.store(boundary, std::memory_order_relaxed);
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
            // The synchronous bus callback borrows Impl. Detach it before
            // tearing down the graph so no streaming thread can signal a
            // destroyed GStreamer session.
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
        finishing = false;
        eos = false;
        bus_error.reset();
        first_input_pts.reset();
        input_shift = {};
        output_shift.reset();
        timestamp_remap.clear();
        {
            std::lock_guard lock(key_request_mutex);
            key_requests.clear();
        }
        {
            std::lock_guard lock(description_mutex);
            output_config.reset();
            negotiated_caps.reset();
        }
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
                if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR ||
                    GST_MESSAGE_TYPE(message) == GST_MESSAGE_EOS) {
                    static_cast<Impl*>(context)->owner->notify_activity();
                }
                return GST_BUS_PASS;
            },
            this, nullptr);
        gst_object_unref(bus);

        try {
            source = gst_element_factory_make(sync_feed ? "identity" : "appsrc", nullptr);
            sink = gst_element_factory_make("appsink", nullptr);
            if (!source || !sink)
                throw std::runtime_error("GStreamer appsrc/appsink factory unavailable");
            // Keep explicit references after the bin takes ownership. Neither
            // appsrc nor appsink requires a name or lookup by name.
            if (!gst_bin_add(GST_BIN(pipeline), source))
                throw std::runtime_error("GStreamer appsrc insertion failed");
            gst_object_ref(source);
            if (!gst_bin_add(GST_BIN(pipeline), sink))
                throw std::runtime_error("GStreamer appsink insertion failed");
            gst_object_ref(sink);
            if (!sync_feed)
                g_object_set(source, "format", GST_FORMAT_TIME, "is-live", FALSE, "block", FALSE,
                             nullptr);
            g_object_set(sink, "sync", FALSE, nullptr);
            if (sync_feed)
                g_object_set(sink, "async", FALSE, "wait-on-eos", FALSE, nullptr);

            GstElement* previous = source;
            auto insert = [&](GstElement* element) {
                if (!element)
                    throw std::runtime_error("GStreamer element factory unavailable");
                if (!gst_bin_add(GST_BIN(pipeline), element)) {
                    gst_object_unref(element);
                    throw std::runtime_error("GStreamer element insertion failed");
                }
                if (!gst_element_link(previous, element))
                    throw std::runtime_error("GStreamer element link failed");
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
                insert(filter);
            };
            for (const auto& spec : config.elements) {
                auto* element = gst_element_factory_make(spec.factory.c_str(), nullptr);
                if (!element)
                    throw std::runtime_error("GStreamer factory unavailable: " + spec.factory);
                if (!Encoding && sync_feed && spec.factory == "videoconvert") {
                    // Decode pre-roll for reference frames, but don't convert
                    // pixels that the caller's output threshold will discard.
                    auto* pad = gst_element_get_static_pad(element, "sink");
                    if (!pad) {
                        gst_object_unref(element);
                        throw std::runtime_error("GStreamer converter has no sink pad");
                    }
                    const auto probe = gst_pad_add_probe(
                        pad, GST_PAD_PROBE_TYPE_BUFFER,
                        [](GstPad*, GstPadProbeInfo* info, gpointer data) -> GstPadProbeReturn {
                            auto* self = static_cast<Impl*>(data);
                            const auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
                            const auto boundary =
                                self->drop_before.load(std::memory_order_relaxed);
                            return GST_CLOCK_TIME_IS_VALID(boundary) &&
                                           GST_BUFFER_PTS_IS_VALID(buffer) &&
                                           GST_BUFFER_PTS(buffer) < boundary
                                       ? GST_PAD_PROBE_DROP : GST_PAD_PROBE_OK;
                        }, this, nullptr);
                    gst_object_unref(pad);
                    if (!probe) {
                        gst_object_unref(element);
                        throw std::runtime_error("GStreamer decoder output probe failed");
                    }
                }
                try {
                    configure_element(element, spec);
                } catch (...) {
                    gst_object_unref(element);
                    throw;
                }
                insert(element);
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
            if (!gst_element_link(previous, sink))
                throw std::runtime_error("GStreamer appsink link failed");
            input_caps = std::shared_ptr<GstCaps>(build_caps(config.input_caps), gst_caps_unref);
            auto* caps = input_caps.get();
            if (sync_feed)
                sync_caps = gst_caps_ref(caps);
            else
                gst_app_src_set_caps(GST_APP_SRC(source), caps);
            if (std::strcmp(gst_structure_get_name(gst_caps_get_structure(caps, 0)),
                            "video/x-raw") == 0) {
                // Upstream force-key-unit events overtake queued appsrc input.
                // Deliver the request as a downstream event immediately before
                // the target buffer in the *same streaming thread*.
                auto* pad = gst_element_get_static_pad(source, "src");
                gst_pad_add_probe(
                    pad, GST_PAD_PROBE_TYPE_BUFFER,
                    [](GstPad* src, GstPadProbeInfo* info, gpointer data) {
                        auto* self = static_cast<Impl*>(data);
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
                static_cast<Impl*>(data)->owner->notify_activity();
                return GST_FLOW_OK;
            };
            callbacks.eos = [](GstAppSink*, gpointer data) {
                static_cast<Impl*>(data)->owner->notify_activity();
            };
            gst_app_sink_set_callbacks(GST_APP_SINK(sink), &callbacks, this, nullptr);
            if (config.cuda_context) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
                auto* context = gst_context_new_cuda_context(config.cuda_context->handle);
                gst_element_set_context(pipeline, context);
                gst_context_unref(context);
#else
                throw std::runtime_error("GStreamer CUDA context support not built");
#endif
            }
            if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE)
                throw std::runtime_error("GStreamer state change failed");
        } catch (...) {
            close();
            throw;
        }
    }
};

template <bool Encoding>
gstreamer_detail::Backend<Encoding>::Backend(GStreamerPipeline config, std::string encoder_codec)
    : impl_(std::make_unique<Impl>(this, std::move(config), std::move(encoder_codec))) {
    initialize();
    impl_->start();
}

template <bool Encoding> gstreamer_detail::Backend<Encoding>::~Backend() {
    impl_->close();
}

template <bool Encoding> void gstreamer_detail::Backend<Encoding>::submit(Input input) {
    impl_->check_bus();
    if (impl_->finishing)
        throw std::logic_error("submit after finish");

    const mpds::Image* image = nullptr;
    const Bytes* bytes = nullptr;
    utils::Fraction timestamp;
    std::optional<utils::Fraction> decode_timestamp, duration;
    bool keyframe;
    if constexpr (Encoding) {
        image = input.frame.image.get();
        timestamp = input.frame.timestamp;
        duration = input.frame.duration;
        keyframe = input.options.key_frame;
        if (!image || image->width() == 0 || image->height() == 0)
            throw std::invalid_argument("invalid raw video frame");
        // Validate the image's pixel layout. GStreamer handles the memory
        // domain from the native sample caps when it receives the sample.
        const char* expected_format = gst_pixel_format_name(image->pixel_format());
        auto* caps = impl_->input_caps.get();
        if (auto* native = detail::native_image_sample(*image)) {
            auto* source_caps = gst_sample_get_caps(native);
            if (!source_caps || !gst_caps_is_fixed(source_caps))
                throw std::invalid_argument("native Image requires fixed raw-video caps");
            GstVideoInfo source_info{};
            if (!gst_video_info_from_caps(&source_info, source_caps) ||
                GST_VIDEO_INFO_FORMAT(&source_info) != gst_pixel_format(image->pixel_format()) ||
                GST_VIDEO_INFO_WIDTH(&source_info) != image->width() ||
                GST_VIDEO_INFO_HEIGHT(&source_info) != image->height())
                throw std::invalid_argument("native Image metadata conflicts with sample caps");
        }
        const auto* structure = gst_caps_get_structure(caps, 0);
        const auto* declared_format = gst_structure_get_string(structure, "format");
        if (!declared_format)
            throw std::invalid_argument("Image input requires an explicit raw-video format");
        if (std::strcmp(declared_format, expected_format) != 0)
            throw std::invalid_argument("Image format does not match raw-video caps");
        int width = 0, height = 0;
        if ((gst_structure_get_int(structure, "width", &width) &&
             (width <= 0 || image->width() != static_cast<std::uint32_t>(width))) ||
            (gst_structure_get_int(structure, "height", &height) &&
             (height <= 0 || image->height() != static_cast<std::uint32_t>(height))))
            throw std::invalid_argument("Image dimensions do not match raw-video caps");
    } else {
        bytes = &input.data;
        timestamp = input.timestamp;
        decode_timestamp = input.decode_timestamp;
        duration = input.duration;
        keyframe = input.type == PacketType::Key;
    }

    auto shift = impl_->input_shift;
    if (!impl_->first_input_pts) {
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
    const auto [it, inserted] = impl_->timestamp_remap.try_emplace(
        pts, typename Impl::TimestampMapping{timestamp + shift, 0});
    if (!inserted && it->second.exact != timestamp + shift)
        throw std::invalid_argument("distinct presentation times collide on GstClockTime");
    ++it->second.pending;
    auto* buffer =
        image ? wrap_image(*image) : gst_buffer_new_allocate(nullptr, bytes->size(), nullptr);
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
    const bool first_input = !impl_->first_input_pts;
    if (first_input) {
        impl_->first_input_pts = timestamp;
        impl_->input_shift = shift;
        impl_->update_drop_before();
    }
    if constexpr (Encoding) {
        if (keyframe && !first_input) {
            std::lock_guard lock(impl_->key_request_mutex);
            impl_->key_requests.insert(pts);
        }
    }
    GstFlowReturn status;
    std::shared_ptr<GstCaps> frame_caps;
    if constexpr (Encoding) {
        if (auto* native = detail::native_image_sample(*image))
            frame_caps.reset(gst_caps_ref(gst_sample_get_caps(native)), gst_caps_unref);
        else
            frame_caps = impl_->input_caps;
    }
    if (impl_->sync_feed) {
        GstPad* pad = gst_element_get_static_pad(impl_->source, "src");
        try {
            if constexpr (Encoding) {
                if (!gst_caps_is_equal(impl_->sync_caps, frame_caps.get())) {
                    gst_caps_unref(impl_->sync_caps);
                    impl_->sync_caps = gst_caps_ref(frame_caps.get());
                    impl_->sync_caps_dirty = true;
                }
            }
            impl_->send_direct_events(pad);
        } catch (...) {
            gst_object_unref(pad);
            throw;
        }
        status = gst_pad_push(pad, pending.release());
        gst_object_unref(pad);
    } else if constexpr (Encoding) {
        // GStreamer owns memory-domain renegotiation. The source sample
        // carries the actual caps; no separate MPDS memory-mode setting.
        auto* sample = gst_sample_new(pending.get(), frame_caps.get(), nullptr, nullptr);
        if (!sample)
            throw std::bad_alloc();
        status = gst_app_src_push_sample(GST_APP_SRC(impl_->source), sample);
        gst_sample_unref(sample);
    } else {
        status = gst_app_src_push_buffer(GST_APP_SRC(impl_->source), pending.release());
    }
    if (status != GST_FLOW_OK)
        throw std::runtime_error(std::string("GStreamer push failed: ") +
                                 gst_flow_get_name(status));
}

template <bool Encoding>
std::optional<typename gstreamer_detail::Backend<Encoding>::Output>
gstreamer_detail::Backend<Encoding>::drain() {
    return drain_filtered(std::nullopt);
}

template <bool Encoding>
std::optional<typename gstreamer_detail::Backend<Encoding>::Output>
gstreamer_detail::Backend<Encoding>::drain_at_or_after(utils::Fraction min_pts) {
    return drain_filtered(min_pts);
}

template <bool Encoding>
std::optional<typename gstreamer_detail::Backend<Encoding>::Output>
gstreamer_detail::Backend<Encoding>::drain_filtered(std::optional<utils::Fraction> min_pts) {
    impl_->check_bus();
    while (true) {
        // Avoid blocking the serial codec dispatcher on GStreamer output.
        auto* pulled = gst_app_sink_try_pull_sample(GST_APP_SINK(impl_->sink), 0);
        if (!pulled) {
            impl_->check_bus();
            return std::nullopt;
        }
        std::unique_ptr<GstSample, decltype(&gst_sample_unref)> sample(pulled, &gst_sample_unref);
        if constexpr (Encoding) {
            auto* caps = gst_sample_get_caps(sample.get());
            if (!caps)
                throw std::runtime_error("GStreamer encoded sample has no negotiated caps");
            std::lock_guard lock(impl_->description_mutex);
            if (!impl_->negotiated_caps || !gst_caps_is_equal(impl_->negotiated_caps.get(), caps)) {
                impl_->output_config = output_config_from_caps(caps, impl_->encoder_codec);
                impl_->negotiated_caps = std::shared_ptr<GstCaps>(gst_caps_ref(caps), gst_caps_unref);
            }
        }
        auto* buffer = gst_sample_get_buffer(sample.get());
        auto pts = from_gst(GST_BUFFER_PTS(buffer));
        if (!pts)
            throw std::runtime_error("GStreamer output has no presentation timestamp");
        auto dts = from_gst(GST_BUFFER_DTS(buffer));
        auto duration = from_gst(GST_BUFFER_DURATION(buffer));
        if (!impl_->output_shift) {
            // Encoder clocks may be shifted to accommodate reordered DTS.
            impl_->output_shift = Encoding ? *pts - *impl_->first_input_pts : impl_->input_shift;
        }
        *pts = *pts - *impl_->output_shift;
        // Encoders can shift the transport PTS by hours to make room for
        // reordered DTS. Match after undoing that shift, not by raw GstClockTime.
        const auto transport_pts =
            Encoding ? to_gst(*pts + impl_->input_shift) : GST_BUFFER_PTS(buffer);
        const auto it = impl_->timestamp_remap.find(transport_pts);
        if (it != impl_->timestamp_remap.end()) {
            *pts = it->second.exact - (Encoding ? impl_->input_shift : *impl_->output_shift);
            if (--it->second.pending == 0)
                impl_->timestamp_remap.erase(it);
        }
        if (dts)
            *dts = *dts - *impl_->output_shift;
        if constexpr (Encoding) {
            int numerator = 0, denominator = 0;
            if (impl_->first_input_pts &&
                gst_structure_get_fraction(gst_caps_get_structure(impl_->input_caps.get(), 0),
                                           "framerate", &numerator, &denominator)) {
                const auto frame_rate = std::pair{numerator, denominator};
                *pts = restore_encoder_clock(*pts, *impl_->first_input_pts, frame_rate);
                if (dts)
                    *dts = restore_encoder_clock(*dts, *impl_->first_input_pts, frame_rate);
            }
        }
        // Discard preroll before materializing any pixel payload.
        if (min_pts && *pts < *min_pts)
            continue;
        if constexpr (!Encoding) {
            auto* caps = gst_sample_get_caps(sample.get());
            GstVideoInfo info{};
            if (!caps || !gst_video_info_from_caps(&info, caps))
                throw std::runtime_error("decoded GStreamer frame has invalid video caps");
            auto retained =
                std::shared_ptr<GstSample>(gst_sample_ref(sample.get()), &gst_sample_unref);
            const auto format = GST_VIDEO_INFO_FORMAT(&info);
            return VideoFrame{
                std::make_shared<GStreamerImage>(std::move(retained), info,
                                                 image_pixel_format(format)),
                *pts, duration};
        } else {
            GstMapInfo map{};
            if (!gst_buffer_map(buffer, &map, GST_MAP_READ))
                throw std::runtime_error("GStreamer map failed");
            auto unmap = [&map](GstBuffer* b) { gst_buffer_unmap(b, &map); };
            std::unique_ptr<GstBuffer, decltype(unmap)> mapped(buffer, unmap);
            return Packet{Bytes(map.data, map.data + map.size), *pts, duration,
                          GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_DELTA_UNIT)
                              ? PacketType::Delta
                              : PacketType::Key,
                          dts};
        }
    }
}

template <bool Encoding>

void gstreamer_detail::Backend<Encoding>::finish() {
    impl_->check_bus();
    if (!impl_->finishing) {
        if (impl_->sync_feed) {
            auto* pad = gst_element_get_static_pad(impl_->source, "src");
            bool ok = false;
            try {
                impl_->send_direct_events(pad);
                ok = gst_pad_push_event(pad, gst_event_new_eos());
            } catch (...) {
                gst_object_unref(pad);
                throw;
            }
            gst_object_unref(pad);
            if (!ok)
                throw std::runtime_error("GStreamer synchronous EOS failed");
        } else if (gst_app_src_end_of_stream(GST_APP_SRC(impl_->source)) != GST_FLOW_OK) {
            throw std::runtime_error("GStreamer EOS failed");
        }
        impl_->finishing = true;
    }
}

template <bool Encoding>

bool gstreamer_detail::Backend<Encoding>::drained() const {
    impl_->check_bus();
    return impl_->finishing && gst_app_sink_is_eos(GST_APP_SINK(impl_->sink));
}

template <bool Encoding>

bool gstreamer_detail::Backend<Encoding>::rewind() {
    if (!impl_->image_output || impl_->bus_error)
        return false;
    impl_->check_bus();
    auto* pad = gst_element_get_static_pad(impl_->source, "src");
    if (!pad)
        throw std::runtime_error("GStreamer decoder source pad unavailable");
    // For appsrc, the flush must enter through the element: it resets the
    // source's EOS latch as well as flushing downstream decoder state.
    // Pushing only on its src pad leaves push_buffer() returning GST_FLOW_EOS.
    const bool started = impl_->sync_feed
                             ? gst_pad_push_event(pad, gst_event_new_flush_start())
                             : gst_element_send_event(impl_->source, gst_event_new_flush_start());
    const bool stopped =
        started &&
        (impl_->sync_feed ? gst_pad_push_event(pad, gst_event_new_flush_stop(TRUE))
                          : gst_element_send_event(impl_->source, gst_event_new_flush_stop(TRUE)));
    gst_object_unref(pad);
    if (!stopped)
        throw std::runtime_error("GStreamer decoder flush failed");

    // Clear the decoder DPB and queued samples without destroying the graph.
    // Direct mode must send a fresh segment; appsrc handles this itself.
    impl_->sync_segment_needed = true;
    impl_->finishing = false;
    impl_->eos = false;
    impl_->first_input_pts.reset();
    impl_->input_shift = {};
    impl_->output_shift.reset();
    impl_->timestamp_remap.clear();
    {
        std::lock_guard lock(impl_->key_request_mutex);
        impl_->key_requests.clear();
    }
    return true;
}

template <bool Encoding>

std::optional<VideoDecoderConfig> gstreamer_detail::Backend<Encoding>::output_config() const {
    std::lock_guard lock(impl_->description_mutex);
    return impl_->output_config;
}

template <bool Encoding>

void gstreamer_detail::Backend<Encoding>::configure_input(const VideoDecoderConfig& source) {
    auto* caps = gst_caps_copy(impl_->input_caps.get());
    const auto* structure = gst_caps_get_structure(caps, 0);
    const auto* media = gst_structure_get_name(structure);
    const auto* format = gst_structure_get_string(structure, "stream-format");
    bool compatible = encoded_media_type(source.codec_id) == media;
    if (compatible && (is_codec(source.codec_id, "avc1.") || is_codec(source.codec_id, "avc3."))) {
        const bool byte_stream = g_strcmp0(format, "byte-stream") == 0;
        const auto* expected = is_codec(source.codec_id, "avc3.") ? "avc3" : "avc";
        compatible = source.codec_privdata.empty()
                         ? byte_stream
                         : (!byte_stream && (!format || g_strcmp0(format, expected) == 0));
    } else if (compatible &&
               (is_codec(source.codec_id, "hvc1.") || is_codec(source.codec_id, "hev1."))) {
        const bool byte_stream = g_strcmp0(format, "byte-stream") == 0;
        const auto* expected = is_codec(source.codec_id, "hev1.") ? "hev1" : "hvc1";
        compatible = source.codec_privdata.empty()
                         ? byte_stream
                         : (!byte_stream && (!format || g_strcmp0(format, expected) == 0));
    } else if (compatible && is_codec(source.codec_id, "av01.")) {
        compatible = format && g_strcmp0(format, "obu-stream") == 0;
    }
    if (!compatible) {
        gst_caps_unref(caps);
        throw std::invalid_argument("GStreamer input codec mismatch");
    }
    if (!source.codec_privdata.empty() &&
        (is_codec(source.codec_id, "avc1.") || is_codec(source.codec_id, "avc3.") ||
         is_codec(source.codec_id, "hvc1.") || is_codec(source.codec_id, "hev1.") ||
         is_codec(source.codec_id, "av01."))) {
        auto* bytes = gst_buffer_new_allocate(nullptr, source.codec_privdata.size(), nullptr);
        if (bytes == nullptr) {
            gst_caps_unref(caps);
            throw std::bad_alloc();
        }
        gst_buffer_fill(bytes, 0, source.codec_privdata.data(), source.codec_privdata.size());
        gst_caps_set_simple(caps, "codec_data", GST_TYPE_BUFFER, bytes, nullptr);
        gst_buffer_unref(bytes);
    }
    if (impl_->sync_feed) {
        if (!impl_->sync_caps || !gst_caps_is_equal(impl_->sync_caps, caps)) {
            if (impl_->sync_caps)
                gst_caps_unref(impl_->sync_caps);
            impl_->sync_caps = gst_caps_ref(caps);
            impl_->sync_caps_dirty = true;
        }
    } else {
        gst_app_src_set_caps(GST_APP_SRC(impl_->source), caps);
    }
    gst_caps_unref(caps);
}

template <bool Encoding>
void gstreamer_detail::Backend<Encoding>::set_output_timestamp_threshold(
    std::optional<utils::Fraction> timestamp) {
    if constexpr (!Encoding) {
        impl_->output_threshold = std::move(timestamp);
        impl_->update_drop_before();
    }
}

// Session methods live in this translation unit, while the command scheduler
// consumes the concrete types from session.cpp.
template class gstreamer_detail::Backend<false>;
template class gstreamer_detail::Backend<true>;

namespace detail {
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init) {
    if (pipeline.input_caps.media_type == "video/x-raw")
        throw std::invalid_argument("decoder pipeline requires encoded video input");
    return gstreamer_detail::make_decoder(
        std::move(init),
        [pipeline = std::move(pipeline)](const VideoDecoderConfig&, PixelFormat mode) {
            auto configured = pipeline;
            configured.elements.push_back({"videoconvert"});
            configured.output_caps =
                GStreamerCaps{"video/x-raw", {{"format", gst_pixel_format_name(mode)}}};
            return std::make_unique<gstreamer_detail::Backend<false>>(std::move(configured));
        });
}

std::unique_ptr<VideoEncoder> make_gstreamer_encoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init) {
    if (pipeline.input_caps.media_type != "video/x-raw")
        throw std::invalid_argument("encoder pipeline requires raw video input");
    return gstreamer_detail::make_encoder(std::move(init), [pipeline = std::move(pipeline)](
                                                               const VideoEncoderConfig& config) {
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
        auto configured = pipeline;
        if (config.codec_id.starts_with("avc1.") || config.codec_id.starts_with("avc3.")) {
            if (codec.size() != 11)
                throw std::invalid_argument("invalid AVC codec string");
            const auto profile = codec.substr(5, 2);
            const char* name = profile == "42"                        ? "baseline"
                               : (profile == "4d" || profile == "4D") ? "main"
                               : profile == "64"                      ? "high"
                                                                      : nullptr;
            if (!name)
                throw std::invalid_argument("unsupported AVC encoding profile");
            if (!configured.output_caps) {
                configured.output_caps = GStreamerCaps{};
                configured.output_caps->media_type = "video/x-h264";
            }
            if (configured.output_caps->media_type != "video/x-h264")
                throw std::invalid_argument("encoder output caps conflict with requested codec");
            bool found = false;
            for (const auto& [key, value] : configured.output_caps->strings) {
                if (key == "profile") {
                    if (value != name)
                        throw std::invalid_argument("encoder profile conflicts with configuration");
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
            throw std::invalid_argument("GStreamer frame dimensions exceed caps limits");
        if (config.framerate) {
            int numerator = 0, denominator = 0;
            gst_util_double_to_fraction(*config.framerate, &numerator, &denominator);
            if (numerator <= 0 || denominator <= 0)
                throw std::invalid_argument("GStreamer framerate is not representable");
            caps.framerate = {numerator, denominator};
        }
        return std::make_unique<gstreamer_detail::Backend<true>>(std::move(configured), codec);
    });
}
} // namespace detail

static std::string gstreamer_encoder_codec(std::string_view plugin) {
    initialize();
    auto* factory = gst_element_factory_find(std::string(plugin).c_str());
    if (!factory)
        throw std::invalid_argument("GStreamer encoder element not found: " + std::string(plugin));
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
bool plugin_available(std::string_view plugin) {
    initialize();
    auto* factory = gst_element_factory_find(std::string(plugin).c_str());
    if (!factory)
        return false;
    gst_object_unref(factory);
    return true;
}

template <typename Options> void validate_cuda_context(const Options& options) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
    if (options.device && options.cuda_context &&
        (options.device->type != DeviceType::CUDA ||
         options.device->index < 0 ||
         static_cast<unsigned>(options.device->index) != options.cuda_context->device_id))
        throw std::invalid_argument("selected device conflicts with shared CUDA context");
#else
    (void)options;
#endif
}

std::string hardware_plugin(std::string_view media, bool encoder) {
    std::vector<std::string_view> candidates;
    if (media == "video/x-h264")
        candidates = encoder ? std::vector<std::string_view>{"nvh264enc", "nvv4l2h264enc"}
                             : std::vector<std::string_view>{"nvh264dec", "nvv4l2decoder"};
    else if (media == "video/x-h265")
        candidates = encoder ? std::vector<std::string_view>{"nvh265enc", "nvv4l2h265enc"}
                             : std::vector<std::string_view>{"nvh265dec", "nvv4l2decoder"};
    else if (!encoder && media == "video/x-av1")
        candidates = {"nvav1dec", "nvv4l2decoder"};

    for (const auto plugin : candidates)
        if (plugin_available(plugin))
            return std::string(plugin);
    throw std::runtime_error(std::string("no NVIDIA hardware ") +
                             (encoder ? "encoder" : "decoder") + " available for media: " +
                             std::string(media));
}

std::string default_encoder(std::string_view media, std::optional<Device> device) {
    if (device && device->type == DeviceType::CUDA)
        return hardware_plugin(media, true);
    if (media == "video/x-h264")
        return "x264enc";
    if (media == "video/x-h265")
        return "x265enc";
    if (media == "video/x-av1")
        return "av1enc";
    if (media == "image/jpeg")
        return "jpegenc";
    throw std::invalid_argument("unsupported GStreamer encoder media: " + std::string(media));
}

std::string default_decoder(std::string_view media, std::optional<Device> device) {
    if (device && device->type == DeviceType::CUDA)
        return hardware_plugin(media, false);
    if (media == "video/x-h264")
        return "avdec_h264";
    if (media == "video/x-h265")
        return "avdec_h265";
    if (media == "video/x-av1")
        return "avdec_av1";
    if (media == "image/jpeg")
        return "jpegdec";
    throw std::invalid_argument("unsupported GStreamer decoder media: " + std::string(media));
}

void append_property(GStreamerProperties& properties, std::string key, int value) {
    for (const auto& [name, _] : properties)
        if (name == key)
            throw std::invalid_argument("conflicting GStreamer property: " + key);
    properties.emplace_back(std::move(key), value);
}

std::string select_device_plugin(std::string plugin, std::optional<Device> device) {
    if (!device)
        return plugin;
    if (device->index < 0)
        throw std::invalid_argument("device index must be nonnegative");
    if (device->type == DeviceType::CPU) {
        if (device->index != 0 || plugin.starts_with("nv"))
            throw std::invalid_argument("CPU device requires a software codec");
        return plugin;
    }
    if (device->type != DeviceType::CUDA)
        throw std::invalid_argument("GStreamer codec does not support this device type");
    if (plugin.starts_with("nvv4l2"))
        return plugin;

    // nvcodec registers an encoder/decoder factory per CUDA device. Its
    // cuda-device-id property is read-only: never attempt to set it.
    const auto name = std::string_view(plugin);
    for (const auto family : {"nvh264", "nvh265", "nvav1"}) {
        const auto prefix = std::string_view(family);
        for (const auto suffix : {"enc", "dec"}) {
            const auto base = std::string(prefix) + suffix;
            const auto selected = std::string(prefix) + "device" +
                                  std::to_string(device->index) + suffix;
            if (device->index > 0 && name == selected)
                return plugin;
            if (name != base)
                continue;
            if (device->index == 0)
                return plugin;
            if (!plugin_available(selected))
                throw std::invalid_argument("GStreamer CUDA device factory unavailable: " +
                                            selected);
            return selected;
        }
    }
    throw std::invalid_argument("selected GStreamer codec cannot target the requested CUDA device");
}

void apply_device(GStreamerProperties& properties, std::string_view plugin,
                  std::optional<Device> device) {
    if (device && device->type == DeviceType::CUDA && plugin.starts_with("nvv4l2"))
        append_property(properties, "gpu-id", device->index);
}

GStreamerPipeline encoder_pipeline(const VideoEncoderConfig& config,
                                   const GStreamerEncoderOptions& options,
                                   const std::string& requested_plugin) {
    validate_cuda_context(options);
    const auto media = encoded_media_type(config.codec_id);
    const auto plugin = select_device_plugin(
        requested_plugin.empty() ? default_encoder(media, options.device)
                                 : requested_plugin,
        options.device);
    if (config.width > INT_MAX || config.height > INT_MAX)
        throw std::invalid_argument("GStreamer frame dimensions exceed caps limits");
    const auto* format = gst_pixel_format_name(config.input_pixel_format);
    GStreamerCaps raw{
        "video/x-raw",
        {{"format", format}},
        {{"width", static_cast<int>(config.width)}, {"height", static_cast<int>(config.height)}}};
    // GStreamer raw-video caps require a framerate field. 0/1 denotes VFR,
    // without inventing a nominal rate when the caller omitted it.
    raw.framerate = {0, 1};
    if (config.framerate) {
        int numerator = 0, denominator = 0;
        gst_util_double_to_fraction(*config.framerate, &numerator, &denominator);
        if (numerator <= 0 || denominator <= 0)
            throw std::invalid_argument("GStreamer framerate is not representable");
        raw.framerate = {numerator, denominator};
    }
    GStreamerPipeline pipeline{std::move(raw), {}, {}, {}, options.cuda_context};
    auto properties = options.properties;
    apply_device(properties, plugin, options.device);
    if (!options.pixel_format.empty() && options.pixel_format != "I420" &&
        options.pixel_format != "NV12")
        throw std::invalid_argument("unsupported GStreamer encoder pixel format");
    const bool v4l2 = plugin == "nvv4l2h264enc" || plugin == "nvv4l2h265enc";
    const bool native_nv12 = v4l2 || plugin.starts_with("nvh");
    if (native_nv12 && !options.pixel_format.empty() && options.pixel_format != "NV12")
        throw std::invalid_argument("selected hardware encoder requires NV12 input");
    if (config.bitrate) {
        // Most GStreamer software/NVENC encoders accept kbit/s; V4L2 uses bit/s.
        if (!v4l2 && plugin != "x264enc" && plugin != "x265enc" &&
            !plugin.starts_with("nvh264") && !plugin.starts_with("nvh265"))
            throw std::invalid_argument("bitrate mapping is unsupported for plugin: " + plugin);
        const auto value = v4l2 ? *config.bitrate : (*config.bitrate + 999) / 1000;
        if (value > INT_MAX)
            throw std::invalid_argument("GStreamer bitrate exceeds plugin integer range");
        append_property(properties, "bitrate", static_cast<int>(value));
    }
    const auto* selected_format = native_nv12                    ? "NV12"
                                  : options.pixel_format.empty() ? "I420"
                                                                 : options.pixel_format.c_str();
    if (plugin.starts_with("nvh")) {
        // cudaupload accepts both system-memory and CUDA-backed frames.
        // cudaconvert handles format negotiation in CUDA memory, allowing
        // the same encoder to consume CPU RGB/Gray and native CUDA RGB/NV12.
        if (config.input_pixel_format == PixelFormat::GRAY8)
            pipeline.elements.push_back(
                {"videoconvert", {},
                 GStreamerCaps{"video/x-raw", {{"format", "RGB"}}}});
        GStreamerProperties cuda_properties;
        if (options.device && options.device->type == DeviceType::CUDA)
            cuda_properties.emplace_back("cuda-device-id", options.device->index);
        pipeline.elements.push_back({"cudaupload", cuda_properties});
        pipeline.elements.push_back(
            {"cudaconvert", std::move(cuda_properties),
             GStreamerCaps{"video/x-raw", {{"format", selected_format}}, {}, {},
                           "memory:CUDAMemory"}});
    } else if (v4l2 && config.input_pixel_format == PixelFormat::RGB24) {
        // Let GStreamer choose the format shared by the CPU converter and the
        // hardware uploader instead of converting RGB to NV12 on the CPU.
        pipeline.elements.push_back({"videoconvert"});
    } else if (std::strcmp(format, selected_format) != 0)
        pipeline.elements.push_back(
            {"videoconvert", {}, GStreamerCaps{"video/x-raw", {{"format", selected_format}}}});
    if (v4l2)
        pipeline.elements.push_back(
            {"nvvidconv",
             {},
             GStreamerCaps{"video/x-raw", {{"format", "NV12"}}, {}, {}, "memory:NVMM"}});
    pipeline.elements.push_back({plugin, std::move(properties)});
    if (media == "video/x-h264")
        pipeline.elements.push_back({"h264parse"});
    else if (media == "video/x-h265")
        pipeline.elements.push_back({"h265parse"});
    else if (media == "video/x-av1")
        pipeline.elements.push_back({"av1parse"});
    GStreamerCaps output{media};
    if (media == "video/x-h264") {
        output.strings = {{"stream-format", config.codec_id.starts_with("avc3.") ? "avc3" : "avc"},
                          {"alignment", "au"}};
    } else if (media == "video/x-h265")
        output.strings = {{"stream-format", config.codec_id.starts_with("hev1.") ? "hev1" : "hvc1"},
                          {"alignment", "au"}};
    else if (media == "video/x-av1")
        output.strings = {{"stream-format", "obu-stream"}};
    pipeline.output_caps = std::move(output);
    return pipeline;
}

GStreamerPipeline decoder_pipeline(const VideoDecoderConfig& config,
                                   const GStreamerDecoderOptions& options,
                                   const std::string& requested_plugin, PixelFormat mode) {
    validate_cuda_context(options);
    const auto media = encoded_media_type(config.codec_id);
    const auto plugin = select_device_plugin(
        requested_plugin.empty() ? default_decoder(media, options.device)
                                 : requested_plugin,
        options.device);
    GStreamerCaps input{media};
    if (media == "video/x-h264")
        input.strings = {{"stream-format", config.codec_privdata.empty()          ? "byte-stream"
                                           : config.codec_id.starts_with("avc3.") ? "avc3"
                                                                                  : "avc"},
                         {"alignment", "au"}};
    else if (media == "video/x-h265")
        input.strings = {{"stream-format", config.codec_privdata.empty()          ? "byte-stream"
                                           : config.codec_id.starts_with("hev1.") ? "hev1"
                                                                                  : "hvc1"},
                         {"alignment", "au"}};
    else if (media == "video/x-av1")
        input.strings = {{"stream-format", "obu-stream"}};
    GStreamerPipeline pipeline{
        std::move(input),
        {},
        GStreamerCaps{"video/x-raw", {{"format", gst_pixel_format_name(mode)}}},
        options.direct_input ? GStreamerInputMode::Direct : GStreamerInputMode::Queued,
        options.cuda_context};
    auto properties = options.properties;
    apply_device(properties, plugin, options.device);
    if (plugin == "nvv4l2decoder") {
        pipeline.elements.push_back({plugin, std::move(properties)});
        pipeline.elements.push_back(
            {"nvvidconv", {}, GStreamerCaps{"video/x-raw", {{"format", "I420"}}}});
    } else if (plugin.starts_with("nvh")) {
        // NVDEC requires parsed access units and stream metadata. Unlike
        // avdec, it does not accept bare MP4 codec_data caps from appsrc.
        if (media == "video/x-h264")
            pipeline.elements.push_back({"h264parse"});
        else if (media == "video/x-h265")
            pipeline.elements.push_back({"h265parse"});
        pipeline.elements.push_back({plugin, std::move(properties)});
        pipeline.elements.push_back({"cudadownload"});
    } else {
        pipeline.elements.push_back({plugin, std::move(properties)});
    }
    pipeline.elements.push_back({"videoconvert"});
    return pipeline;
}
} // namespace

std::unique_ptr<VideoEncoder> make_gstreamer_encoder(std::string_view plugin,
                                                     GStreamerEncoderOptions options,
                                                     utils::Schedule schedule) {
    if (!schedule)
        throw std::invalid_argument("GStreamer encoder requires a schedule");
    return gstreamer_detail::make_encoder(
        std::move(schedule), [options = std::move(options),
                              plugin = std::string(plugin)](const VideoEncoderConfig& config) {
            auto negotiated = config;
            if (negotiated.codec_id.empty())
                negotiated.codec_id =
                    plugin.empty() ? "avc1" : gstreamer_encoder_codec(plugin);
            auto pipeline = encoder_pipeline(negotiated, options, plugin);
            return std::make_unique<gstreamer_detail::Backend<true>>(std::move(pipeline),
                                                                     negotiated.codec_id);
        });
}

std::unique_ptr<VideoDecoder> make_gstreamer_decoder(std::string_view plugin,
                                                     GStreamerDecoderOptions options,
                                                     utils::Schedule schedule) {
    if (!schedule)
        throw std::invalid_argument("GStreamer decoder requires a schedule");
    return gstreamer_detail::make_decoder(
        std::move(schedule), [options = std::move(options), plugin = std::string(plugin)](
                                 const VideoDecoderConfig& config, PixelFormat mode) {
            return std::make_unique<gstreamer_detail::Backend<false>>(
                decoder_pipeline(config, options, plugin, mode));
        });
}

std::shared_ptr<GStreamerCudaContext> make_gstreamer_cuda_context(unsigned int device_id) {
#ifdef MPDS_HAS_GSTREAMER_CUDA
    initialize();
    if (!gst_cuda_load_library())
        throw std::runtime_error("GStreamer CUDA driver initialization failed");
    return std::make_shared<GStreamerCudaContext>(device_id);
#else
    (void)device_id;
    throw std::runtime_error("GStreamer CUDA context support not built");
#endif
}

} // namespace mpds::av
