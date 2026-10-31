#include "backend.hpp"
#include "pipeline.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/gstreamer.hpp"
#include "mpds/codecs/utils.hpp"
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#ifdef MPDS_HAS_GSTREAMER_CUDA
#include <gst/cuda/gstcudacontext.h>
#include <gst/cuda/gstcudaloader.h>
#include <gst/cuda/gstcudautils.h>
#endif
#include <climits>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace mpds::av {
using detail::GStreamerCaps;
using detail::GStreamerElement;
using detail::GStreamerInputMode;
using detail::GStreamerPipeline;
#ifdef MPDS_HAS_GSTREAMER_CUDA
struct GStreamerCudaContext {
    explicit GStreamerCudaContext(unsigned int device_id)
        : handle(gst_cuda_context_new(device_id)) {
        if (!handle)
            throw std::runtime_error("GStreamer CUDA context creation failed");
    }

    ~GStreamerCudaContext() {
        gst_object_unref(handle);
    }

    GStreamerCudaContext(const GStreamerCudaContext&) = delete;
    GStreamerCudaContext& operator=(const GStreamerCudaContext&) = delete;
    GstCudaContext* handle;
};
#endif


namespace {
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
        if (numerator <= 0 || denominator <= 0) {
            gst_caps_unref(caps);
            throw std::invalid_argument("invalid GStreamer framerate");
        }
        gst_caps_set_simple(caps, "framerate", GST_TYPE_FRACTION, numerator, denominator, nullptr);
    }
    return caps;
}

void configure_element(GstElement* element, const GStreamerElement& spec) {
    for (const auto& [name, integer] : spec.properties) {
        auto* property = g_object_class_find_property(G_OBJECT_GET_CLASS(element), name.c_str());
        if (!property || !(property->flags & G_PARAM_WRITABLE))
            throw std::invalid_argument("unknown or read-only GStreamer property: " + name);
        const auto type = G_PARAM_SPEC_VALUE_TYPE(property);
        GValue value = G_VALUE_INIT;
        g_value_init(&value, type);
        if (G_TYPE_IS_ENUM(type))
            g_value_set_enum(&value, integer);
        else if (G_TYPE_IS_FLAGS(type) && integer >= 0)
            g_value_set_flags(&value, static_cast<guint>(integer));
        else if (type == G_TYPE_UINT && integer >= 0)
            g_value_set_uint(&value, static_cast<guint>(integer));
        else if (type == G_TYPE_INT)
            g_value_set_int(&value, integer);
        else if (type == G_TYPE_BOOLEAN)
            g_value_set_boolean(&value, integer != 0);
        else {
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

// Retain mapped system-memory planes through the Image owner; neither
// flatten padded rows nor change the decoder's native pixel format.
mpds::Image retain_cpu_image(GstSample* sample) {
    const auto* caps = gst_sample_get_caps(sample);
    if (!caps || gst_caps_is_empty(caps))
        throw std::runtime_error("decoded GStreamer frame has no video caps");

    const auto* features = gst_caps_get_features(caps, 0);
    if (features &&
        (gst_caps_features_is_any(features) ||
         !gst_caps_features_contains(features, GST_CAPS_FEATURE_MEMORY_SYSTEM_MEMORY))) {
        throw std::runtime_error("native Image output requires system-memory video caps");
    }

    GstVideoInfo info{};
    if (!gst_video_info_from_caps(&info, caps))
        throw std::runtime_error("invalid decoded GStreamer video caps");

    const auto format = GST_VIDEO_INFO_FORMAT(&info);
    if (format != GST_VIDEO_FORMAT_I420 && format != GST_VIDEO_FORMAT_NV12)
        throw std::runtime_error("native GStreamer Image output supports I420/NV12");

    auto* raw = new GstVideoFrame{};
    if (!gst_video_frame_map(raw, &info, gst_sample_get_buffer(sample), GST_MAP_READ)) {
        delete raw;
        throw std::runtime_error("failed to map decoded GStreamer video frame");
    }

    auto frame = std::shared_ptr<GstVideoFrame>(raw, [](GstVideoFrame* mapped) {
        gst_video_frame_unmap(mapped);
        delete mapped;
    });
    std::shared_ptr<const void> owner = frame;
    const auto width = static_cast<std::size_t>(GST_VIDEO_FRAME_WIDTH(raw));
    const auto height = static_cast<std::size_t>(GST_VIDEO_FRAME_HEIGHT(raw));
    const auto chroma_width = (width + 1) / 2;
    const auto chroma_height = (height + 1) / 2;
    std::vector<mpds::Tensor> planes;

    auto add_plane = [&](unsigned index, std::size_t rows, std::size_t columns,
                         std::size_t channels = 1) {
        const auto stride = GST_VIDEO_FRAME_PLANE_STRIDE(raw, index);
        const auto row_bytes = columns * channels;
        if (!rows || stride <= 0 || static_cast<std::size_t>(stride) < row_bytes ||
            rows - 1 > (SIZE_MAX - row_bytes) / static_cast<std::size_t>(stride))
            throw std::runtime_error("invalid decoded GStreamer plane stride");

        const auto length = (rows - 1) * static_cast<std::size_t>(stride) + row_bytes;
        auto storage = mpds::Buffer::wrap(owner, GST_VIDEO_FRAME_PLANE_DATA(raw, index), length);
        if (channels == 1) {
            planes.emplace_back(std::move(storage), "|u1", std::vector<std::size_t>{rows, columns},
                                std::vector<std::ptrdiff_t>{stride, 1});
        } else {
            planes.emplace_back(
                std::move(storage), "|u1", std::vector<std::size_t>{rows, columns, channels},
                std::vector<std::ptrdiff_t>{stride, static_cast<std::ptrdiff_t>(channels), 1});
        }
    };

    add_plane(0, height, width);
    if (format == GST_VIDEO_FORMAT_I420) {
        add_plane(1, chroma_height, chroma_width);
        add_plane(2, chroma_height, chroma_width);
    } else {
        add_plane(1, chroma_height, chroma_width, 2);
    }

    return mpds::Image(static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
                       format == GST_VIDEO_FORMAT_I420 ? mpds::PixelFormat::YUV420P
                                                       : mpds::PixelFormat::NV12,
                       std::move(planes));
}

GstBuffer* wrap_cpu_image(const mpds::Image& image) {
    if (image.format() != mpds::PixelFormat::YUV420P && image.format() != mpds::PixelFormat::NV12)
        throw std::invalid_argument("raw GStreamer Image input requires I420 or NV12");

    auto* buffer = gst_buffer_new();
    if (!buffer)
        throw std::bad_alloc();
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> pending(buffer, gst_buffer_unref);

    const auto width = static_cast<std::size_t>(image.width());
    const auto height = static_cast<std::size_t>(image.height());
    const auto chroma_width = (width + 1) / 2;
    const auto chroma_height = (height + 1) / 2;
    const bool nv12 = image.format() == mpds::PixelFormat::NV12;
    gsize offsets[GST_VIDEO_MAX_PLANES]{};
    gint strides[GST_VIDEO_MAX_PLANES]{};
    gsize total = 0;

    for (std::size_t i = 0; i < image.planes().size(); ++i) {
        const auto& plane = image.planes()[i];
        if (plane.device().type != mpds::DeviceType::CPU)
            throw std::invalid_argument("native Image input requires CPU-owned planes");

        const auto rows = i == 0 ? height : chroma_height;
        const auto row_bytes = i == 0 ? width : chroma_width * (nv12 ? 2 : 1);
        const auto& layout = plane.strides();
        if (layout[0] <= 0 || layout[0] > G_MAXINT ||
            (i == 0 || !nv12 ? layout.size() != 2 || layout[1] != 1
                             : layout.size() != 3 || layout[1] != 2 || layout[2] != 1) ||
            static_cast<std::size_t>(layout[0]) < row_bytes ||
            rows - 1 > (SIZE_MAX - row_bytes) / static_cast<std::size_t>(layout[0]))
            throw std::invalid_argument("unsupported native Image input strides");

        const auto length = (rows - 1) * static_cast<std::size_t>(layout[0]) + row_bytes;
        if (total > G_MAXSIZE - length)
            throw std::overflow_error("raw Image planes exceed GStreamer limits");

        auto* owner = new std::shared_ptr<const void>(plane.storage().owner());
        auto* memory = gst_memory_new_wrapped(
            GST_MEMORY_FLAG_READONLY, const_cast<std::uint8_t*>(plane.data()), length, 0, length,
            owner, [](gpointer data) { delete static_cast<std::shared_ptr<const void>*>(data); });
        if (!memory) {
            delete owner;
            throw std::bad_alloc();
        }

        offsets[i] = total;
        strides[i] = static_cast<gint>(layout[0]);
        gst_buffer_append_memory(buffer, memory);
        total += length;
    }

    const auto format = nv12 ? GST_VIDEO_FORMAT_NV12 : GST_VIDEO_FORMAT_I420;
    if (!gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE, format, image.width(),
                                        image.height(), image.planes().size(), offsets, strides))
        throw std::runtime_error("unable to attach GStreamer native Image layout");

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

std::optional<CodecParameters> from_caps(const GstCaps* caps) {
    if (caps == nullptr || gst_caps_is_empty(caps))
        return std::nullopt;
    const auto* structure = gst_caps_get_structure(caps, 0);
    const auto* media = gst_structure_get_name(structure);
    const auto* format = gst_structure_get_string(structure, "stream-format");
    CodecParameters description;
    if (g_strcmp0(media, "video/x-h264") == 0) {
        description.codec = CodecId::H264;
        description.bitstream_format = g_strcmp0(format, "byte-stream") == 0
                                           ? BitstreamFormat::AnnexB
                                           : BitstreamFormat::LengthPrefixedNAL;
    } else if (g_strcmp0(media, "video/x-h265") == 0) {
        description.codec = CodecId::H265;
        description.bitstream_format = g_strcmp0(format, "byte-stream") == 0
                                           ? BitstreamFormat::AnnexB
                                           : BitstreamFormat::LengthPrefixedNAL;
    } else if (g_strcmp0(media, "video/x-av1") == 0) {
        description.codec = CodecId::AV1;
        description.bitstream_format = g_strcmp0(format, "obu-stream") == 0
                                           ? BitstreamFormat::AV1OBU
                                           : BitstreamFormat::Opaque;
    } else if (g_strcmp0(media, "image/jpeg") == 0) {
        description.codec = CodecId::MJPEG;
        description.bitstream_format = BitstreamFormat::JPEG;
    } else {
        return std::nullopt;
    }
    int width = 0, height = 0;
    if (gst_structure_get_int(structure, "width", &width) && width > 0)
        description.width = static_cast<std::uint32_t>(width);
    if (gst_structure_get_int(structure, "height", &height) && height > 0)
        description.height = static_cast<std::uint32_t>(height);
    const auto* codec_data = gst_structure_get_value(structure, "codec_data");
    if (codec_data != nullptr && GST_VALUE_HOLDS_BUFFER(codec_data)) {
        auto* bytes = gst_value_get_buffer(codec_data);
        GstMapInfo map{};
        if (bytes != nullptr && gst_buffer_map(bytes, &map, GST_MAP_READ)) {
            description.extradata.assign(map.data, map.data + map.size);
            gst_buffer_unmap(bytes, &map);
        }
    }
    return description;
}
} // namespace

template <bool Encoding>
struct gstreamer_detail::Backend<Encoding>::Impl {
    Backend* owner;
    GStreamerPipeline config;
    std::string encoder_codec;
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
    std::optional<utils::Fraction> output_shift;

    struct TimestampMapping {
        utils::Fraction exact;
        std::size_t pending = 0;
    };

    std::unordered_map<GstClockTime, TimestampMapping> timestamp_remap;
    std::mutex key_request_mutex;
    std::unordered_set<GstClockTime> key_requests;
    std::mutex description_mutex;
    std::optional<VideoDecoderConfig> output_parameters;

    Impl(Backend* o, GStreamerPipeline c, std::string codec)
        : owner(o), config(std::move(c)), encoder_codec(std::move(codec)) {
        if (sync_feed && config.input_caps.media_type == "video/x-raw")
            throw std::invalid_argument("direct GStreamer input currently supports decoders only");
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
            output_parameters.reset();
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
            if (config.output_caps)
                insert_caps(*config.output_caps);
            if (!gst_element_link(previous, sink))
                throw std::runtime_error("GStreamer appsink link failed");
            auto* caps = build_caps(config.input_caps);
            if (sync_feed)
                sync_caps = gst_caps_ref(caps);
            else
                gst_app_src_set_caps(GST_APP_SRC(source), caps);
            gst_caps_unref(caps);
            if (config.input_caps.media_type == "video/x-raw") {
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
gstreamer_detail::Backend<Encoding>::Backend(GStreamerPipeline config,
                                                       std::string encoder_codec)
    : impl_(std::make_unique<Impl>(this, std::move(config), std::move(encoder_codec))) {
    initialize();
    impl_->start();
}

template <bool Encoding>
gstreamer_detail::Backend<Encoding>::~Backend() {
    impl_->close();
}

template <bool Encoding>
void gstreamer_detail::Backend<Encoding>::submit(Input input) {
    impl_->check_bus();
    if (impl_->finishing)
        throw std::logic_error("submit after finish");

    const Image* image = nullptr;
    const Bytes* bytes = nullptr;
    utils::Fraction timestamp;
    std::optional<utils::Fraction> decode_timestamp, duration;
    bool keyframe;
    if constexpr (Encoding) {
        image = &input.frame.image();
        timestamp = input.frame.timestamp;
        duration = input.frame.duration;
        keyframe = input.options.key_frame;
        if (image->width() == 0 || image->height() == 0)
            throw std::invalid_argument("invalid raw video frame");
        // Caps are the negotiated backend format. Never reinterpret a device
        // image or silently convert its color matrix.
        const char* expected_format = image->format() == mpds::PixelFormat::YUV420P ? "I420"
                                      : image->format() == mpds::PixelFormat::NV12  ? "NV12"
                                                                                     : nullptr;
        if (!expected_format || (impl_->config.input_caps.memory_feature &&
                                 *impl_->config.input_caps.memory_feature != "memory:SystemMemory"))
            throw std::invalid_argument("unsupported Image format or memory domain");
        bool format_declared = false;
        for (const auto& [key, value] : impl_->config.input_caps.strings) {
            if (key == "format") {
                if (value != expected_format)
                    throw std::invalid_argument("Image format does not match raw-video caps");
                format_declared = true;
            }
        }
        if (!format_declared)
            throw std::invalid_argument("Image input requires an explicit raw-video format");
        for (const auto& [key, value] : impl_->config.input_caps.integers) {
            if ((key == "width" &&
                 (value <= 0 || image->width() != static_cast<std::uint32_t>(value))) ||
                (key == "height" &&
                 (value <= 0 || image->height() != static_cast<std::uint32_t>(value))))
                throw std::invalid_argument("Image dimensions do not match raw-video caps");
        }
    } else {
        bytes = &input.data;
        timestamp = input.timestamp;
        decode_timestamp = input.decode_timestamp;
        duration = input.duration;
        keyframe = input.type == PacketType::Key;
    }

    auto shift = impl_->input_shift;
    if (!impl_->first_input_pts) {
        const auto earliest = decode_timestamp && *decode_timestamp < timestamp
                                  ? *decode_timestamp : timestamp;
        if (earliest < utils::Fraction{})
            shift = utils::Fraction{} - earliest;
    }
    // Validate transport clock before allocating the GstBuffer or committing
    // the first-frame timestamp mapping. Rational PTS remain exact.
    const auto pts = to_gst(timestamp + shift);
    const auto dts = to_gst(decode_timestamp ? std::optional(*decode_timestamp + shift)
                                             : std::nullopt);
    const auto gst_duration = to_gst(duration);
    if constexpr (!Encoding) {
        const auto [it, inserted] = impl_->timestamp_remap.try_emplace(
            pts, typename Impl::TimestampMapping{timestamp + shift, 0});
        if (!inserted && it->second.exact != timestamp + shift)
            throw std::invalid_argument("distinct presentation times collide on GstClockTime");
        ++it->second.pending;
    }
    auto* buffer = image ? wrap_cpu_image(*image)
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
    const bool first_input = !impl_->first_input_pts;
    if (first_input) {
        impl_->first_input_pts = timestamp;
        impl_->input_shift = shift;
    }
    if constexpr (Encoding) {
        if (keyframe && !first_input) {
            std::lock_guard lock(impl_->key_request_mutex);
            impl_->key_requests.insert(pts);
        }
    }
    GstFlowReturn status;
    if (impl_->sync_feed) {
        GstPad* pad = gst_element_get_static_pad(impl_->source, "src");
        try {
            impl_->send_direct_events(pad);
        } catch (...) {
            gst_object_unref(pad);
            throw;
        }
        status = gst_pad_push(pad, pending.release());
        gst_object_unref(pad);
    } else {
        status = gst_app_src_push_buffer(GST_APP_SRC(impl_->source), pending.release());
    }
    if (status != GST_FLOW_OK)
        throw std::runtime_error("GStreamer push failed");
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
        auto description = from_caps(gst_sample_get_caps(sample.get()));
        if (description) {
            VideoDecoderConfig config;
            if (description->bitstream_format == BitstreamFormat::AnnexB) {
                // Annex B carries parameter sets in packets. Even if caps
                // contains codec_data, publishing it as a WebCodecs decoder
                // description would incorrectly declare length-prefixed NALs.
                config = {impl_->encoder_codec, {}, description->width, description->height};
            } else {
                config = decoder_config(*description);
            }
            std::lock_guard lock(impl_->description_mutex);
            impl_->output_parameters = std::move(config);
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
        if constexpr (!Encoding) {
            const auto it = impl_->timestamp_remap.find(GST_BUFFER_PTS(buffer));
            if (it != impl_->timestamp_remap.end()) {
                *pts = it->second.exact - *impl_->output_shift;
                if (--it->second.pending == 0)
                    impl_->timestamp_remap.erase(it);
            }
        }
        if (dts)
            *dts = *dts - *impl_->output_shift;
        if constexpr (Encoding) {
            if (impl_->first_input_pts && impl_->config.input_caps.framerate) {
                const auto frame_rate = *impl_->config.input_caps.framerate;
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
            return VideoFrame([retained] { return retain_cpu_image(retained.get()); },
                              static_cast<std::uint32_t>(GST_VIDEO_INFO_WIDTH(&info)),
                              static_cast<std::uint32_t>(GST_VIDEO_INFO_HEIGHT(&info)),
                              *pts, duration);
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
    const bool stopped = started &&
                         (impl_->sync_feed
                              ? gst_pad_push_event(pad, gst_event_new_flush_stop(TRUE))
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

std::optional<VideoDecoderConfig> gstreamer_detail::Backend<Encoding>::output_parameters() const {
    std::lock_guard lock(impl_->description_mutex);
    return impl_->output_parameters;
}
template <bool Encoding>

void gstreamer_detail::Backend<Encoding>::configure_input(const VideoDecoderConfig& source) {
    const auto actual = codec_parameters(source);
    auto* caps = build_caps(impl_->config.input_caps);
    auto expected = from_caps(caps);
    if (!expected || expected->codec != actual.codec ||
        expected->bitstream_format != actual.bitstream_format) {
        gst_caps_unref(caps);
        throw std::invalid_argument("GStreamer input codec mismatch");
    }
    if (!source.description.empty() &&
        expected->bitstream_format == BitstreamFormat::LengthPrefixedNAL) {
        auto* bytes = gst_buffer_new_allocate(nullptr, source.description.size(), nullptr);
        if (bytes == nullptr) {
            gst_caps_unref(caps);
            throw std::bad_alloc();
        }
        gst_buffer_fill(bytes, 0, source.description.data(), source.description.size());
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

// Session methods live in this translation unit, while the command scheduler
// consumes the concrete types from session.cpp.
template class gstreamer_detail::Backend<false>;
template class gstreamer_detail::Backend<true>;

namespace detail {
std::unique_ptr<VideoDecoder> make_gstreamer_decoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init) {
    if (pipeline.input_caps.media_type == "video/x-raw")
        throw std::invalid_argument("decoder pipeline requires encoded video input");
    return gstreamer_detail::make_decoder(std::move(init), [pipeline = std::move(pipeline)](
                                                                 const VideoDecoderConfig&) {
        return std::make_unique<gstreamer_detail::Backend<false>>(pipeline);
    });
}

std::unique_ptr<VideoEncoder> make_gstreamer_encoder(GStreamerPipeline pipeline,
                                                     utils::Schedule init) {
    if (pipeline.input_caps.media_type != "video/x-raw")
        throw std::invalid_argument("encoder pipeline requires raw video input");
    return gstreamer_detail::make_encoder(std::move(init),
                                     [pipeline = std::move(pipeline)](
                                                           const VideoEncoderConfig& config) {
        if (!config.codec.starts_with("avc1.") && !config.codec.starts_with("hvc1.") &&
            !config.codec.starts_with("hev1.") && !config.codec.starts_with("av01.") &&
            config.codec != "mjpeg")
            throw std::invalid_argument("unsupported GStreamer video codec configuration");
        auto configured = pipeline;
        if (config.codec.starts_with("avc1.")) {
            if (config.codec.size() != 11)
                throw std::invalid_argument("invalid AVC codec string");
            const auto profile = config.codec.substr(5, 2);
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
        return std::make_unique<gstreamer_detail::Backend<true>>(std::move(configured), config.codec);
    });
}
} // namespace detail

namespace {
bool is_codec(std::string_view codec, std::string_view prefix) {
    return codec.starts_with(prefix);
}

std::string encoded_media_type(const std::string& codec) {
    if (is_codec(codec, "avc1.") || is_codec(codec, "avc3."))
        return "video/x-h264";
    if (is_codec(codec, "hvc1.") || is_codec(codec, "hev1."))
        return "video/x-h265";
    if (is_codec(codec, "av01."))
        return "video/x-av1";
    if (codec == "mjpeg")
        return "image/jpeg";
    throw std::invalid_argument("unsupported GStreamer codec: " + codec);
}

std::string default_encoder(const std::string& codec) {
    if (is_codec(codec, "avc1.") || is_codec(codec, "avc3."))
        return "x264enc";
    if (is_codec(codec, "hvc1.") || is_codec(codec, "hev1."))
        return "x265enc";
    if (is_codec(codec, "av01."))
        return "av1enc";
    if (codec == "mjpeg")
        return "jpegenc";
    throw std::invalid_argument("unsupported GStreamer encoder codec: " + codec);
}

std::string default_decoder(const std::string& codec) {
    if (is_codec(codec, "avc1.") || is_codec(codec, "avc3."))
        return "avdec_h264";
    if (is_codec(codec, "hvc1.") || is_codec(codec, "hev1."))
        return "avdec_h265";
    if (is_codec(codec, "av01."))
        return "avdec_av1";
    if (codec == "mjpeg")
        return "jpegdec";
    throw std::invalid_argument("unsupported GStreamer decoder codec: " + codec);
}

void append_property(std::vector<std::pair<std::string, int>>& properties, std::string key,
                     int value) {
    for (const auto& [name, _] : properties)
        if (name == key)
            throw std::invalid_argument("conflicting GStreamer property: " + key);
    properties.emplace_back(std::move(key), value);
}

void apply_device(std::vector<std::pair<std::string, int>>& properties,
                  const std::string& plugin, std::optional<unsigned> device) {
    if (!device)
        return;
    if (*device > INT_MAX)
        throw std::invalid_argument("GStreamer device ID exceeds integer range");
    if (plugin.starts_with("nvh") || plugin.starts_with("nvc"))
        append_property(properties, "cuda-device-id", static_cast<int>(*device));
    else if (plugin.starts_with("nvv4l2"))
        append_property(properties, "gpu-id", static_cast<int>(*device));
    else
        throw std::invalid_argument("selected GStreamer plugin has no supported device control");
}

GStreamerPipeline encoder_pipeline(const VideoEncoderConfig& config,
                                   const GStreamerEncoderOptions& options) {
    const auto media = encoded_media_type(config.codec);
    const auto plugin = options.plugin.empty() ? default_encoder(config.codec) : options.plugin;
    if (config.width > INT_MAX || config.height > INT_MAX)
        throw std::invalid_argument("GStreamer frame dimensions exceed caps limits");
    const auto format = options.input_format == PixelFormat::YUV420P
                            ? "I420"
                            : options.input_format == PixelFormat::NV12 ? "NV12" : nullptr;
    if (!format)
        throw std::invalid_argument("GStreamer encoder requires I420 or NV12 input");
    GStreamerCaps raw{"video/x-raw", {{"format", format}},
                      {{"width", static_cast<int>(config.width)},
                       {"height", static_cast<int>(config.height)}}};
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
    if (config.bitrate) {
        // Most GStreamer software/NVENC encoders accept kbit/s; V4L2 uses bit/s.
        const bool v4l2 = plugin == "nvv4l2h264enc" || plugin == "nvv4l2h265enc";
        if (!v4l2 && plugin != "x264enc" && plugin != "x265enc" &&
            plugin != "nvh264enc" && plugin != "nvh265enc")
            throw std::invalid_argument("bitrate mapping is unsupported for plugin: " + plugin);
        const auto value = v4l2 ? *config.bitrate : (*config.bitrate + 999) / 1000;
        if (value > INT_MAX)
            throw std::invalid_argument("GStreamer bitrate exceeds plugin integer range");
        append_property(properties, "bitrate", static_cast<int>(value));
    }
    if (plugin.starts_with("nvv4l2")) {
        pipeline.elements.push_back(
            {"nvvidconv", {}, GStreamerCaps{"video/x-raw", {{"format", "NV12"}}, {}, {},
                                              "memory:NVMM"}});
    } else if (plugin.starts_with("nvh")) {
        pipeline.elements.push_back({"videoconvert", {},
                                     GStreamerCaps{"video/x-raw", {{"format", "NV12"}}}});
    }
    pipeline.elements.push_back({plugin, std::move(properties)});
    if (media == "video/x-h264")
        pipeline.elements.push_back({"h264parse"});
    else if (media == "video/x-h265")
        pipeline.elements.push_back({"h265parse"});
    else if (media == "video/x-av1")
        pipeline.elements.push_back({"av1parse"});
    GStreamerCaps output{media};
    if (media == "video/x-h264") {
        output.strings = {{"stream-format", "avc"}, {"alignment", "au"}};
        if (config.codec.size() != 11)
            throw std::invalid_argument("invalid AVC codec string");
        const auto profile = config.codec.substr(5, 2);
        const char* name = profile == "42"                        ? "baseline"
                           : (profile == "4d" || profile == "4D") ? "main"
                           : profile == "64"                      ? "high"
                                                                 : nullptr;
        if (!name)
            throw std::invalid_argument("unsupported AVC encoding profile");
        output.strings.emplace_back("profile", name);
    } else if (media == "video/x-h265")
        output.strings = {{"stream-format", "hvc1"}, {"alignment", "au"}};
    pipeline.output_caps = std::move(output);
    return pipeline;
}

GStreamerPipeline decoder_pipeline(const VideoDecoderConfig& config,
                                   const GStreamerDecoderOptions& options) {
    const auto media = encoded_media_type(config.codec);
    const auto plugin = options.plugin.empty() ? default_decoder(config.codec) : options.plugin;
    GStreamerCaps input{media};
    if (media == "video/x-h264")
        input.strings = {{"stream-format", config.description.empty() ? "byte-stream" : "avc"},
                         {"alignment", "au"}};
    else if (media == "video/x-h265")
        input.strings = {{"stream-format", config.description.empty() ? "byte-stream" : "hvc1"},
                         {"alignment", "au"}};
    GStreamerPipeline pipeline{std::move(input), {}, GStreamerCaps{"video/x-raw",
                                             {{"format", "I420"}}},
                               options.direct_input ? GStreamerInputMode::Direct
                                                    : GStreamerInputMode::Queued,
                               options.cuda_context};
    auto properties = options.properties;
    apply_device(properties, plugin, options.device);
    if (plugin == "nvv4l2decoder") {
        pipeline.elements.push_back({plugin, std::move(properties)});
        pipeline.elements.push_back({"nvvidconv", {},
                                     GStreamerCaps{"video/x-raw", {{"format", "I420"}}}});
    } else if (plugin.starts_with("nvh")) {
        pipeline.elements.push_back({plugin, std::move(properties)});
        pipeline.elements.push_back({"cudadownload"});
        pipeline.elements.push_back({"videoconvert"});
    } else {
        pipeline.elements.push_back({plugin, std::move(properties)});
        if (config.codec == "mjpeg")
            pipeline.elements.push_back({"videoconvert"});
    }
    return pipeline;
}
} // namespace

std::unique_ptr<VideoEncoder> make_gstreamer_encoder(
    utils::Schedule schedule, GStreamerEncoderOptions options) {
    if (!schedule)
        throw std::invalid_argument("GStreamer encoder requires a schedule");
    return gstreamer_detail::make_encoder(std::move(schedule), [options = std::move(options)](
                                             const VideoEncoderConfig& config) {
        auto pipeline = encoder_pipeline(config, options);
        return std::make_unique<gstreamer_detail::Backend<true>>(std::move(pipeline), config.codec);
    });
}

std::unique_ptr<VideoDecoder> make_gstreamer_decoder(
    utils::Schedule schedule, GStreamerDecoderOptions options) {
    if (!schedule)
        throw std::invalid_argument("GStreamer decoder requires a schedule");
    return gstreamer_detail::make_decoder(std::move(schedule), [options = std::move(options)](
                                              const VideoDecoderConfig& config) {
        return std::make_unique<gstreamer_detail::Backend<false>>(
            decoder_pipeline(config, options));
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
