#include "../../support/codec_collector.hpp"
#include "../../support/dataset_fixture.hpp"
#include "../../support/test_executor.hpp"
#include "../../support/test_image.hpp"
#include "mpds/codecs/common.hpp"
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <thread>

#include <cstdint>
#include <fstream>
#include <future>
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <iterator>
#include <memory>
#include <random>
#include <vector>
#if defined(__unix__)
#include <unistd.h>
#endif

using mpds::Bytes;
using mpds::Packet;
using mpds::PacketType;
using mpds::container::MP4Container;
using mpds::container::TrackIndex;
using mpds::container::TrackInfo;
using mpds::container::TrackKind;

static mpds::utils::Fraction N(std::int64_t nanoseconds) {
    return mpds::utils::Fraction::nanoseconds(nanoseconds);
}

namespace {
bool is_avc_codec(std::string_view codec) {
    return codec == "avc1" || codec == "avc3" || codec.starts_with("avc1.") ||
           codec.starts_with("avc3.");
}

bool is_annex_b(const mpds::Bytes& packet) {
    return packet.size() >= 3 && packet[0] == 0 && packet[1] == 0 &&
           (packet[2] == 1 || (packet.size() >= 4 && packet[2] == 0 && packet[3] == 1));
}

bool is_length_prefixed_nal(const mpds::Bytes& packet) {
    std::size_t offset = 0;
    bool found = false;
    while (offset + 4 <= packet.size()) {
        const auto size =
            (std::uint32_t(packet[offset]) << 24) | (std::uint32_t(packet[offset + 1]) << 16) |
            (std::uint32_t(packet[offset + 2]) << 8) | std::uint32_t(packet[offset + 3]);
        offset += 4;
        if (!size || size > packet.size() - offset)
            return false;
        offset += size;
        found = true;
    }
    return found && offset == packet.size();
}
} // namespace

namespace {

mpds::codecs::detail::GStreamerCaps raw_caps() {
    return {.media_type = "video/x-raw",
            .strings = {{"format", "RGB"}},
            .integers = {{"width", 64}, {"height", 64}},
            .framerate = std::pair{25, 1}};
}

mpds::codecs::detail::GStreamerCaps encoded_caps(const char* codec = "video/x-h264",
                                             const char* format = "avc") {
    return {.media_type = codec, .strings = {{"stream-format", format}, {"alignment", "au"}}};
}

mpds::test::Pipeline encoder_pipeline(int bframes, int gop) {
    return {raw_caps(),
            {mpds::codecs::detail::GStreamerElement{.factory = "videoconvert",
                                                .output_caps =
                                                    mpds::codecs::detail::GStreamerCaps{
                                                        .media_type = "video/x-raw",
                                                        .strings = {{"format", "I420"}},
                                                    }},
             mpds::codecs::detail::GStreamerElement{
                 .factory = "x264enc",
                 .properties = {{"bframes", std::to_string(bframes)},
                                {"key-int-max", std::to_string(gop)},
                                {"speed-preset", "1"}}},
             mpds::codecs::detail::GStreamerElement{.factory = "h264parse"}},
            encoded_caps()};
}

mpds::test::Pipeline decoder_pipeline(bool h265 = false) {
    return {encoded_caps(h265 ? "video/x-h265" : "video/x-h264", h265 ? "hvc1" : "avc"),
            {mpds::codecs::detail::GStreamerElement{.factory = h265 ? "h265parse" : "h264parse"},
             mpds::codecs::detail::GStreamerElement{.factory = h265 ? "avdec_h265" : "avdec_h264"},
             mpds::codecs::detail::GStreamerElement{.factory = "videoconvert"}},
            mpds::codecs::detail::GStreamerCaps{.media_type = "video/x-raw",
                                            .strings = {{"format", "I420"}}}};
}

// MP4 AVC access units and codec_data can be fed directly into avdec_h264.
// Keep output caps to enforce the exact I420 contract; the general pipeline
// above remains available for formats requiring parsing or conversion.
mpds::test::Pipeline avc_decoder_pipeline(int workers = 0) {
    mpds::test::Pipeline config{encoded_caps(),
                                {mpds::codecs::detail::GStreamerElement{.factory = "avdec_h264"}},
                                mpds::codecs::detail::GStreamerCaps{.media_type = "video/x-raw",
                                                                .strings = {{"format", "I420"}}}};
    if (workers > 0)
        config.elements[0].properties.emplace("max-threads", std::to_string(workers));
    return config;
}

template <class Codec> std::vector<mpds::test::MediaBuffer> collect(Codec& session) {
    std::vector<mpds::test::MediaBuffer> output;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        while (auto buffer = session.drain())
            output.push_back({
                .data = std::move(buffer->data),
                .pts = buffer->pts,
                .dts = buffer->dts,
                .duration = buffer->duration,
                .keyframe = buffer->keyframe,
                .image = std::move(buffer->image),
            });
        if (session.drained())
            return output;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("GStreamer EOS timeout");
}

// Check that a native streaming-thread error reaches the async-pull API.
void test_async_backend_error() {
    auto codec = mpds::codecs::detail::make_gstreamer_decoder(
        {
            .input_caps = encoded_caps("video/x-h264", "byte-stream"),
            .elements =
                {
                    mpds::codecs::detail::GStreamerElement{
                        .factory = "identity",
                        .properties = {{"error-after", "1"}},
                    },
                    mpds::codecs::detail::GStreamerElement{.factory = "avdec_h264"},
                },
            .output_caps =
                mpds::codecs::detail::GStreamerCaps{
                    .media_type = "video/x-raw",
                    .strings = {{"format", "I420"}},
                },
        },
        test_schedule());
    bool failed = false;
    try {
        codec->decode({
            .config = mpds::codecs::VideoConfig{.codec_id = "avc1.4d001f"},
            .packet =
                mpds::Packet{
                    .data = {0, 0, 1, 9, 16},
                    .timestamp = N(0),
                },
        });
        codec->wait_for_output().get();
    } catch (const std::runtime_error& error) {
        const auto message = std::string_view(error.what());
        failed = message.find("GStreamer pipeline:") != std::string_view::npos ||
                 message.find("GStreamer push failed:") != std::string_view::npos;
    }
    if (!failed)
        throw std::runtime_error("GStreamer asynchronous error was not propagated");
    assert(codec->state() == mpds::codecs::CodecState::Closed);
    bool rejected = false;
    try {
        codec->reset();
    } catch (const std::logic_error&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("failed codec could be reused after final close");
}

// Use actual H.264 frames for native timestamp restoration and reset tests.
void test_native_lifecycle() {
    auto encoder = mpds::test::make_gstreamer_codec(encoder_pipeline(0, 12));
    const auto timestamp = mpds::utils::Fraction(1, 3);
    encoder->submit({
        .data = mpds::Bytes(64 * 64 * 3 / 2, 128),
        .pts = timestamp,
        .duration = N(40'000'000),
    });
    encoder->finish();
    const auto packets = collect(*encoder);
    const auto parameters = encoder->output_config();
    if (parameters.codec_id.empty() || packets.size() != 1 || packets[0].pts != timestamp)
        throw std::runtime_error("native encoder lost exact rational timestamp");
    auto decoder = mpds::test::make_gstreamer_codec(decoder_pipeline());
    for (int generation = 0; generation < 8; ++generation) {
        decoder->configure(parameters);
        decoder->submit(packets[0]);
        decoder->finish();
        const auto frames = collect(*decoder);
        if (frames.size() != 1 || frames[0].pts != timestamp)
            throw std::runtime_error("native reset lost a picture or its exact timestamp");
        decoder->reset();
    }
    encoder->reset();
    encoder->submit({
        .data = mpds::Bytes(64 * 64 * 3 / 2, 128),
        .pts = N(0),
    });
    encoder->submit({
        .data = mpds::Bytes(64 * 64 * 3 / 2, 128),
        .pts = mpds::utils::Fraction(1, 10'000'000'000LL),
    });
    encoder->finish();
    bool rejected = false;
    try {
        (void)collect(*encoder);
    } catch (const std::exception&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("colliding native timestamps were silently merged");
}

// Exercise cancellation against the actual GStreamer session with the serial
// dispatcher deliberately blocked. A reset must complete pending flush tasks
// as canceled, without submitting work after the old pipeline is destroyed.
void test_typed_pending_flush_cancellation() {
    using namespace mpds::codecs;
    TestExecutor executor;
    auto encoder = make_gstreamer_encoder({}, {}, executor.schedule());
    encoder->configure({.codec_id = "", .width = 64, .height = 64});

    std::promise<void> entered;
    std::promise<void> release;
    auto ready = release.get_future().share();
    executor.post([&] {
        entered.set_value();
        ready.wait();
    });
    entered.get_future().wait();

    encoder->encode({
        .image = mpds::test::image_from_luma(64, 64, Bytes(64 * 64 * 3 / 2, 128)),
        .timestamp = mpds::utils::Fraction(0, 25),
    });
    auto pending = encoder->flush();
    encoder->reset();
    release.set_value();
    executor.sync();

    bool canceled = false;
    try {
        pending.get();
    } catch (const std::exception&) {
        canceled = true;
    }
    if (!canceled || encoder->state() != CodecState::Unconfigured)
        throw std::runtime_error("reset did not cancel a queued native encoder flush");

    encoder->configure({.codec_id = "", .width = 64, .height = 64});
    encoder->encode({
        .image = mpds::test::image_from_luma(64, 64, Bytes(64 * 64 * 3 / 2, 128)),
        .timestamp = mpds::utils::Fraction(0, 25),
    });
    encoder->flush().get();
    auto output = encoder->try_receive();
    if (!output || !output->packet || !output->config)
        throw std::runtime_error("reconfigured encoder failed after canceled flush");
}

// Decoder input must not depend on the MPDS executor making progress.
void test_direct_decoder_submission_without_dispatch() {
    using namespace mpds::codecs;
    auto encoder = mpds::test::make_gstreamer_codec(encoder_pipeline(2, 12));
    for (int i = 0; i < 8; ++i)
        encoder->submit({
            .data = mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 17)),
            .pts = mpds::utils::Fraction(i, 25),
        });
    encoder->finish();
    const auto packets = collect(*encoder);
    const auto config = encoder->output_config();
    if (packets.size() != 8)
        throw std::runtime_error("submission test encoder lost B-frames");

    {
        TestExecutor executor;
        std::promise<void> entered, release;
        auto gate = release.get_future().share();
        executor.post([&] {
            entered.set_value();
            gate.wait();
        });
        entered.get_future().wait();

        try {
            auto pipeline = avc_decoder_pipeline(1);
            auto decoder = detail::make_gstreamer_decoder(std::move(pipeline), executor.schedule());
            decoder->decode({.config = config, .packet = std::nullopt});
            for (const auto& packet : packets)
                decoder->decode({
                    .packet =
                        Packet{
                            .data = packet.data,
                            .timestamp = packet.pts,
                            .duration = packet.duration,
                            .type = packet.keyframe ? PacketType::Key : PacketType::Delta,
                            .decode_timestamp = packet.dts,
                        },
                });

            const auto pending = decoder->decode_queue_size();
            if (pending != 0)
                throw std::runtime_error("decoder unnecessarily queued input");

            release.set_value();
            decoder->flush().get();
            int index = 0;
            while (auto frame = decoder->try_receive()) {
                if (frame->timestamp != mpds::utils::Fraction(index, 25))
                    throw std::runtime_error("synchronous decoder submission changed B-frame PTS");
                ++index;
            }
            if (index != static_cast<int>(packets.size()))
                throw std::runtime_error("synchronous decoder submission lost B-frames");
        } catch (...) {
            // Always unblock the test executor before its destructor joins.
            try {
                release.set_value();
            } catch (const std::future_error&) {
            }
            throw;
        }
    }
}

// Reusable flush and per-frame key requests must work on the real pipeline,
// including segment boundaries with delayed encoder output.
void test_typed_native_flush() {
    using namespace mpds::codecs;
    std::vector<Packet> chunks;
    std::optional<VideoConfig> config;
    auto encoder = detail::make_gstreamer_encoder(encoder_pipeline(0, 30), test_schedule());
    encoder->configure({.codec_id = "", .width = 64, .height = 64});
    for (int segment = 0; segment < 2; ++segment) {
        for (int i = 0; i < 3; ++i) {
            const auto timestamp = mpds::utils::Fraction(segment * 3 + i, 25);
            encoder->encode(
                {mpds::test::image_from_luma(64, 64, mpds::Bytes(64 * 64 * 3 / 2, 128)), timestamp},
                i == 1);
        }
        encoder->flush().get();
        while (auto output = encoder->try_receive()) {
            if (output->config)
                config = std::move(output->config);
            if (output->packet)
                chunks.push_back(std::move(*output->packet));
        }
        if (encoder->state() != CodecState::Configured || chunks.size() != (segment + 1) * 3 ||
            chunks.at(segment * 3 + 1).type != PacketType::Key)
            throw std::runtime_error(
                "typed native flush or key request failed: segment=" + std::to_string(segment) +
                ", chunks=" + std::to_string(chunks.size()) + ", second-key=" +
                std::to_string(chunks.size() > segment * 3 + 1 &&
                               chunks[segment * 3 + 1].type == PacketType::Key));
    }
    encoder->close();
    if (!config)
        throw std::runtime_error("typed native encoder omitted decoder config");
    std::vector<mpds::utils::Fraction> timestamps;
    auto decoder = detail::make_gstreamer_decoder(decoder_pipeline(), test_schedule());
    decoder->decode({.config = *config, .packet = std::nullopt});
    for (int segment = 0; segment < 2; ++segment) {
        for (int i = 0; i < 3; ++i)
            decoder->decode({.packet = std::move(chunks[segment * 3 + i])});
        decoder->flush().get();
        while (auto frame = decoder->try_receive())
            timestamps.push_back(frame->timestamp);
        if (decoder->state() != CodecState::Configured || timestamps.size() != (segment + 1) * 3)
            throw std::runtime_error("typed native decoder flush lost output");
    }
    for (int i = 0; i < 6; ++i)
        if (timestamps[i] != mpds::utils::Fraction(i, 25))
            throw std::runtime_error("typed native reusable flush changed timestamps");
    decoder->close();
}

// Reconfigure while delayed B-frames are still pending. All old packets must
// be emitted before new packets, even if the caller drains only at the end.
void test_parallel_direct_encoders() {
    using namespace mpds::codecs;
    TestExecutor first_executor, second_executor;
    auto make = [](TestExecutor& executor) {
        auto pipeline = encoder_pipeline(2, 12);
        auto encoder = detail::make_gstreamer_encoder(std::move(pipeline), executor.schedule());
        encoder->configure({.codec_id = "", .width = 64, .height = 64});
        return encoder;
    };
    auto first = make(first_executor);
    auto second = make(second_executor);
    auto run = [](VideoEncoder& encoder, int stream) {
        std::optional<VideoConfig> configuration;
        for (int epoch = 0; epoch < 3; ++epoch) {
            for (int frame = 0; frame < 16; ++frame) {
                const int index = epoch * 16 + frame;
                Bytes pixels(64 * 64 * 3 / 2, 128);
                std::fill_n(pixels.begin(), 64 * 64,
                            static_cast<std::uint8_t>(40 + stream * 30 + index % 32));
                encoder.encode({
                    .image = mpds::test::image_from_luma(64, 64, std::move(pixels)),
                    .timestamp = mpds::utils::Fraction(index, 25),
                });
            }
            encoder.flush().get();
            std::vector<VideoSample> samples;
            while (auto sample = encoder.try_receive())
                samples.push_back(std::move(*sample));
            if (samples.size() != 16)
                throw std::runtime_error("parallel direct encoding lost packets");
            for (auto& sample : samples)
                if (sample.config)
                    configuration = sample.config;
            if (!configuration)
                throw std::runtime_error("parallel direct encoding omitted initial configuration");
            auto decoder = make_gstreamer_decoder({}, {}, test_schedule());
            decoder->decode({.config = *configuration, .packet = std::nullopt});
            for (auto& sample : samples)
                decoder->decode({.packet = std::move(sample.packet)});
            decoder->flush().get();
            std::vector<mpds::utils::Fraction> times;
            while (auto output = decoder->try_receive())
                times.push_back(output->timestamp);
            if (times.size() != 16)
                throw std::runtime_error("parallel direct encoding failed decode roundtrip");
            for (int frame = 0; frame < 16; ++frame)
                if (times[frame] != mpds::utils::Fraction(epoch * 16 + frame, 25))
                    throw std::runtime_error("parallel direct encoding reordered timestamps");
        }
        encoder.close();
    };
    auto a = std::async(std::launch::async, [&] { run(*first, 0); });
    auto b = std::async(std::launch::async, [&] { run(*second, 1); });
    a.get();
    b.get();
}

void test_typed_ordered_reconfigure() {
    using namespace mpds::codecs;
    auto encoder =
        make_gstreamer_encoder("x264enc", {.properties = {{"bframes", "2"}}}, test_schedule());
    encoder->configure({.codec_id = "", .width = 64, .height = 64});
    for (int i = 0; i < 12; ++i) {
        if (i == 6)
            encoder->configure({.codec_id = "",
                                .width = 64,
                                .height = 64,
                                .input_pixel_format = mpds::PixelFormat::GRAY8});
        auto pixels = Bytes(64 * 64 * 3 / 2, 128);
        std::fill_n(pixels.begin(), 64 * 64, static_cast<std::uint8_t>(32 + i * 9));
        std::shared_ptr<const mpds::Image> image;
        if (i < 6)
            image = mpds::test::image_from_luma(64, 64, std::move(pixels));
        else {
            pixels.resize(64 * 64);
            image = std::make_shared<mpds::TensorImage>(
                64, 64, mpds::PixelFormat::GRAY8, mpds::Buffer::from_vector(std::move(pixels)));
        }
        encoder->encode({
            .image = std::move(image),
            .timestamp = mpds::utils::Fraction(i, 25),
        });
    }
    try {
        encoder->flush().get();
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("reconfigure encoder flush: ") + e.what());
    }
    std::vector<VideoSample> samples;
    while (auto sample = encoder->try_receive())
        samples.push_back(std::move(*sample));
    if (samples.size() != 12 || !samples[0].config || !samples[6].config)
        throw std::runtime_error("ordered reconfiguration lost packets/configuration");
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (!samples[i].packet || (i != 0 && i != 6 && samples[i].config))
            throw std::runtime_error("configuration boundary appeared on wrong packet");
        if ((i < 6) != (samples[i].packet->timestamp < mpds::utils::Fraction(6, 25)))
            throw std::runtime_error("reconfigured encoder reordered packets across boundary");
    }
    auto decoder = make_gstreamer_decoder({}, {}, test_schedule());
    for (auto& sample : samples)
        decoder->decode(std::move(sample));
    try {
        decoder->flush().get();
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("reconfigure decoder flush: ") + e.what());
    }
    std::vector<mpds::utils::Fraction> times;
    while (auto frame = decoder->try_receive())
        times.push_back(frame->timestamp);
    if (times.size() != 12)
        throw std::runtime_error("decoder discarded delayed frames at reconfiguration");
    for (int i = 0; i < 12; ++i)
        if (times[i] != mpds::utils::Fraction(i, 25))
            throw std::runtime_error("midstream reconfiguration changed decoded timestamps");
}

// Decoder state must survive repeated seeks and EOS,
// without losing frames or invalidating caller-owned output.
void test_typed_decoder_reuse() {
    using namespace mpds::codecs;
    std::ifstream file(std::string(MPDS_CONTAINER_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    const Bytes bytes(std::istreambuf_iterator<char>{file}, {});
    io->write_at(0, bytes);
    MP4Container container(io);
    const auto source = std::get<mpds::codecs::VideoConfig>(*container.read(1, 0).config);
    const auto timescale = container.tracks().at(1).timescale;
    if (!is_avc_codec(source.codec_id) || container.count_samples(1) < 3)
        throw std::runtime_error("typed reuse test requires a multi-frame AVC fixture");

    auto make_decoder = [] {
        auto pipeline = avc_decoder_pipeline(4);
        return detail::make_gstreamer_decoder(std::move(pipeline), test_schedule());
    };
    auto decode = [&](VideoDecoder& decoder) {
        std::vector<std::pair<mpds::utils::Fraction, Bytes>> frames;
        for (std::size_t i = 0; i < container.count_samples(1); ++i) {
            const auto sample = *container.read(1, i).packet;
            decoder.decode({
                .packet =
                    Packet{
                        .data = sample.data,
                        .timestamp = sample.timestamp,
                        .type =
                            sample.type == PacketType::Key ? PacketType::Key : PacketType::Delta,
                        .decode_timestamp = sample.decode_timestamp.value_or(sample.timestamp),
                    },
            });
        }
        decoder.flush().get();
        while (auto frame = decoder.try_receive())
            frames.emplace_back(frame->timestamp, mpds::test::image_bytes(frame->image));
        return frames;
    };

    auto fresh = make_decoder();
    fresh->decode({.config = source, .packet = std::nullopt});
    const auto reference = decode(*fresh);
    if (reference.size() != container.count_samples(1))
        throw std::runtime_error("reference direct decoder lost frames");
    fresh->close();

    auto decoder = make_decoder();
    std::shared_ptr<const mpds::Image> retained;
    for (int cycle = 0; cycle < 32; ++cycle) {
        decoder->decode({.config = source, .packet = std::nullopt});
        if (decode(*decoder) != reference)
            throw std::runtime_error("typed direct decoder reuse changed frame pixels/PTS");
        decoder->reset();
        decoder->decode({.config = source, .packet = std::nullopt});
        const auto sample = *container.read(1, 0).packet;
        decoder->decode({
            .packet =
                Packet{
                    .data = sample.data,
                    .timestamp = sample.timestamp,
                    .type = PacketType::Key,
                    .decode_timestamp = sample.decode_timestamp.value_or(sample.timestamp),
                },
        });
        decoder->flush().get();
        auto frame = decoder->try_receive();
        const auto& [expected_timestamp, expected_pixels] = reference.front();
        if (!frame || frame->timestamp != expected_timestamp ||
            mpds::test::image_bytes(frame->image) != expected_pixels)
            throw std::runtime_error("typed direct decoder reset lost first frame");
        if (cycle == 0)
            retained = frame->image;
    }
    decoder->close();
    const auto& [expected_timestamp, expected_pixels] = reference.front();
    if (!retained || mpds::test::image_bytes(*retained) != expected_pixels)
        throw std::runtime_error("native frame owner did not survive decoder destruction");
}

// A rewound decoder must not be retained when the subsequent configuration
// selects a different codec.
void test_reset_changes_decoder_codec() {
    auto* factory = gst_element_factory_find("avdec_h265");
    if (!factory)
        return;
    gst_object_unref(factory);
    auto decoder = mpds::codecs::make_gstreamer_decoder({}, {}, test_schedule());
    decoder->decode({
        .config = mpds::codecs::VideoConfig{.codec_id = "avc1.4d001f"},
        .packet = std::nullopt,
    });
    decoder->reset();
    decoder->decode({
        .config = mpds::codecs::VideoConfig{.codec_id = "hvc1.1.6.L93.B0"},
        .packet = std::nullopt,
    });
    if (decoder->state() != mpds::codecs::CodecState::Configured)
        throw std::runtime_error("reset did not configure the new decoder codec");
    decoder->close();
}

void test_jpeg_rfc6381_codec() {
    gst_init(nullptr, nullptr);
    auto* encoder_factory = gst_element_factory_find("jpegenc");
    auto* decoder_factory = gst_element_factory_find("jpegdec");
    if (!encoder_factory || !decoder_factory) {
        if (encoder_factory)
            gst_object_unref(encoder_factory);
        if (decoder_factory)
            gst_object_unref(decoder_factory);
        return;
    }
    gst_object_unref(encoder_factory);
    gst_object_unref(decoder_factory);

    auto make_image = [] { return mpds::test::image_from_luma(64, 64, mpds::Bytes(64 * 64, 96)); };

    auto encoder = mpds::codecs::make_gstreamer_encoder({}, {}, test_schedule());
    encoder->configure({.codec_id = "mp4v.6C", .width = 64, .height = 64});
    encoder->encode({
        .image = make_image(),
        .timestamp = mpds::utils::Fraction(0, 25),
    });
    encoder->flush().get();
    auto encoded = encoder->try_receive();
    if (!encoded || !encoded->config || !encoded->packet || encoded->config->codec_id != "mp4v.6C")
        throw std::runtime_error("GStreamer JPEG encoder did not preserve mp4v.6C");

    auto decoder = mpds::codecs::make_gstreamer_decoder({}, {}, test_schedule());
    decoder->decode({.config = encoded->config, .packet = encoded->packet});
    decoder->flush().get();
    auto decoded = decoder->try_receive();
    if (!decoded || !decoded->image || decoded->image->width() != 64 ||
        decoded->image->height() != 64)
        throw std::runtime_error("GStreamer did not decode the mp4v.6C JPEG configuration");
}

void test_avc3_sample_entry_from_caps() {
    auto* x264 = gst_element_factory_find("x264enc");
    auto* parser = gst_element_factory_find("h264parse");
    if (x264)
        gst_object_unref(x264);
    if (parser)
        gst_object_unref(parser);
    if (!x264 || !parser)
        return;

    auto pipeline = encoder_pipeline(0, 12);
    pipeline.output_caps = encoded_caps("video/x-h264", "avc3");
    auto encoder = mpds::test::make_gstreamer_codec(std::move(pipeline));
    for (int i = 0; i < 8; ++i)
        encoder->submit({mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(16 * i)),
                         mpds::utils::Fraction(i, 25), std::nullopt, mpds::utils::Fraction(1, 25),
                         true});

    encoder->finish();
    const auto packets = collect(*encoder);
    const auto config = encoder->output_config();
    if (packets.size() != 8 || !config.codec_id.starts_with("avc3.") ||
        config.codec_privdata.empty() || !is_length_prefixed_nal(packets.front().data))
        throw std::runtime_error("negotiated AVC3 sample-entry identity was lost");
}

void test_native_image_output() {
    std::ifstream file(std::string(MPDS_CONTAINER_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    const mpds::Bytes bytes(std::istreambuf_iterator<char>{file}, {});
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    io->write_at(0, bytes);
    mpds::container::MP4Container container(io);
    const auto source = std::get<mpds::codecs::VideoConfig>(*container.read(1, 0).config);
    const auto timescale = container.tracks().at(1).timescale;

    auto decode = [&](const char* format, bool images) {
        auto config = decoder_pipeline();
        config.output_caps->strings = {{"format", format}};
        config.image_output = images;
        auto codec = mpds::test::make_gstreamer_codec(std::move(config));
        codec->configure(source);

        for (std::size_t i = 0; i < container.count_samples(1); ++i) {
            const auto sample = *container.read(1, i).packet;
            codec->submit({
                .data = sample.data,
                .pts = sample.timestamp,
                .dts = sample.decode_timestamp.value_or(sample.timestamp),
                .keyframe = sample.type == mpds::PacketType::Key,
            });
        }

        codec->finish();
        auto frames = collect(*codec);
        codec.reset(); // All images must outlive the decoder and its GstPipeline.
        return frames;
    };

    const auto reference = decode("RGB", false);
    if (reference.empty())
        throw std::runtime_error("native Image test lacks reference frames");

    for (const char* format : {"RGB", "GRAY8"}) {
        auto frames = decode(format, true);
        if (frames.size() != reference.size())
            throw std::runtime_error("native Image decode lost frames");

        for (std::size_t i = 0; i < frames.size(); ++i) {
            const auto& frame = frames[i];
            if (!frame.image || !frame.data.empty() || frame.pts != reference[i].pts)
                throw std::runtime_error("native Image output contract mismatch");
            const auto& image = *frame.image;
            const bool gray = std::string_view(format) == "GRAY8";
            if (image.pixel_format() != (gray ? mpds::PixelFormat::L : mpds::PixelFormat::RGB))
                throw std::runtime_error("decoded Image mode mismatch");
            const auto mapped = image.tensor();
            const auto expected_shape =
                gray ? std::vector<std::size_t>{image.height(), image.width()}
                     : std::vector<std::size_t>{image.height(), image.width(), 3};
            const auto& view = mapped.view();
            if (view.dtype.code != kDLUInt || view.dtype.bits != 8 ||
                view.device.device_type != kDLCPU || view.ndim != int(expected_shape.size()) ||
                !std::equal(expected_shape.begin(), expected_shape.end(), view.shape) || !view.data)
                throw std::runtime_error("native decoded Image tensor mapping is invalid");
            if (mpds::test::image_bytes(image).size() !=
                static_cast<std::size_t>(image.width()) * image.height() * (gray ? 1u : 3u))
                throw std::runtime_error("decoded Image has invalid packed dimensions");
            if (!gray && mpds::test::image_bytes(image) != reference[i].data)
                throw std::runtime_error("RGB Image differs from materialized reference");
        }
        // The Tensor owns its mapping independently of the Image and decoder.
        const auto survivor = frames.front().image->tensor();
        frames.clear();
        if (!survivor.view().data || !survivor.view().shape[0])
            throw std::runtime_error("mapped Tensor did not retain frame storage");
        const auto* mapped_pixel =
            static_cast<const std::uint8_t*>(survivor.view().data) + survivor.view().byte_offset;
        if (std::string_view(format) == "RGB" && *mapped_pixel != reference.front().data.front())
            throw std::runtime_error("mapped Tensor pixels changed after decoder teardown");
    }
}

void test_native_padded_image_input() {
    constexpr std::size_t width = 66;
    constexpr std::size_t height = 34;
    auto config = encoder_pipeline(0, 12);
    config.input_caps.integers = {{"width", width}, {"height", height}};

    auto encoder = mpds::test::make_gstreamer_codec(std::move(config));
    const std::size_t pitch = 208;
    for (int i = 0; i < 8; ++i) {
        mpds::Bytes storage(pitch * height, 0xe7);
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x) {
                const auto pixel = static_cast<std::uint8_t>(i * 8 + x + 3 * y);
                std::fill_n(storage.data() + y * pitch + 3 * x, 3, pixel);
            }
        mpds::test::MediaBuffer input;
        input.pts = mpds::utils::Fraction(i, 25);
        input.duration = mpds::utils::Fraction(1, 25);
        input.image = std::make_shared<mpds::TensorImage>(
            width, height, mpds::PixelFormat::RGB, mpds::Buffer::from_vector(std::move(storage)),
            pitch);
        encoder->submit(std::move(input));
    }

    encoder->finish();
    auto packets = collect(*encoder);
    if (packets.size() != 8)
        throw std::runtime_error("native strided Image encoder lost packets");

    const auto format = encoder->output_config();
    if (format.width != width || format.height != height)
        throw std::runtime_error("strided Image encoder negotiated incorrect geometry");

    auto decoder_config = avc_decoder_pipeline();
    decoder_config.image_output = true;
    auto decoder = mpds::test::make_gstreamer_codec(std::move(decoder_config));
    decoder->configure(format);
    for (auto& packet : packets) {
        decoder->submit(std::move(packet));
    }
    decoder->finish();
    const auto decoded = collect(*decoder);
    if (decoded.size() != 8)
        throw std::runtime_error("native strided Image input did not decode completely");
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        const auto& frame = decoded[i];
        if (!frame.image || frame.image->width() != width || frame.image->height() != height ||
            frame.image->pixel_format() != mpds::PixelFormat::RGB || !frame.data.empty())
            throw std::runtime_error("strided Image round-trip returned incorrect geometry");

        // The encoder input was a noncontiguous Image with visible pixels
        // followed by padding sentinels. Check the decoded luma independently
        // of the native decoder's own row alignment.
        const auto pixels = mpds::test::image_bytes(frame.image);
        const auto* row = pixels.data() + 10 * width * 3;
        const auto expected = static_cast<int>(i * 8 + 10 + 3 * 10);
        if (std::abs(static_cast<int>(row[30]) - expected) > 25)
            throw std::runtime_error("native strided Image input corrupted visible pixels");
    }
}

// Advanced encoder-side raw format is independent of the Image pixel format.
void test_native_nv12_input() {
    using namespace mpds::codecs;
    for (const auto* raw : {"I420", "NV12"}) {
        auto encoder = make_gstreamer_encoder(
            "x264enc", {.properties = {{"bframes", "0"}}, .pixel_format = raw}, test_schedule());
        encoder->configure({.codec_id = "", .width = 64, .height = 64});
        for (int i = 0; i < 8; ++i)
            encoder->encode({
                .image = mpds::test::image_from_luma(64, 64, mpds::Bytes(64 * 64, i * 11)),
                .timestamp = mpds::utils::Fraction(i, 25),
            });
        encoder->flush().get();
        std::vector<VideoSample> samples;
        while (auto sample = encoder->try_receive())
            samples.push_back(std::move(*sample));
        if (samples.size() != 8 || !samples[0].config)
            throw std::runtime_error("requested YUV420 encoder input failed");
        auto decoder = make_gstreamer_decoder({}, {}, test_schedule());
        for (auto& sample : samples)
            decoder->decode(std::move(sample));
        decoder->flush().get();
        int received = 0;
        while (auto frame = decoder->try_receive()) {
            if (!frame->image || frame->image->pixel_format() != mpds::PixelFormat::RGB)
                throw std::runtime_error("decoder did not return RGB logical Image");
            ++received;
        }
        if (received != 8)
            throw std::runtime_error("YUV420 encoder output did not round-trip");
    }
}

void test_native_planar_images() {
    using namespace mpds::codecs;
    // Non-4-byte-aligned chroma strides exercise native GstVideoMeta layouts.
    constexpr std::uint32_t width = 66, height = 34;
    for (const auto format : {mpds::PixelFormat::YUV420P, mpds::PixelFormat::NV12}) {
        auto encoder = make_gstreamer_encoder(
            "x264enc",
            {.properties = {{"bframes", "0"}},
             .pixel_format = format == mpds::PixelFormat::YUV420P ? "I420" : "NV12"},
            test_schedule());
        encoder->configure(
            {.codec_id = "", .width = width, .height = height, .input_pixel_format = format});
        for (int i = 0; i < 4; ++i) {
            mpds::Bytes pixels(width * height * 3 / 2, 128);
            std::fill_n(pixels.begin(), width * height, 30 + i * 30);
            auto image = mpds::test::native_planar_image(width, height, format, std::move(pixels));
            encoder->encode({
                .image = std::move(image),
                .timestamp = mpds::utils::Fraction(i, 25),
            });
        }
        encoder->flush().get();
        auto decoder = make_gstreamer_decoder({}, {}, test_schedule());
        decoder->set_output_pixel_format(format);
        int submitted = 0;
        while (auto sample = encoder->try_receive()) {
            decoder->decode(std::move(*sample));
            ++submitted;
        }
        if (submitted != 4)
            throw std::runtime_error("native planar encoder lost samples");
        decoder->flush().get();
        std::vector<VideoFrame> frames;
        while (auto frame = decoder->try_receive())
            frames.push_back(std::move(*frame));
        decoder->close();
        if (frames.size() != 4)
            throw std::runtime_error("native planar decoder lost frames");
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const auto& image = frames[i].image;
            if (!image || image->pixel_format() != format || image->width() != width ||
                image->height() != height)
                throw std::runtime_error("decoded planar Image has wrong format/dimensions");
            if (!image || image->pixel_format() != format || image->width() != width ||
                image->height() != height)
                throw std::runtime_error("decoded planar Image has wrong format/dimensions");
            const auto tensor = image->tensor();
            const auto& view = tensor.view();
            if (view.ndim != 3 || view.shape[0] != height || view.shape[1] != width ||
                view.shape[2] != 3 || view.device.device_type != kDLCPU)
                throw std::runtime_error("native planar frame conversion is not RGB24");
            const auto bytes = mpds::test::image_bytes(image);
            if (bytes.size() != width * height * 3 / 2 ||
                std::abs(int(bytes.front()) - (30 + static_cast<int>(i) * 30)) > 12)
                throw std::runtime_error("decoded planar image pixels mismatch");
        }

        // Re-encode native decoded GstSamples after their decoder is closed.
        // This must keep frame ownership without routing through Tensor or
        // copying the pixel planes into a new CPU Image.
        auto passthrough = make_gstreamer_encoder(
            "x264enc",
            {.properties = {{"bframes", "0"}},
             .pixel_format = format == mpds::PixelFormat::YUV420P ? "I420" : "NV12"},
            test_schedule());
        passthrough->configure(
            {.codec_id = "", .width = width, .height = height, .input_pixel_format = format});
        for (std::size_t i = 0; i < frames.size(); ++i)
            passthrough->encode({
                .image = frames[i].image,
                .timestamp = mpds::utils::Fraction(i, 25),
            });
        passthrough->flush().get();
        int repacked = 0;
        while (auto sample = passthrough->try_receive()) {
            if (!sample->packet)
                throw std::runtime_error("native frame passthrough produced no packet");
            ++repacked;
        }
        if (repacked != 4)
            throw std::runtime_error("native frame passthrough dropped encoded pictures");
        passthrough->close();
    }
}

void test_mp4_decoder_bridge(bool minimal = false, int workers = 0) {
    std::ifstream file(std::string(MPDS_CONTAINER_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    if (!file)
        throw std::runtime_error("MP4 codec fixture missing");
    const mpds::Bytes bytes(std::istreambuf_iterator<char>{file}, {});
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    io->write_at(0, bytes);
    mpds::container::MP4Container container(io);
    const auto track = container.tracks().at(1);
    const auto stored = std::get<mpds::codecs::VideoConfig>(*container.read(1, 0).config);
    {
        auto incompatible = avc_decoder_pipeline();
        incompatible.input_caps.strings = {{"stream-format", "byte-stream"}, {"alignment", "au"}};
        auto decoder = mpds::test::make_gstreamer_codec(std::move(incompatible));
        bool rejected = false;
        try {
            decoder->configure(stored);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("GStreamer accepted incompatible MP4 packet format");
    }
    auto decoder = mpds::test::make_gstreamer_codec(minimal ? avc_decoder_pipeline(workers)
                                                            : decoder_pipeline());
    decoder->configure(stored);
    for (std::size_t i = 0; i < container.count_samples(1); ++i) {
        auto sample = *container.read(1, i).packet;
        auto payload = std::move(sample.data);
        const auto pts = sample.timestamp;
        const auto dts = sample.decode_timestamp.value();
        decoder->submit({
            .data = std::move(payload),
            .pts = pts,
            .dts = dts,
            .keyframe = sample.type == mpds::PacketType::Key,
        });
    }
    decoder->finish();
    const auto frames = collect(*decoder);
    if (frames.size() != container.count_samples(1))
        throw std::runtime_error("MP4 codec bridge lost H.264 frames");
    for (std::size_t i = 1; i < frames.size(); ++i)
        if (frames[i].pts < frames[i - 1].pts)
            throw std::runtime_error("MP4 decoder output not in presentation order");
}

void test_dataset_codec_read(std::size_t track_index, mpds::test::Pipeline pipeline) {
    std::ifstream file(std::string(MPDS_CONTAINER_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    const mpds::Bytes bytes(std::istreambuf_iterator<char>{file}, {});
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    io->write_at(0, bytes);
    auto container = std::make_shared<mpds::container::MP4Container>(io);
    const auto timescale = container->tracks().at(track_index).timescale;
    const auto times = container->presentation_times(track_index);
    mpds::test::DatasetFixture dataset(container);
    dataset
        .attach_codec("video", track_index,
                      std::shared_ptr<mpds::test::CodecCollector>(
                          mpds::test::make_gstreamer_codec(std::move(pipeline))))
        .get();
    for (const auto i : {std::size_t{4}, std::size_t{8}, std::size_t{2}, times.size() - 1}) {
        const mpds::Timestamp timestamp = times.at(i);
        const auto row = dataset.read(timestamp).get();
        if (mpds::test::image_bytes(row.at("video")).empty())
            throw std::runtime_error("Dataset codec decode returned empty frame");
    }
    dataset.close().get();
}

// Independent RGB oracle: the MP4 fixture contains VFR H.264 with
// three B-frames and open GOPs. Its presentation-order raw output is decoded
// by the FFmpeg command-line decoder, not by MPDS or GStreamer. Exercise
// arbitrary seeks through Dataset and compare logical RGB pixels.
void test_direct_ffmpeg_reference(const std::string& filename = std::string(MPDS_CONTAINER_FIXTURE_DIR) +
                                                                "/multi_codec.mp4",
                                  std::size_t track_index = 1, int random_queries = 80) {
#ifdef MPDS_TEST_FFMPEG
    const std::string command = std::string("\"") + MPDS_TEST_FFMPEG +
                                "\" -nostdin -hide_banner -loglevel error -i \"" + filename +
                                "\" -map 0:" + std::to_string(track_index) +
                                " -fps_mode passthrough -pix_fmt rgb24 -f rawvideo -";
    FILE* raw = popen(command.c_str(), "r");
    if (!raw)
        throw std::runtime_error("could not start independent FFmpeg reference decoder");
    mpds::Bytes bytes;
    std::array<std::uint8_t, 8192> chunk{};
    while (const auto n = std::fread(chunk.data(), 1, chunk.size(), raw))
        bytes.insert(bytes.end(), chunk.begin(), chunk.begin() + n);
    if (pclose(raw) != 0)
        throw std::runtime_error("independent FFmpeg decoding failed");

    std::ifstream file(filename, std::ios::binary);
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    const mpds::Bytes mp4(std::istreambuf_iterator<char>{file}, {});
    io->write_at(0, mp4);
    auto storage = std::make_shared<mpds::container::MP4Container>(io);
    const auto ticks = storage->presentation_times(track_index);
    const auto format = std::get<mpds::codecs::VideoConfig>(*storage->read(track_index, 0).config);
    const std::size_t frame_size = format.width * format.height * 3;
    if (ticks.size() < 12 || bytes.size() != ticks.size() * frame_size)
        throw std::runtime_error("independent FFmpeg reference is incomplete");

    {
        // Use independent container readers for independent codec sessions;
        // this also tests reopen behavior without sharing a GPAC cursor.
        auto session_storage = std::make_shared<mpds::container::MP4Container>(io);
        mpds::test::DatasetFixture dataset(session_storage);
        auto pipeline = avc_decoder_pipeline(4);
        dataset
            .attach_codec("video", track_index,
                          std::shared_ptr<mpds::test::CodecCollector>(
                              mpds::test::make_gstreamer_codec(std::move(pipeline))))
            .get();
        auto verify = [&](std::size_t i) {
            const auto timestamp = ticks.at(i);
            const auto row = dataset.read(timestamp).get();
            if (!row.contains("video"))
                throw std::runtime_error("missing reference frame " + std::to_string(i));
            const auto pixels = mpds::test::image_bytes(row.at("video"));
            const auto expected = bytes.begin() + i * frame_size;
            std::uint64_t total_delta = 0;
            int max_delta = 0;
            for (std::size_t j = 0; j < std::min(pixels.size(), frame_size); ++j) {
                const int delta = std::abs(static_cast<int>(pixels[j]) - expected[j]);
                total_delta += delta;
                max_delta = std::max(max_delta, delta);
            }
            // RGB conversion is performed by different native libraries in
            // FFmpeg and GStreamer; compare within a bounded color error,
            // while still detecting wrong-frame seeking and major corruption.
            if (pixels.size() != frame_size || total_delta > frame_size * 9 || max_delta > 50) {
                const auto diff = total_delta;
                std::size_t closest = 0, best = frame_size + 1;
                for (std::size_t f = 0; f < ticks.size(); ++f) {
                    const auto reference = bytes.begin() + f * frame_size;
                    std::size_t mismatches = 0;
                    for (std::size_t j = 0; j < std::min(pixels.size(), frame_size); ++j)
                        mismatches += pixels[j] != reference[j];
                    mismatches += pixels.size() > frame_size ? pixels.size() - frame_size
                                                             : frame_size - pixels.size();
                    if (mismatches < best) {
                        best = mismatches;
                        closest = f;
                    }
                }
                throw std::runtime_error(
                    "direct H.264 seek differs from FFmpeg reference at frame " +
                    std::to_string(i) + ", total RGB delta=" + std::to_string(diff) +
                    ", mean delta=" + std::to_string(double(diff) / frame_size) + ", max delta=" +
                    std::to_string(max_delta) + ", closest frame=" + std::to_string(closest));
            }
        };
        // Read in forward order, then cross open-GOP boundaries backward and
        // forward, duplicate frames, seek after EOS, and repeat transitions.
        for (std::size_t i = 0; i < ticks.size(); ++i)
            verify(i);
        for (std::size_t i : {12, 0, 11, 1, 9, 2, 12, 12, 5, 0, 10, 3})
            verify(i);
        std::mt19937 rng(0x44f0ad10);
        std::uniform_int_distribution<std::size_t> pick(0, ticks.size() - 1);
        for (int repeat = 0; repeat < random_queries; ++repeat)
            verify(pick(rng));
        dataset.close().get();
    }
#endif
}

void test_direct_generated_h264_reference() {
#if defined(MPDS_TEST_FFMPEG) && defined(__unix__)
    // Generate VFR/open-GOP fixtures only for this native test. The 4K
    // case is opt-in to keep regular CI memory and duration bounded.
    struct Case {
        const char* input;
        int gop;
        int queries;
    };

    std::vector<Case> cases{
        {.input = "testsrc2=size=1280x720:rate=30:duration=1.5", .gop = 24, .queries = 24},
        {.input = "testsrc2=size=1920x1080:rate=30000/1001:duration=1.3", .gop = 28, .queries = 18},
    };
    if (std::getenv("MPDS_TEST_4K"))
        cases.push_back({
            .input = "testsrc2=size=3840x2160:rate=30:duration=0.7",
            .gop = 16,
            .queries = 8,
        });
    for (const auto& item : cases) {
        char path[] = "/tmp/mpds-direct-h264-XXXXXX";
        const int fd = mkstemp(path);
        if (fd < 0)
            throw std::runtime_error("could not create temporary H264 fixture");
        close(fd);

        class Cleanup {
          public:
            std::string path;

            ~Cleanup() {
                std::remove(path.c_str());
            }
        } cleanup{path};

        const auto gop = std::to_string(item.gop);
        const std::string command =
            std::string("\"") + MPDS_TEST_FFMPEG +
            "\" -nostdin -hide_banner -loglevel error -f lavfi -i '" + item.input +
            "' -vf 'select=not(eq(mod(n\\,7)\\,2))' -fps_mode vfr -an -c:v libx264 "
            "-preset veryfast -g " +
            gop +
            " -bf 4 "
            "-x264-params 'open-gop=1:keyint=" +
            gop + ":min-keyint=" + gop + ":scenecut=0' -pix_fmt yuv420p -f mp4 -y \"" + path + "\"";
        if (std::system(command.c_str()) != 0)
            throw std::runtime_error("could not create high-resolution H264 reference fixture");
        test_direct_ffmpeg_reference(path, 0, item.queries);
    }
#endif
}

void test_dataset_h264_write(int bframes, int first_frame = 0, bool minimal = false,
                             int workers = 0) {
    auto file = std::make_shared<mpds::utils::MemoryFile>();
    constexpr int frames = 12;
    {
        mpds::test::DatasetFixture dataset(file, mpds::container::MP4Container::Mode::Write);
        mpds::container::TrackInfo track;
        track.timescale = 30000;
        // Dimensions arrive with the negotiated encoder parameters.
        dataset
            .add_track("camera", track,
                       std::shared_ptr<mpds::test::CodecCollector>(
                           mpds::test::make_gstreamer_codec(encoder_pipeline(bframes, 30))))
            .get();
        for (int i = 0; i < frames; ++i)
            dataset
                .write(mpds::Timestamp(i + first_frame, 25),
                       {{"camera",
                         mpds::test::image_from_luma(
                             64, 64,
                             mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 17)))}})
                .get();
        dataset.close().get();
    }
    mpds::container::MP4Container check(file);
    const auto video = std::get<mpds::codecs::VideoConfig>(*check.read(0, 0).config);
    if (check.count_samples(0) != frames || !is_avc_codec(video.codec_id) || video.width != 64 ||
        video.height != 64)
        throw std::runtime_error("Dataset deferred H264 track creation failed");
    const auto times = check.presentation_times(0);
    for (std::size_t i = 0; i < times.size(); ++i)
        if (times[i].ticks_exact(check.tracks()[0].timescale) !=
            (static_cast<std::int64_t>(i) + first_frame) * 1200)
            throw std::runtime_error("Dataset encoded H264 PTS changed at frame " +
                                     std::to_string(i) + " bframes=" + std::to_string(bframes));
    if (bframes > 0 && first_frame == 0 &&
        check.read(0, 0).packet->decode_timestamp.value() >= mpds::utils::Fraction{})
        throw std::runtime_error("B-frame initial negative DTS was not preserved");
    bool reordered = false;
    auto decoder = mpds::test::make_gstreamer_codec(minimal ? avc_decoder_pipeline(workers)
                                                            : decoder_pipeline());
    const auto stored = std::get<mpds::codecs::VideoConfig>(*check.read(0, 0).config);
    decoder->configure(stored);
    for (std::size_t i = 0; i < check.count_samples(0); ++i) {
        auto sample = *check.read(0, i).packet;
        reordered |= sample.decode_timestamp.has_value() &&
                     sample.timestamp != sample.decode_timestamp.value();
        decoder->submit({
            .data = sample.data,
            .pts = sample.timestamp,
            .dts = sample.decode_timestamp.value_or(sample.timestamp),
            .keyframe = sample.type == mpds::PacketType::Key,
        });
    }
    if (bframes > 0 && !reordered)
        throw std::runtime_error("MP4 encoder did not preserve B-frame reordering");
    decoder->finish();
    if (collect(*decoder).size() != frames)
        throw std::runtime_error("MP4 encoder output could not be decoded");
    auto reopened = std::make_shared<mpds::container::MP4Container>(file);
    mpds::test::DatasetFixture reader(reopened);
    reader
        .attach_codec("camera", 0,
                      std::shared_ptr<mpds::test::CodecCollector>(mpds::test::make_gstreamer_codec(
                          minimal ? avc_decoder_pipeline(workers) : decoder_pipeline())))
        .get();
    auto check_frame = [&](int i) {
        const auto row = reader.read(mpds::Timestamp(i + first_frame, 25)).get();
        const auto pixels = mpds::test::image_bytes(row.at("camera"));
        if (pixels.size() != 64 * 64 * 3 ||
            std::abs(static_cast<int>(pixels.front()) - i * 17) > 24)
            throw std::runtime_error("Dataset encoded H264 cannot be read at submitted time");
    };
    for (int i = 0; i < frames; ++i)
        check_frame(i);
    for (int i : {frames - 1, 0, 4, 1, 8, frames - 2})
        check_frame(i);
    reader.close().get();
}

// The native typed video codec encoder accepts owning Image planes, without
// Dataset/MPEG container logic participating in raw-frame negotiation.
void test_typed_image_encoder() {
    auto encoder = mpds::test::make_gstreamer_codec(encoder_pipeline(2, 12));
    for (int i = 0; i < 12; ++i) {
        mpds::Bytes pixels(64 * 64 * 3 / 2, 128);
        std::fill(pixels.begin(), pixels.begin() + 64 * 64, static_cast<std::uint8_t>(i * 12));
        mpds::test::MediaBuffer input;
        input.image = mpds::test::image_from_luma(64, 64, std::move(pixels));
        input.pts = mpds::utils::Fraction(i, 25);
        input.duration = N(40'000'000);
        encoder->submit(std::move(input));
    }
    encoder->finish();
    const auto packets = collect(*encoder);
    if (packets.size() != 12)
        throw std::runtime_error("typed Image encoder lost frames");
    const auto params = encoder->output_config();
    if (!is_avc_codec(params.codec_id))
        throw std::runtime_error("typed Image H.264 output negotiation failed");
    auto decoder = mpds::test::make_gstreamer_codec(decoder_pipeline());
    decoder->configure(params);
    for (const auto& packet : packets)
        decoder->submit({
            .data = packet.data,
            .pts = packet.pts,
            .dts = packet.dts,
            .duration = packet.duration,
            .keyframe = packet.keyframe,
        });
    decoder->finish();
    if (collect(*decoder).size() != 12)
        throw std::runtime_error("typed Image encoder output was not decodable");
}

// Distinct AVC parameter sets must cause renegotiation, while identical
// parameter sets should retain the initialized decoder across resets.
void test_direct_codec_reconfigure() {
    constexpr int frames = 12;
    auto make_file = [](int bframes) {
        auto file = std::make_shared<mpds::utils::MemoryFile>();
        mpds::test::DatasetFixture dataset(file, mpds::container::MP4Container::Mode::Write);
        mpds::container::TrackInfo track;
        track.timescale = 30000;
        dataset
            .add_track("camera", track,
                       std::shared_ptr<mpds::test::CodecCollector>(
                           mpds::test::make_gstreamer_codec(encoder_pipeline(bframes, 12))))
            .get();
        for (int i = 0; i < frames; ++i)
            dataset
                .write(mpds::Timestamp(i, 25),
                       {{"camera",
                         mpds::test::image_from_luma(
                             64, 64,
                             mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 17)))}})
                .get();
        dataset.close().get();
        return file;
    };
    mpds::container::MP4Container a(make_file(0)), b(make_file(2));
    const auto a_codec = std::get<mpds::codecs::VideoConfig>(*a.read(0, 0).config);
    const auto b_codec = std::get<mpds::codecs::VideoConfig>(*b.read(0, 0).config);
    if (a_codec.codec_privdata.empty() || b_codec.codec_privdata.empty() ||
        a_codec.codec_privdata == b_codec.codec_privdata)
        throw std::runtime_error("direct codec test lacks distinct AVC headers");
    auto codec = mpds::test::make_gstreamer_codec(avc_decoder_pipeline(4));
    std::vector<mpds::test::MediaBuffer> reference;
    for (auto* input : {&a, &b, &a, &b}) {
        codec->reset();
        const auto stored = std::get<mpds::codecs::VideoConfig>(*input->read(0, 0).config);
        codec->configure(stored);
        for (std::size_t i = 0; i < input->count_samples(0); ++i) {
            const auto sample = *input->read(0, i).packet;
            codec->submit({
                .data = sample.data,
                .pts = sample.timestamp,
                .dts = sample.decode_timestamp.value_or(sample.timestamp),
                .keyframe = sample.type == mpds::PacketType::Key,
            });
        }
        codec->finish();
        const auto output = collect(*codec);
        if (output.size() != frames)
            throw std::runtime_error("direct codec reconfiguration lost frames");
        for (int i = 0; i < frames; ++i)
            if (output[i].pts != mpds::utils::Fraction(i, 25) ||
                output[i].data.size() != 64 * 64 * 3 ||
                std::abs(int(output[i].data.front()) - i * 17) > 24)
                throw std::runtime_error("direct codec reconfiguration decoded stale frame");
        if (input == &b)
            reference = output;
    }

    // The decoder must still process all pre-target compressed pictures,
    // but the caller can ask it not to materialize their pixel buffers.
    // B-frames and repeated reset/renegotiation must preserve exact PTS and
    // frame bytes. Never silently skip an output at the requested timestamp.
    codec->reset();
    codec->configure(b_codec);
    constexpr int first = 8;
    std::vector<bool> seen(frames, false);
    auto accept_filtered = [&](const mpds::test::MediaBuffer& frame) {
        if (frame.pts < mpds::utils::Fraction(first, 25))
            throw std::runtime_error("filtered decode emitted an unwanted earlier frame");
        const auto index = static_cast<int>(frame.pts.ticks_exact(25));
        if (index >= frames || seen[index] || frame.data != reference[index].data)
            throw std::runtime_error("filtered decode changed a retained picture");
        seen[index] = true;
    };

    for (std::size_t i = 0; i < b.count_samples(0); ++i) {
        const auto sample = *b.read(0, i).packet;
        codec->submit({
            .data = sample.data,
            .pts = sample.timestamp,
            .dts = sample.decode_timestamp.value_or(sample.timestamp),
            .keyframe = sample.type == mpds::PacketType::Key,
        });
        while (auto frame = codec->drain_at_or_after(mpds::utils::Fraction(first, 25)))
            accept_filtered(*frame);
    }
    codec->finish();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!codec->drained()) {
        while (auto frame = codec->drain_at_or_after(mpds::utils::Fraction(first, 25)))
            accept_filtered(*frame);
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("filtered decoder EOS timeout");
    }
    for (int i = 0; i < frames; ++i)
        if (seen[i] != (i >= first))
            throw std::runtime_error("filtered decoder lost or duplicated a retained frame");

    // A public VideoDecoder must also renegotiate a changed AVC description
    // on a retained pipeline; the private transport test above is insufficient.
    auto typed = mpds::codecs::detail::make_gstreamer_decoder(avc_decoder_pipeline(4), test_schedule());
    for (auto* source : {&a, &b, &a, &b}) {
        const auto parameters = std::get<mpds::codecs::VideoConfig>(*source->read(0, 0).config);
        typed->decode({.config = parameters, .packet = std::nullopt});
        for (std::size_t i = 0; i < source->count_samples(0); ++i) {
            const auto sample = *source->read(0, i).packet;
            typed->decode({
                .packet =
                    mpds::Packet{
                        .data = sample.data,
                        .timestamp = sample.timestamp,
                        .type = sample.type,
                        .decode_timestamp = sample.decode_timestamp.value_or(sample.timestamp),
                    },
            });
        }
        typed->flush().get();
        int count = 0;
        while (auto frame = typed->try_receive()) {
            const auto timestamp = mpds::utils::Fraction(count, 25);
            const auto pixels = mpds::test::image_bytes(frame->image);
            if (frame->timestamp != timestamp || pixels.size() != 64 * 64 * 3 ||
                std::abs(int(pixels.front()) - count * 17) > 24 ||
                (source == &b && pixels != reference[count].data))
                throw std::runtime_error("typed decoder changed pixels on AVC renegotiation");
            ++count;
        }
        if (count != frames)
            throw std::runtime_error("typed AVC renegotiation lost frames");
    }
}

void test_dataset_two_h264_tracks(bool minimal = false, int workers = 0) {
    constexpr int frames = 32, rear_origin = 5;
    auto file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::test::DatasetFixture writer(
            file, mpds::container::MP4Container::Mode::Write, [](std::string_view name) {
                const auto front = name == "front";
                return std::shared_ptr<mpds::test::CodecCollector>(mpds::test::make_gstreamer_codec(
                    encoder_pipeline(front ? 0 : 2, front ? 5 : 7)));
            });
        writer
            .set_spec(
                mpds::DatasetSpec{
                    .columns = {{"front",
                                 mpds::ImageSpec{.shape = std::vector<std::size_t>{64, 64, 3},
                                                 .pixel_format = mpds::PixelFormat::RGB}},
                                {"rear",
                                 mpds::ImageSpec{.shape = std::vector<std::size_t>{64, 64, 3},
                                                 .pixel_format = mpds::PixelFormat::RGB}}}},
                mpds::CreateOptions{
                    .column_options = {{"front", {.timescale = 30000}}, {"rear", {.timescale = 30000}}}})
            .get();
        for (int i = 0; i < frames; ++i) {
            mpds::Row row{
                {"front",
                 mpds::test::image_from_luma(
                     64, 64, mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 5)))}};
            if (i >= rear_origin)
                row.emplace("rear", mpds::test::image_from_luma(
                                        64, 64,
                                        mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(
                                                                         (i - rear_origin) * 7))));
            writer.write(mpds::Timestamp(i, 25), std::move(row)).get();
        }
        writer.close().get();
    }
    auto storage = std::make_shared<mpds::container::MP4Container>(file);
    if (storage->count_samples(0) != frames || storage->count_samples(1) != frames - rear_origin)
        throw std::runtime_error("two-track H264 sample counts differ from submitted rows");
    bool different_sync_boundaries = false;
    for (int i = rear_origin; i < frames; ++i)
        different_sync_boundaries |=
            storage->read(0, i).packet->type != storage->read(1, i - rear_origin).packet->type;
    if (!different_sync_boundaries)
        throw std::runtime_error("two-track H264 test lacks mismatched GOP boundaries");

    mpds::test::DatasetFixture reader(
        storage, [minimal, workers](std::string_view) {
            return std::shared_ptr<mpds::test::CodecCollector>(mpds::test::make_gstreamer_codec(
                minimal ? avc_decoder_pipeline(workers) : decoder_pipeline()));
        });
    auto verify = [&](const mpds::Row& row, int i) {
        const auto check = [&](const char* name, int marker) {
            const auto pixels = mpds::test::image_bytes(row.at(name));
            if (pixels.size() != 64 * 64 * 3 ||
                std::abs(static_cast<int>(pixels.front()) - marker) > 24)
                throw std::runtime_error(std::string("two-track H264 decode mismatch: ") + name +
                                         " at frame " + std::to_string(i));
        };
        check("front", i * 5);
        if (i < rear_origin) {
            if (row.contains("rear"))
                throw std::runtime_error("two-track H264 filled nonexistent rear frames");
        } else {
            check("rear", (i - rear_origin) * 7);
        }
    };
    for (int i = 0; i < frames; ++i)
        verify(reader.read(mpds::Timestamp(i, 25)).get(), i);
    std::mt19937 rng(0x544b5345);
    std::uniform_int_distribution<int> sample(0, frames - 1);
    for (int q = 0; q < 96; ++q) {
        const int i = sample(rng);
        verify(reader.read(mpds::Timestamp(i, 25)).get(), i);
        if (!reader.read(mpds::Timestamp(2 * i + 1, 50)).get().empty())
            throw std::runtime_error("two-track H264 exact read filled a gap");
        verify(reader.read(mpds::Timestamp(2 * i + 1, 50), std::nullopt, mpds::ReadMode::Previous)
                   .get(),
               i);
    }
    reader.close().get();
}

void test_decoder_caps_change() {
    // Distinct H.264 encoder configurations must actually renegotiate caps,
    // even though seeks within the same stream retain FFmpeg's worker pool.
    struct EncodedStream {
        mpds::codecs::VideoConfig parameters;
        std::vector<mpds::test::MediaBuffer> packets;
    };

    std::vector<EncodedStream> streams;
    for (const int bframes : {0, 2}) {
        auto encoder = mpds::test::make_gstreamer_codec(encoder_pipeline(bframes, 5 + bframes));
        for (int i = 0; i < 18; ++i) {
            const auto marker = static_cast<std::uint8_t>(i * 8 + bframes);
            encoder->submit({
                .data = mpds::Bytes(64 * 64 * 3 / 2, marker),
                .pts = mpds::utils::Fraction(i, 25),
                .duration = N(40'000'000),
            });
        }
        encoder->finish();
        auto packets = collect(*encoder);
        const auto parameters = encoder->output_config();
        if (parameters.codec_privdata.empty() || packets.size() != 18)
            throw std::runtime_error("direct H264 reconfiguration fixture could not be encoded");
        streams.push_back({
            .parameters = parameters,
            .packets = std::move(packets),
        });
    }
    if (streams[0].parameters.codec_privdata == streams[1].parameters.codec_privdata)
        throw std::runtime_error("direct H264 reconfiguration fixture has identical codec data");

    auto pipeline = avc_decoder_pipeline(4);
    auto decoder = mpds::test::make_gstreamer_codec(std::move(pipeline));
    for (int generation = 0; generation < 6; ++generation) {
        const auto& stream = streams[generation % 2];
        decoder->reset();
        decoder->configure(stream.parameters);
        for (const auto& packet : stream.packets)
            decoder->submit(packet);
        decoder->finish();
        const auto decoded = collect(*decoder);
        if (decoded.size() != stream.packets.size())
            throw std::runtime_error("direct H264 decoder lost frames after changing codec data");
        for (int i = 0; i < static_cast<int>(decoded.size()); ++i) {
            const auto& frame = decoded[i];
            if (frame.pts != mpds::utils::Fraction(i, 25) || frame.data.size() != 64 * 64 * 3 ||
                std::abs(static_cast<int>(frame.data.front()) - (i * 8 + (generation % 2) * 2)) >
                    24)
                throw std::runtime_error("direct H264 decoder leaked or misdecoded a generation");
        }
    }
    decoder->reset();
    decoder->configure(streams[0].parameters);
    decoder->finish();
    if (!collect(*decoder).empty())
        throw std::runtime_error("direct H264 EOS without input emitted stale frames");
}

void test_bframes() {
    gst_init(nullptr, nullptr);
    if (!gst_element_factory_find("x264enc") || !gst_element_factory_find("h264parse") ||
        !gst_element_factory_find("avdec_h264"))
        return;

    constexpr int width = 64;
    constexpr int height = 64;
    constexpr int frames = 12;
    const mpds::utils::Fraction period = N(40'000'000);

    auto encoder_config = encoder_pipeline(2, 30);
    encoder_config.elements[1].properties.emplace("byte-stream", "true");
    encoder_config.elements[2].properties.emplace("config-interval", "-1");
    encoder_config.output_caps = encoded_caps("video/x-h264", "byte-stream");
    auto encoder = mpds::test::make_gstreamer_codec(std::move(encoder_config));

    for (int i = 0; i < frames; ++i) {
        mpds::Bytes pixels(width * height * 3 / 2, static_cast<std::uint8_t>(i * 17));
        encoder->submit(
            {std::move(pixels), mpds::utils::Fraction(i, 25), std::nullopt, period, true});
    }
    encoder->finish();
    const auto encoded = collect(*encoder);
    const auto description = encoder->output_config();
    if (!is_avc_codec(description.codec_id) || !description.codec_privdata.empty() ||
        encoded.empty() || !is_annex_b(encoded.front().data))
        throw std::runtime_error("GStreamer H.264 output description missing or incorrect");
    if (encoded.size() != frames)
        throw std::runtime_error("encoder lost frames during B-frame flush");

    bool reordered = false;
    for (const auto& packet : encoded)
        reordered |= packet.dts && packet.pts != *packet.dts;
    if (!reordered)
        throw std::runtime_error("encoder did not produce B-frame timestamp reordering");

    auto decoder_config = decoder_pipeline();
    decoder_config.input_caps = encoded_caps("video/x-h264", "byte-stream");
    auto decoder = mpds::test::make_gstreamer_codec(std::move(decoder_config));
    decoder->configure(encoder->output_config());
    for (const auto& packet : encoded)
        decoder->submit(packet);
    decoder->finish();
    const auto decoded = collect(*decoder);
    if (decoded.size() != frames)
        throw std::runtime_error("decoder lost frames during B-frame flush");

    for (int i = 0; i < frames; ++i) {
        if (decoded[i].pts - decoded[0].pts != mpds::utils::Fraction(i, 25))
            throw std::runtime_error("B-frame presentation order incorrect");
        if (decoded[i].data.size() != width * height * 3)
            throw std::runtime_error("unexpected decoded frame size");
    }
}

// Opt-in on real NVIDIA hardware. Exercise the production encoder factory,
// not a privately injected pipeline.
void test_nvenc_rgb_gray_inputs(bool v4l2 = false) {
    using namespace mpds::codecs;
    constexpr std::uint32_t width = 320, height = 180;
    constexpr std::array<int, 3> rgb_color{40, 110, 190};
    for (const auto format : {mpds::PixelFormat::RGB24, mpds::PixelFormat::GRAY8}) {
        GStreamerEncoderOptions options;
        if (!v4l2)
            options.device = mpds::Device{.type = mpds::DeviceType::CUDA, .index = 0};
        auto encoder = make_gstreamer_encoder(v4l2 ? "nvv4l2h264enc" : "nvh264enc",
                                              std::move(options), test_schedule());
        encoder->configure(
            {.codec_id = "", .width = width, .height = height, .input_pixel_format = format});
        for (int i = 0; i < 4; ++i) {
            const auto channels = format == mpds::PixelFormat::RGB24 ? 3u : 1u;
            auto pixels =
                mpds::Bytes(width * height * channels, static_cast<std::uint8_t>(30 + i * 30));
            if (v4l2 && format == mpds::PixelFormat::RGB24)
                for (std::size_t p = 0; p < width * height; ++p) {
                    pixels[p * 3] = rgb_color[0];
                    pixels[p * 3 + 1] = rgb_color[1];
                    pixels[p * 3 + 2] = rgb_color[2];
                }
            encoder->encode(
                {std::make_shared<mpds::TensorImage>(width, height, format,
                                                     mpds::Buffer::from_vector(std::move(pixels))),
                 mpds::utils::Fraction(i, 25)});
        }
        encoder->flush().get();
        auto decoder = make_gstreamer_decoder("avdec_h264", {}, test_schedule());
        int submitted = 0;
        while (auto sample = encoder->try_receive()) {
            decoder->decode(std::move(*sample));
            ++submitted;
        }
        if (submitted != 4)
            throw std::runtime_error("NVENC RGB/Gray input did not produce all samples");
        decoder->flush().get();
        int decoded = 0;
        while (auto frame = decoder->try_receive()) {
            if (!frame->image || frame->image->pixel_format() != mpds::PixelFormat::RGB24)
                throw std::runtime_error("NVENC RGB/Gray input decoded incorrectly");
            const auto tensor = frame->image->tensor();
            const auto& view = tensor.view();
            if (view.ndim != 3 || view.shape[0] != height || view.shape[1] != width ||
                view.shape[2] != 3)
                throw std::runtime_error("NVENC decoded tensor shape mismatch");
            if (v4l2 && format == mpds::PixelFormat::RGB24) {
                const auto bytes = mpds::test::image_bytes(frame->image);
                const auto offset = (height / 2 * width + width / 2) * 3;
                for (std::size_t c = 0; c < rgb_color.size(); ++c)
                    if (std::abs(int(bytes[offset + c]) - rgb_color[c]) > 30)
                        throw std::runtime_error("V4L2 RGB conversion changed input colors");
            }
            ++decoded;
        }
        if (decoded != 4)
            throw std::runtime_error("NVENC RGB/Gray roundtrip lost frames");
    }
}

// Exercise the backend-native CUDA memory path without manufacturing device
// pointers or mapping GPU memory through the CPU tensor API.
void test_nvenc_native_cuda_handoff() {
    using namespace mpds::codecs;
    constexpr std::uint32_t width = 320, height = 180;
    constexpr int frames = 12;
    gst_init(nullptr, nullptr);
    for (const auto format : {mpds::PixelFormat::NV12, mpds::PixelFormat::RGB24}) {
        const bool rgb = format == mpds::PixelFormat::RGB24;
        GError* error = nullptr;
        const std::string source_description =
            "videotestsrc num-buffers=" + std::to_string(frames) +
            " pattern=black ! video/x-raw,format=" + std::string(rgb ? "RGB" : "NV12") +
            ",width=320,height=180,framerate=25/1 ! cudaupload ! "
            "video/x-raw(memory:CUDAMemory),format=" +
            (rgb ? "RGB" : "NV12") + " ! appsink name=out sync=false";
        auto* parsed = gst_parse_launch(source_description.c_str(), &error);
        if (error) {
            const std::string message = error->message;
            g_error_free(error);
            if (parsed)
                gst_object_unref(parsed);
            throw std::runtime_error("CUDA fixture pipeline: " + message);
        }
        auto release_pipeline = [](GstElement* pipeline) {
            if (pipeline) {
                gst_element_set_state(pipeline, GST_STATE_NULL);
                gst_object_unref(pipeline);
            }
        };
        std::unique_ptr<GstElement, decltype(release_pipeline)> source(parsed, release_pipeline);
        std::unique_ptr<GstElement, decltype(&gst_object_unref)> sink(
            gst_bin_get_by_name(GST_BIN(source.get()), "out"), gst_object_unref);
        if (!sink ||
            gst_element_set_state(source.get(), GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE)
            throw std::runtime_error("CUDA fixture did not start");
        std::vector<std::shared_ptr<const mpds::Image>> images;
        for (int i = 0; i < frames; ++i) {
            auto* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), 5 * GST_SECOND);
            if (!sample)
                throw std::runtime_error("CUDA fixture did not supply GPU video");
            const auto owner = std::shared_ptr<GstSample>(sample, gst_sample_unref);
            auto* caps = gst_sample_get_caps(sample);
            const auto* features = gst_caps_get_features(caps, 0);
            GstVideoInfo info{};
            auto* buffer = gst_sample_get_buffer(sample);
            if (!features || !gst_caps_features_contains(features, "memory:CUDAMemory") ||
                !gst_video_info_from_caps(&info, caps) || !buffer ||
                gst_buffer_n_memory(buffer) != 1 ||
                !gst_memory_is_type(gst_buffer_peek_memory(buffer, 0), "gst.cuda.memory"))
                throw std::runtime_error("CUDA fixture was not backed by actual CUDA memory");
            auto image = std::make_shared<detail::GStreamerImage>(owner, info, format);
            if (rgb) {
                const auto tensor = image->tensor();
                if (tensor.view().device.device_type != kDLCUDA ||
                    tensor.view().device.device_id != 0)
                    throw std::runtime_error("native CUDA RGB frame lost its device");
            } else {
                bool rejected = false;
                try {
                    (void)image->tensor();
                } catch (const std::logic_error&) {
                    rejected = true;
                }
                if (!rejected)
                    throw std::runtime_error("CUDA NV12 requires GPU format conversion first");
            }
            images.push_back(std::move(image));
        }
        source.reset(); // Retained GstSamples must survive their source pipeline.

        // A single public encoder handles both CPU and CUDA-resident frames
        // without knowing the incoming memory domain when configured.
        auto encoder = make_gstreamer_encoder(
            "nvh264enc", {.device = mpds::Device{.type = mpds::DeviceType::CUDA, .index = 0}},
            test_schedule());
        encoder->configure(
            {.codec_id = "", .width = width, .height = height, .input_pixel_format = format});
        for (int i = 0; i < frames; ++i) {
            std::shared_ptr<const mpds::Image> cpu =
                rgb ? std::shared_ptr<const mpds::Image>(std::make_shared<mpds::TensorImage>(
                          width, height, format,
                          mpds::Buffer::from_vector(mpds::Bytes(width * height * 3, 170))))
                    : mpds::test::native_planar_image(width, height, format,
                                                      mpds::Bytes(width * height * 3 / 2, 170));
            encoder->encode({
                .image = i % 2 == 0 ? std::move(cpu) : std::move(images[i]),
                .timestamp = mpds::utils::Fraction(i, 25),
            });
        }
        encoder->flush().get();
        auto decoder = make_gstreamer_decoder("avdec_h264", {}, test_schedule());
        int submitted = 0;
        while (auto sample = encoder->try_receive()) {
            decoder->decode(std::move(*sample));
            ++submitted;
        }
        if (submitted != frames)
            throw std::runtime_error("native CUDA frame handoff lost encoded packets");
        decoder->flush().get();
        int decoded = 0;
        while (auto frame = decoder->try_receive()) {
            if (!frame->image || frame->image->pixel_format() != mpds::PixelFormat::RGB24)
                throw std::runtime_error("native CUDA frame handoff corrupted decoder output");
            const auto pixels = mpds::test::image_bytes(*frame->image);
            const bool bright = pixels[0] > 65;
            const bool expected_bright = decoded % 2 == 0;
            if (bright != expected_bright)
                throw std::runtime_error("CPU/CUDA caps switch corrupted image content");
            ++decoded;
        }
        if (decoded != frames)
            throw std::runtime_error("native CUDA frame handoff dropped output frames");
    }
}

void test_nvidia_dataset_roundtrip(
    int bframes, const std::shared_ptr<mpds::codecs::GStreamerCudaContext>& shared_context = {},
    bool v4l2 = false) {
    constexpr int width = 320, height = 180, frames = 18, origin = 11;
    constexpr auto frame_size = width * height * 3 / 2;
    constexpr auto decoded_frame_size = width * height * 3; // Dataset column uses RGB24.
    gst_init(nullptr, nullptr);
    const std::vector<const char*> required =
        v4l2 ? std::vector<const char*>{"nvv4l2h264enc", "nvv4l2decoder", "nvvidconv", "h264parse"}
             : std::vector<const char*>{"nvh264enc", "nvh264dec", "cudadownload", "h264parse"};
    for (const auto* factory : required) {
        auto* element = gst_element_factory_find(factory);
        if (!element)
            throw std::runtime_error(std::string("required NVIDIA test element missing: ") +
                                     factory);
        gst_object_unref(element);
    }

    const mpds::codecs::detail::GStreamerCaps raw{
        .media_type = "video/x-raw",
        .strings = {{"format", "NV12"}},
        .integers = {{"width", width}, {"height", height}},
        .framerate = std::pair{25, 1},
    };
    mpds::test::Pipeline encoder{
        raw,
        {mpds::codecs::detail::GStreamerElement{.factory = "nvh264enc",
                                            .properties = {{"bframes", std::to_string(bframes)},
                                                           {"gop-size", "8"}}},
         mpds::codecs::detail::GStreamerElement{.factory = "h264parse"}},
        encoded_caps()};
    mpds::test::Pipeline decoder{encoded_caps(),
                                 {mpds::codecs::detail::GStreamerElement{.factory = "h264parse"},
                                  mpds::codecs::detail::GStreamerElement{.factory = "nvh264dec"},
                                  mpds::codecs::detail::GStreamerElement{.factory = "cudadownload"},
                                  mpds::codecs::detail::GStreamerElement{.factory = "videoconvert"}},
                                 mpds::codecs::detail::GStreamerCaps{.media_type = "video/x-raw",
                                                                 .strings = {{"format", "I420"}}}};
    if (v4l2) {
        // H.264 Baseline (V4L2 default profile=0) forbids B-frames.
        // Thor R38.2 otherwise accepts num-B-Frames>0 and stalls on EOS.
        const std::map<std::string, std::string> h264_properties =
            bframes ? std::map<std::string, std::string>{{"iframeinterval", "8"},
                                                         {"idrinterval", "8"},
                                                         {"num-B-Frames", std::to_string(bframes)},
                                                         {"profile", "2"}}
                    : std::map<std::string, std::string>{
                          {"iframeinterval", "8"}, {"idrinterval", "8"}, {"num-B-Frames", "0"}};
        encoder.elements = {
            mpds::codecs::detail::GStreamerElement{
                .factory = "nvvidconv",
                .output_caps =
                    mpds::codecs::detail::GStreamerCaps{
                        .media_type = "video/x-raw",
                        .strings = {{"format", "NV12"}},
                        .memory_feature = "memory:NVMM",
                    },
            },
            mpds::codecs::detail::GStreamerElement{
                .factory = "nvv4l2h264enc",
                .properties = h264_properties,
            },
            mpds::codecs::detail::GStreamerElement{.factory = "h264parse"},
        };
        decoder.elements = {
            mpds::codecs::detail::GStreamerElement{.factory = "h264parse"},
            mpds::codecs::detail::GStreamerElement{.factory = "nvv4l2decoder"},
            mpds::codecs::detail::GStreamerElement{
                .factory = "nvvidconv",
                .output_caps =
                    mpds::codecs::detail::GStreamerCaps{
                        .media_type = "video/x-raw",
                        .strings = {{"format", "I420"}},
                    },
            },
        };
    } else {
        encoder.cuda_context = shared_context;
        decoder.cuda_context = shared_context;
    }

    auto file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::test::DatasetFixture writer(file, mpds::container::MP4Container::Mode::Write);
        mpds::container::TrackInfo track;
        track.timescale = 25000;
        writer
            .add_track("camera", track,
                       std::shared_ptr<mpds::test::CodecCollector>(
                           mpds::test::make_gstreamer_codec(encoder)))
            .get();
        for (int i = 0; i < frames; ++i) {
            mpds::Bytes pixels(frame_size, 128);
            std::fill_n(pixels.begin(), width * height, static_cast<std::uint8_t>(25 + i * 9));
            writer
                .write(mpds::Timestamp(i + origin, 25),
                       {{"camera", mpds::test::image_from_luma(width, height, std::move(pixels))}})
                .get();
        }
        writer.close().get();
    }

    auto container = std::make_shared<mpds::container::MP4Container>(file);
    if (container->count_samples(0) != frames ||
        std::get<mpds::codecs::VideoConfig>(*container->read(0, 0).config).codec_privdata.empty())
        throw std::runtime_error("NVENC did not produce an MP4 AVC stream");
    if (bframes > 0) {
        bool reordered = false;
        for (std::size_t i = 0; i < frames; ++i) {
            const auto sample = *container->read(0, i).packet;
            reordered |=
                sample.decode_timestamp.has_value() && *sample.decode_timestamp != sample.timestamp;
        }
        if (!reordered)
            throw std::runtime_error(
                "hardware B-frame stream lacks reordered PTS/DTS; its MP4 presentation order "
                "cannot be trusted");
    }
    // Independently decode the *same compressed MP4* with software H.264,
    // including its B-frame ordering. NVDEC is compared to this reference
    // frame-by-frame, not only to a tolerant top-left pixel marker.
    std::vector<mpds::Bytes> reference;
    {
        mpds::test::DatasetFixture software(std::make_shared<mpds::container::MP4Container>(file));
        mpds::test::Pipeline sw_decoder{
            encoded_caps(),
            {mpds::codecs::detail::GStreamerElement{.factory = "h264parse"},
             mpds::codecs::detail::GStreamerElement{.factory = "avdec_h264"},
             mpds::codecs::detail::GStreamerElement{.factory = "videoconvert"}},
            mpds::codecs::detail::GStreamerCaps{.media_type = "video/x-raw",
                                            .strings = {{"format", "I420"}}}};
        software
            .attach_codec("camera", 0,
                          std::shared_ptr<mpds::test::CodecCollector>(
                              mpds::test::make_gstreamer_codec(std::move(sw_decoder))))
            .get();
        for (int i = 0; i < frames; ++i) {
            const auto row = software.read(mpds::Timestamp(i + origin, 25)).get();
            reference.push_back(mpds::test::image_bytes(row.at("camera")));
        }
        software.close().get();
    }
    mpds::test::DatasetFixture reader(container);
    reader
        .attach_codec(
            "camera", 0,
            std::shared_ptr<mpds::test::CodecCollector>(mpds::test::make_gstreamer_codec(decoder)))
        .get();
    const auto check = [&](int i) {
        const auto row = reader.read(mpds::Timestamp(i + origin, 25)).get();
        const auto pixels = mpds::test::image_bytes(row.at("camera"));
        if (pixels.size() != decoded_frame_size || reference[i].size() != pixels.size())
            throw std::runtime_error("NVDEC RGB24 frame size mismatch at " + std::to_string(i) +
                                     ": hardware=" + std::to_string(pixels.size()) +
                                     ", software=" + std::to_string(reference[i].size()));
        const auto [actual, expected] =
            std::mismatch(pixels.begin(), pixels.end(), reference[i].begin());
        if (actual != pixels.end())
            throw std::runtime_error("NVDEC differs from independent software H264 frame " +
                                     std::to_string(i) + " at byte " +
                                     std::to_string(actual - pixels.begin()));
    };
    for (int i = 0; i < frames; ++i)
        check(i);
    for (int i : {frames - 1, 0, 8, 3, 14, 1, frames - 2})
        check(i);
    reader.close().get();
}

} // namespace

void test_gstreamer_codec_backend() {
    using namespace mpds::codecs;
    const auto schedule = test_schedule();

    // The backend accepts textual plugin properties without configuring
    // the encoder or guessing a codec string.
    auto encoder = make_gstreamer_encoder(
        "x264enc",
        GStreamerEncoderOptions{.properties = {{"option-string", "cabac=0"}, {"bframes", "0"}}},
        schedule);
    assert(encoder->state() == CodecState::Unconfigured);
    encoder->configure({.codec_id = "", .width = 64, .height = 64});

    for (int i = 0; i < 3; ++i) {
        auto image = mpds::test::image_from_luma(64, 64, Bytes(64 * 64 * 3 / 2, 128));
        encoder->encode(VideoFrame{.image = std::move(image),
                                   .timestamp = mpds::utils::Fraction(i, 25),
                                   .duration = {}},
                        i == 0);
    }
    encoder->flush().get();

    std::optional<VideoConfig> description;
    std::vector<Packet> packets;
    while (auto sample = encoder->try_receive()) {
        if (sample->config)
            description = *sample->config;
        if (sample->packet)
            packets.push_back(std::move(*sample->packet));
    }
    encoder->close();
    if (!description || packets.size() != 3 || description->codec_privdata.size() < 4)
        throw std::runtime_error("factory encoder did not negotiate AVC output");

    // Codec identity reflects negotiated avcC profile/compatibility/level,
    // not a factory-supplied profile hint.
    char actual[16];
    const auto& avcc = description->codec_privdata;
    std::snprintf(actual, sizeof(actual), "avc1.%02x%02x%02x", avcc[1], avcc[2], avcc[3]);
    if (description->codec_id != actual)
        throw std::runtime_error("encoder emitted a guessed AVC codec string");

    auto file = std::make_shared<mpds::utils::MemoryFile>();
    {
        MP4Container writer(file, MP4Container::Mode::Write);
        const auto track = writer.add_track({
            .title = "camera",
            .kind = mpds::container::TrackKind::Video,
            .timescale = 25,
        });
        auto initial = description;
        for (const auto& packet : packets)
            writer.write(track, {initial ? std::optional<mpds::codecs::CodecConfig>{*std::exchange(
                                               initial, std::nullopt)}
                                         : std::nullopt,
                                 packet});
        writer.finalize();
    }
    {
        MP4Container reader(file);
        if (std::get<mpds::codecs::VideoConfig>(*reader.read(0, 0).config).codec_id !=
            description->codec_id)
            throw std::runtime_error("GPAC disagrees with negotiated AVC codec string");
    }

    auto decoder = make_gstreamer_decoder(
        "avdec_h264",
        GStreamerDecoderOptions{.device = mpds::Device{.type = mpds::DeviceType::CPU, .index = 0}},
        schedule);
    for (auto& packet : packets)
        decoder->decode({
            .config = std::exchange(description, std::nullopt),
            .packet = std::move(packet),
        });
    decoder->flush().get();
    int decoded = 0;
    while (decoder->try_receive())
        ++decoded;
    decoder->close();
    if (decoded != 3)
        throw std::runtime_error("factory decoder did not produce all frames");

    // An invalid backend plugin must fail rather than silently fall back.
    bool rejected = false;
    try {
        auto missing = make_gstreamer_encoder("mpds-invalid-plugin", {}, schedule);
        missing->configure({.codec_id = "", .width = 64, .height = 64});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    // Empty plugin selects the backend default, still unconfigured.
    auto selected = make_gstreamer_encoder({}, {}, schedule);
    assert(selected->state() == CodecState::Unconfigured);
    selected->configure({.codec_id = "", .width = 64, .height = 64});
    selected->close();
    auto default_decoder = make_gstreamer_decoder({}, {}, schedule);
    assert(default_decoder->state() == CodecState::Unconfigured);
    default_decoder->close();

    // Concrete backend construction uses the same negotiation lifecycle.
    auto direct = make_gstreamer_encoder("x264enc", {}, schedule);
    direct->configure({.codec_id = "", .width = 64, .height = 64});
    assert(direct->state() == CodecState::Configured);
    direct->close();

    // The typed Device replaces hardware preference + numeric index. Explicit
    // requirements must never silently change codec backend or GPU index.
    const auto cpu = mpds::Device{.type = mpds::DeviceType::CPU, .index = 0};
    const auto cuda = mpds::Device{.type = mpds::DeviceType::CUDA, .index = 0};
    auto software = make_gstreamer_encoder({}, {.device = cpu}, schedule);
    software->configure({.codec_id = "", .width = 64, .height = 64});
    software->close();

    auto expect_invalid_encoder = [&](std::string_view plugin, mpds::Device device) {
        bool failed = false;
        try {
            auto value = make_gstreamer_encoder(plugin, {.device = device}, schedule);
            value->configure({.codec_id = "", .width = 320, .height = 180});
        } catch (const std::invalid_argument&) {
            failed = true;
        }
        if (!failed)
            throw std::runtime_error("unsupported encoder device requirement accepted");
    };
    expect_invalid_encoder("x264enc", cuda);
    expect_invalid_encoder("nvh264enc", cpu);
    expect_invalid_encoder("x264enc", {mpds::DeviceType::CPU, 1});
    expect_invalid_encoder("x264enc", {mpds::DeviceType::CUDA, -1});
    expect_invalid_encoder("x264enc", {mpds::DeviceType::WebGPU, 0});
    if (auto* alternative = gst_element_factory_find("nvh264device1enc"))
        gst_object_unref(alternative);
    else
        expect_invalid_encoder("nvh264enc", {mpds::DeviceType::CUDA, 1});

    bool rejected_decoder = false;
    try {
        auto value = make_gstreamer_decoder("avdec_h264", {.device = cuda}, schedule);
        value->decode({
            .config = VideoConfig{.codec_id = "avc1.4d001f"},
            .packet = std::nullopt,
        });
    } catch (const std::invalid_argument&) {
        rejected_decoder = true;
    }
    if (!rejected_decoder)
        throw std::runtime_error("unsupported decoder device requirement accepted");
}

void test_main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--nvenc-cuda-handoff") {
        test_nvenc_native_cuda_handoff();
        return;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--nvenc-rgb-gray") {
        test_nvenc_rgb_gray_inputs();
        return;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--v4l2-rgb-gray") {
        test_nvenc_rgb_gray_inputs(true);
        return;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--native-image") {
        test_native_image_output();
        test_native_padded_image_input();
        test_native_nv12_input();
        test_native_planar_images();

        return;
    }
    if (argc == 2) {
        auto arg = std::string_view(argv[1]);
        const bool b0_only = arg.ends_with("-b0");
        const bool b2_only = arg.ends_with("-b2");
        if (b0_only || b2_only)
            arg.remove_suffix(3);
        if (arg == "--jetson-v4l2" || arg == "--nvidia" || arg == "--nvidia-shared") {
            const auto v4l2 = arg.find("v4l2") != std::string_view::npos;
            const auto context = arg.find("shared") != std::string_view::npos
                                     ? mpds::codecs::make_gstreamer_cuda_context()
                                     : std::shared_ptr<mpds::codecs::GStreamerCudaContext>{};
            if (!b2_only)
                test_nvidia_dataset_roundtrip(0, context, v4l2);
            if (!b0_only)
                test_nvidia_dataset_roundtrip(2, context, v4l2);
            return;
        }
    }
    // Programmatic construction must validate factories and textual properties
    // without leaking elements from a partially assembled pipeline.
    std::size_t invalid_pipeline_case = 0;
    for (auto config : {
             mpds::test::Pipeline{
                 mpds::codecs::detail::GStreamerCaps{.media_type = "video/x-h264"},
                 {mpds::codecs::detail::GStreamerElement{.factory = "nonexistent-codec-factory"}}},
             mpds::test::Pipeline{mpds::codecs::detail::GStreamerCaps{.media_type = "video/x-h264"},
                                  {mpds::codecs::detail::GStreamerElement{
                                      .factory = "identity",
                                      .properties = {{"nonexistent-property", "1"}},
                                  }}},
             mpds::test::Pipeline{mpds::codecs::detail::GStreamerCaps{.media_type = "video/x-h264"},
                                  {mpds::codecs::detail::GStreamerElement{
                                      .factory = "identity",
                                      .properties = {{"error-after", "-2"}},
                                  }}},
             mpds::test::Pipeline{mpds::codecs::detail::GStreamerCaps{
                                      .media_type = "video/x-raw",
                                      .framerate = std::pair{25, 0},
                                  },
                                  {mpds::codecs::detail::GStreamerElement{.factory = "identity"}}},
         }) {
        bool rejected_config = false;
        try {
            if (config.input_caps.media_type == "video/x-raw") {
                auto codec =
                    mpds::codecs::detail::make_gstreamer_encoder(std::move(config), test_schedule());
                codec->configure({.codec_id = "avc1.4d001f", .width = 64, .height = 64});
                codec->encode({
                    .image = mpds::test::image_from_luma(64, 64, mpds::Bytes(64 * 64 * 3 / 2, 128)),
                    .timestamp = mpds::utils::Fraction(0, 25),
                });
                codec->flush().get();
            } else {
                auto codec =
                    mpds::codecs::detail::make_gstreamer_decoder(std::move(config), test_schedule());
                codec->decode({
                    .config = mpds::codecs::VideoConfig{.codec_id = "avc1.4d001f"},
                    .packet = std::nullopt,
                });
            }
        } catch (const std::exception&) {
            rejected_config = true;
        }
        if (!rejected_config)
            throw std::runtime_error("invalid programmatic GStreamer pipeline was accepted: " +
                                     std::to_string(invalid_pipeline_case));
        ++invalid_pipeline_case;
    }
    test_native_lifecycle();
    test_gstreamer_codec_backend();
    test_typed_pending_flush_cancellation();
    test_direct_decoder_submission_without_dispatch();
    test_typed_native_flush();
    test_parallel_direct_encoders();
    test_typed_ordered_reconfigure();
    test_typed_decoder_reuse();
    test_reset_changes_decoder_codec();
    test_bframes();
    test_typed_image_encoder();
    test_mp4_decoder_bridge();
    test_mp4_decoder_bridge(true);
    test_dataset_h264_write(0);
    test_dataset_h264_write(2);
    test_dataset_h264_write(2, 25);
    test_dataset_two_h264_tracks(); // The optimized AVC path must also handle negative DTS, nonzero
                                    // origins,
    // delayed/reordered B-frames, and two tracks with mismatched GOPs.
    test_dataset_h264_write(0, 0, true);
    test_dataset_h264_write(2, 0, true);
    test_dataset_h264_write(2, 25, true);
    test_dataset_two_h264_tracks(true);
    test_dataset_codec_read(1, decoder_pipeline());
    test_dataset_codec_read(1, avc_decoder_pipeline());
    // The profiled four-worker AVC path must survive reordered B-frames,
    // negative DTS, nonzero origins, independent seeks, and fixture decoding.
    test_mp4_decoder_bridge(true, 4);
    test_dataset_h264_write(2, 25, true, 4);
    test_dataset_two_h264_tracks(true, 4);
    test_dataset_codec_read(1, avc_decoder_pipeline(4));
    test_direct_ffmpeg_reference();
    test_direct_generated_h264_reference();
    test_native_image_output();
    test_jpeg_rfc6381_codec();
    test_avc3_sample_entry_from_caps();
    test_native_padded_image_input();
    test_native_nv12_input();
    test_native_planar_images();

    test_direct_codec_reconfigure();
    test_async_backend_error();
    test_decoder_caps_change();
    auto frame_threaded = decoder_pipeline();
    frame_threaded.elements[1].properties = {{"max-threads", "4"}, {"thread-type", "1"}};
    test_dataset_codec_read(1, std::move(frame_threaded));
    if (gst_element_factory_find("avdec_h265") && gst_element_factory_find("h265parse"))
        test_dataset_codec_read(2, decoder_pipeline(true));
    // AVC-formatted output must expose the extradata record required by MP4.
    if (gst_element_factory_find("x264enc") && gst_element_factory_find("h264parse")) {
        auto avc_encoder = mpds::test::make_gstreamer_codec(encoder_pipeline(0, 12));
        for (int i = 0; i < 8; ++i)
            avc_encoder->submit(
                {mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 13)),
                 mpds::utils::Fraction(i, 25), std::nullopt, N(40'000'000), true});
        avc_encoder->finish();
        const auto packets = collect(*avc_encoder);
        if (packets.size() != 8)
            throw std::runtime_error("GStreamer AVC encoder lost output");
        const auto description = avc_encoder->output_config();
        if (!is_avc_codec(description.codec_id) || description.codec_privdata.empty() ||
            packets.empty() || !is_length_prefixed_nal(packets.front().data))
            throw std::runtime_error("GStreamer AVC configuration was not negotiated");
    }
}
