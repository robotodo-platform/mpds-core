#include "codec_collector.hpp"
#include "dataset_fixture.hpp"
#include "mpds/codecs/av_codec.hpp"
#include "mpds/codecs/gstreamer.hpp"
#include "mpds/codecs/utils.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "test_executor.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include <cstdint>
#include <fstream>
#include <future>
#include <gst/gst.h>
#include <iterator>
#include <memory>
#include <random>
#include <vector>
#if defined(__unix__)
#include <unistd.h>
#endif

static mpds::utils::Fraction N(std::int64_t nanoseconds) {
    return mpds::utils::Fraction::nanoseconds(nanoseconds);
}

namespace {

mpds::av::detail::GStreamerCaps raw_caps() {
    return {"video/x-raw", {{"format", "I420"}}, {{"width", 64}, {"height", 64}}, std::pair{25, 1}};
}

mpds::av::detail::GStreamerCaps encoded_caps(const char* codec = "video/x-h264",
                                     const char* format = "avc") {
    return {codec, {{"stream-format", format}, {"alignment", "au"}}};
}

mpds::test::Pipeline encoder_pipeline(int bframes, int gop) {
    return {raw_caps(),
            {{"x264enc", {{"bframes", bframes}, {"key-int-max", gop}, {"speed-preset", 1}}},
             {"h264parse", {}}},
            encoded_caps()};
}

mpds::test::Pipeline decoder_pipeline(bool h265 = false) {
    return {encoded_caps(h265 ? "video/x-h265" : "video/x-h264", h265 ? "hvc1" : "avc"),
            {{h265 ? "h265parse" : "h264parse", {}},
             {h265 ? "avdec_h265" : "avdec_h264", {}},
             {"videoconvert", {}}},
            mpds::av::detail::GStreamerCaps{"video/x-raw", {{"format", "I420"}}}};
}

// MP4 AVC access units and codec_data can be fed directly into avdec_h264.
// Keep output caps to enforce the exact I420 contract; the general pipeline
// above remains available for formats requiring parsing or conversion.
mpds::test::Pipeline avc_decoder_pipeline(int workers = 0) {
    mpds::test::Pipeline config{encoded_caps(),
                                {{"avdec_h264", {}}},
                                mpds::av::detail::GStreamerCaps{"video/x-raw", {{"format", "I420"}}},
                                mpds::av::detail::GStreamerInputMode::Direct};
    if (workers > 0)
        config.elements[0].properties.push_back({"max-threads", workers});
    return config;
}

template <class Codec> std::vector<mpds::test::MediaBuffer> collect(Codec& session) {
    std::vector<mpds::test::MediaBuffer> output;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        while (auto buffer = session.drain())
            output.push_back({std::move(buffer->data), buffer->pts, buffer->dts, buffer->duration,
                              buffer->keyframe, std::move(buffer->image)});
        if (session.drained())
            return output;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("GStreamer EOS timeout");
}

// Check that a native streaming-thread error reaches the async-pull API.
void test_async_backend_error() {
    auto codec = mpds::av::detail::make_gstreamer_decoder(
        {encoded_caps("video/x-h264", "byte-stream"),
         {{"identity", {{"error-after", 1}}}, {"avdec_h264", {}}},
         mpds::av::detail::GStreamerCaps{"video/x-raw", {{"format", "I420"}}}},
        test_schedule());
    codec->decode({mpds::av::VideoDecoderConfig{"avc1.4d001f"},
                   mpds::av::Packet{{0, 0, 1, 9, 16}, N(0)}});
    bool failed = false;
    try {
        codec->wait_for_output().get();
    } catch (const std::runtime_error& error) {
        failed =
            std::string_view(error.what()).find("GStreamer pipeline:") != std::string_view::npos;
    }
    if (!failed)
        throw std::runtime_error("GStreamer asynchronous error was not propagated");
    assert(codec->state() == mpds::av::CodecState::Closed);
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
    encoder->submit({mpds::Bytes(64 * 64 * 3 / 2, 128), timestamp, {}, N(40'000'000)});
    encoder->finish();
    const auto packets = collect(*encoder);
    const auto parameters = encoder->output_parameters();
    if (!parameters || packets.size() != 1 || packets[0].pts != timestamp)
        throw std::runtime_error("native encoder lost exact rational timestamp");
    auto decoder = mpds::test::make_gstreamer_codec(decoder_pipeline());
    for (int generation = 0; generation < 8; ++generation) {
        decoder->configure_input(*parameters);
        decoder->submit(packets[0]);
        decoder->finish();
        const auto frames = collect(*decoder);
        if (frames.size() != 1 || frames[0].pts != timestamp)
            throw std::runtime_error("native reset lost a picture or its exact timestamp");
        decoder->reset();
    }
    encoder->reset();
    encoder->submit({mpds::Bytes(64 * 64 * 3 / 2, 128), N(0)});
    encoder->submit(
        {mpds::Bytes(64 * 64 * 3 / 2, 128), mpds::utils::Fraction(1, 10'000'000'000LL)});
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
    using namespace mpds::av;
    TestExecutor executor;
    auto encoder = make_gstreamer_encoder(executor.schedule());
    encoder->configure({"avc1.4d001f", 64, 64, {}, 25.0});

    std::promise<void> entered;
    std::promise<void> release;
    auto ready = release.get_future().share();
    executor.post([&] {
        entered.set_value();
        ready.wait();
    });
    entered.get_future().wait();

    encoder->encode({image_from_i420(64, 64, Bytes(64 * 64 * 3 / 2, 128)),
                     mpds::utils::Fraction(0, 25)});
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

    encoder->configure({"avc1.4d001f", 64, 64, {}, 25.0});
    encoder->encode({image_from_i420(64, 64, Bytes(64 * 64 * 3 / 2, 128)),
                     mpds::utils::Fraction(0, 25)});
    encoder->flush().get();
    auto output = encoder->try_receive();
    if (!output || !output->packet || !output->config)
        throw std::runtime_error("reconfigured encoder failed after canceled flush");
}

// Reusable flush and per-frame key requests must work on the real pipeline,
// including segment boundaries with delayed encoder output.
void test_typed_native_flush() {
    using namespace mpds::av;
    std::vector<Packet> chunks;
    std::optional<VideoDecoderConfig> config;
    auto encoder = detail::make_gstreamer_encoder(encoder_pipeline(0, 30), test_schedule());
    encoder->configure({"avc1.4d001f", 64, 64, {}, 25.0});
    for (int segment = 0; segment < 2; ++segment) {
        for (int i = 0; i < 3; ++i) {
            const auto timestamp = mpds::utils::Fraction(segment * 3 + i, 25);
            encoder->encode({image_from_i420(64, 64, mpds::Bytes(64 * 64 * 3 / 2, 128)), timestamp},
                            {i == 1});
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
    decoder->decode({*config, {}});
    for (int segment = 0; segment < 2; ++segment) {
        for (int i = 0; i < 3; ++i)
            decoder->decode({{}, std::move(chunks[segment * 3 + i])});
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
    using namespace mpds::av;
    TestExecutor first_executor, second_executor;
    auto make = [](TestExecutor& executor) {
        auto pipeline = encoder_pipeline(2, 12);
        pipeline.input_mode = detail::GStreamerInputMode::Direct;
        auto encoder = detail::make_gstreamer_encoder(std::move(pipeline), executor.schedule());
        encoder->configure({"avc1.4d001f", 64, 64, 500'000, 25.0});
        return encoder;
    };
    auto first = make(first_executor);
    auto second = make(second_executor);
    auto run = [](VideoEncoder& encoder, int stream) {
        std::optional<VideoDecoderConfig> configuration;
        for (int epoch = 0; epoch < 3; ++epoch) {
            for (int frame = 0; frame < 16; ++frame) {
                const int index = epoch * 16 + frame;
                Bytes pixels(64 * 64 * 3 / 2, 128);
                std::fill_n(pixels.begin(), 64 * 64,
                            static_cast<std::uint8_t>(40 + stream * 30 + index % 32));
                encoder.encode({image_from_i420(64, 64, std::move(pixels)),
                                mpds::utils::Fraction(index, 25)});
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
            auto decoder = make_gstreamer_decoder(test_schedule());
            decoder->decode({*configuration, {}});
            for (auto& sample : samples)
                decoder->decode({{}, std::move(sample.packet)});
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
    using namespace mpds::av;
    auto encoder = make_gstreamer_encoder(
        test_schedule(), {.plugin = "x264enc", .properties = {{"bframes", 2}}});
    encoder->configure({"avc1.4d001f", 64, 64, 500'000, 25.0});
    for (int i = 0; i < 12; ++i) {
        if (i == 6)
            encoder->configure({"avc1.4d001f", 64, 64, 700'000, 25.0});
        auto pixels = Bytes(64 * 64 * 3 / 2, 128);
        std::fill_n(pixels.begin(), 64 * 64, static_cast<std::uint8_t>(32 + i * 9));
        encoder->encode({image_from_i420(64, 64, std::move(pixels)),
                         mpds::utils::Fraction(i, 25)});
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
    auto decoder = make_gstreamer_decoder(test_schedule());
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

// Both input modes must retain the decoder across repeated seeks and EOS,
// without losing frames or invalidating caller-owned output.
void test_typed_decoder_reuse(bool queued) {
    using namespace mpds::av;
    std::ifstream file(std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    const Bytes bytes(std::istreambuf_iterator<char>{file}, {});
    io->write_at(0, bytes);
    MP4Container container(io);
    const auto source = container.codec_parameters(1);
    const auto timescale = container.tracks().at(1).timescale;
    if (source.codec != CodecId::H264 || container.count(1) < 3)
        throw std::runtime_error("typed reuse test requires a multi-frame AVC fixture");

    auto make_decoder = [queued] {
        auto pipeline = avc_decoder_pipeline(4);
        if (queued)
            pipeline.input_mode = detail::GStreamerInputMode::Queued;
        return detail::make_gstreamer_decoder(std::move(pipeline), test_schedule());
    };
    auto decode = [&](VideoDecoder& decoder) {
        std::vector<std::pair<mpds::utils::Fraction, Bytes>> frames;
        for (std::size_t i = 0; i < container.count(1); ++i) {
            const auto sample = container.read_sample(1, i);
            decoder.decode({{}, Packet{
                sample.payload, mpds::utils::Fraction(sample.timestamp, timescale), std::nullopt,
                sample.keyframe ? PacketType::Key : PacketType::Delta,
                mpds::utils::Fraction(sample.dts.value_or(sample.timestamp), timescale)}});
        }
        decoder.flush().get();
        while (auto frame = decoder.try_receive())
            frames.emplace_back(frame->timestamp, pack_i420(frame->image()));
        return frames;
    };

    auto fresh = make_decoder();
    fresh->decode({decoder_config(source), {}});
    const auto reference = decode(*fresh);
    if (reference.size() != container.count(1))
        throw std::runtime_error("reference direct decoder lost frames");
    fresh->close();

    auto decoder = make_decoder();
    std::optional<mpds::Image> retained;
    for (int cycle = 0; cycle < 32; ++cycle) {
        decoder->decode({decoder_config(source), {}});
        if (decode(*decoder) != reference)
            throw std::runtime_error("typed direct decoder reuse changed frame pixels/PTS");
        decoder->reset();
        decoder->decode({decoder_config(source), {}});
        const auto sample = container.read_sample(1, 0);
        decoder->decode({{}, Packet{sample.payload, mpds::utils::Fraction(sample.timestamp, timescale),
                         std::nullopt, PacketType::Key,
                         mpds::utils::Fraction(sample.dts.value_or(sample.timestamp), timescale)}});
        decoder->flush().get();
        auto frame = decoder->try_receive();
        if (!frame || frame->timestamp != reference.front().first ||
            pack_i420(frame->image()) != reference.front().second)
            throw std::runtime_error("typed direct decoder reset lost first frame");
        if (cycle == 0)
            retained = frame->image();
    }
    decoder->close();
    if (!retained || pack_i420(*retained) != reference.front().second)
        throw std::runtime_error("native frame owner did not survive decoder destruction");
}

// A rewound decoder must not be retained when the subsequent configuration
// selects a different codec. Both input modes can cache their decoder graph.
void test_reset_changes_decoder_codec(bool queued) {
    auto* factory = gst_element_factory_find("avdec_h265");
    if (!factory)
        return;
    gst_object_unref(factory);
    auto decoder = mpds::av::make_gstreamer_decoder(
        test_schedule(), {.direct_input = !queued});
    decoder->decode({mpds::av::VideoDecoderConfig{"avc1.4d001f"}, {}});
    decoder->reset();
    decoder->decode({mpds::av::VideoDecoderConfig{"hvc1.1.6.L93.B0"}, {}});
    if (decoder->state() != mpds::av::CodecState::Configured)
        throw std::runtime_error("reset did not configure the new decoder codec");
    decoder->close();
}

void test_native_image_output() {
    std::ifstream file(std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    const mpds::av::Bytes bytes(std::istreambuf_iterator<char>{file}, {});
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    io->write_at(0, bytes);
    mpds::av::MP4Container container(io);
    const auto source = container.codec_parameters(1);
    const auto timescale = container.tracks().at(1).timescale;

    auto decode = [&](const char* format, bool images) {
        auto config = decoder_pipeline();
        config.output_caps->strings = {{"format", format}};
        config.image_output = images;
        auto codec = mpds::test::make_gstreamer_codec(std::move(config));
        codec->configure_input(source);

        for (std::size_t i = 0; i < container.count(1); ++i) {
            const auto sample = container.read_sample(1, i);
            codec->submit({sample.payload, mpds::utils::Fraction(sample.timestamp, timescale),
                           mpds::utils::Fraction(sample.dts.value_or(sample.timestamp), timescale),
                           std::nullopt, sample.keyframe});
        }

        codec->finish();
        auto frames = collect(*codec);
        codec.reset(); // All images must outlive the decoder and its GstPipeline.
        return frames;
    };

    const auto reference = decode("I420", false);
    if (reference.empty())
        throw std::runtime_error("native Image test lacks reference frames");

    for (const char* format : {"I420", "NV12"}) {
        auto frames = decode(format, true);
        if (frames.size() != reference.size())
            throw std::runtime_error("native Image decode lost frames");

        for (std::size_t i = 0; i < frames.size(); ++i) {
            const auto& frame = frames[i];
            if (!frame.image || !frame.data.empty() || frame.pts != reference[i].pts)
                throw std::runtime_error("native Image output contract mismatch");
            const auto& image = *frame.image;
            const auto expected_format = std::string_view(format) == "I420"
                                             ? mpds::PixelFormat::YUV420P
                                             : mpds::PixelFormat::NV12;
            if (image.format() != expected_format ||
                image.planes().size() != (expected_format == mpds::PixelFormat::YUV420P ? 3u : 2u))
                throw std::runtime_error("native Image plane layout mismatch");
            for (const auto& plane : image.planes()) {
                if (!plane.storage().owner() || plane.device().type != mpds::DeviceType::CPU ||
                    plane.strides()[0] < static_cast<std::ptrdiff_t>(plane.shape()[1]))
                    throw std::runtime_error("native Image ownership or strides invalid");
            }
            if (mpds::av::pack_i420(image) != reference[i].data)
                throw std::runtime_error("native Image differs from independently decoded I420");
        }
    }
}

void test_native_padded_image_input() {
    constexpr std::size_t width = 66;
    constexpr std::size_t height = 34;
    auto config = encoder_pipeline(0, 12);
    config.input_caps.integers = {{"width", width}, {"height", height}};

    auto encoder = mpds::test::make_gstreamer_codec(std::move(config));
    auto make_plane = [](std::size_t columns, std::size_t rows, std::size_t pitch,
                         std::uint8_t seed) {
        std::vector<std::uint8_t> bytes(pitch * rows, 0xe7);
        for (std::size_t y = 0; y < rows; ++y)
            for (std::size_t x = 0; x < columns; ++x)
                bytes[y * pitch + x] = static_cast<std::uint8_t>(seed + x + 3 * y);

        return mpds::Tensor(mpds::Buffer::from_vector(std::move(bytes)), "|u1", {rows, columns},
                            {static_cast<std::ptrdiff_t>(pitch), 1});
    };

    for (int i = 0; i < 8; ++i) {
        mpds::Image image(width, height, mpds::PixelFormat::YUV420P,
                          {make_plane(width, height, 80, static_cast<std::uint8_t>(i * 8)),
                           make_plane(width / 2, height / 2, 48, 100),
                           make_plane(width / 2, height / 2, 48, 140)});
        mpds::test::MediaBuffer input;
        input.pts = mpds::utils::Fraction(i, 25);
        input.duration = mpds::utils::Fraction(1, 25);
        input.image = std::move(image);
        encoder->submit(std::move(input)); // Ownership must survive this call.
    }

    encoder->finish();
    auto packets = collect(*encoder);
    if (packets.size() != 8)
        throw std::runtime_error("native strided Image encoder lost packets");

    const auto format = encoder->output_parameters();
    if (!format || format->width != width || format->height != height)
        throw std::runtime_error("strided Image encoder negotiated incorrect geometry");

    auto decoder_config = avc_decoder_pipeline();
    decoder_config.image_output = true;
    auto decoder = mpds::test::make_gstreamer_codec(std::move(decoder_config));
    decoder->configure_input(*format);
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
            frame.image->format() != mpds::PixelFormat::YUV420P || !frame.data.empty())
            throw std::runtime_error("strided Image round-trip returned incorrect geometry");

        // The encoder input was a noncontiguous Image with visible pixels
        // followed by padding sentinels. Check the decoded luma independently
        // of the native decoder's own row alignment.
        const auto& y = frame.image->planes()[0];
        const auto* row = y.data() + 10 * y.strides()[0];
        const auto expected = static_cast<int>(i * 8 + 10 + 3 * 10);
        if (std::abs(static_cast<int>(row[10]) - expected) > 25)
            throw std::runtime_error("native strided Image input corrupted visible pixels");
    }
}

void test_native_nv12_input() {
    auto config = encoder_pipeline(0, 12);
    config.input_caps.strings = {{"format", "NV12"}};
    auto encoder = mpds::test::make_gstreamer_codec(std::move(config));

    for (int i = 0; i < 8; ++i) {
        mpds::Tensor y(mpds::Buffer::from_vector(mpds::Bytes(80 * 64, i * 11)), "|u1", {64, 64},
                       {80, 1});
        mpds::Tensor uv(mpds::Buffer::from_vector(mpds::Bytes(80 * 32, 128)), "|u1", {32, 32, 2},
                        {80, 2, 1});
        mpds::test::MediaBuffer input;
        input.pts = mpds::utils::Fraction(i, 25);
        input.image = mpds::Image(64, 64, mpds::PixelFormat::NV12, {std::move(y), std::move(uv)});
        encoder->submit(std::move(input));
    }

    encoder->finish();
    const auto packets = collect(*encoder);
    const auto description = encoder->output_parameters();
    if (!description || packets.size() != 8)
        throw std::runtime_error("native NV12 input did not produce eight encoded pictures");

    auto decoder = mpds::test::make_gstreamer_codec(avc_decoder_pipeline());
    decoder->configure_input(*description);
    for (const auto& packet : packets)
        decoder->submit({packet.data, packet.pts, packet.dts, packet.duration, packet.keyframe});
    decoder->finish();
    if (collect(*decoder).size() != 8)
        throw std::runtime_error("native NV12 video input did not round-trip through H.264");
}

void test_mp4_decoder_bridge(bool minimal = false, int workers = 0) {
    std::ifstream file(std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    if (!file)
        throw std::runtime_error("MP4 codec fixture missing");
    const mpds::av::Bytes bytes(std::istreambuf_iterator<char>{file}, {});
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    io->write_at(0, bytes);
    mpds::av::MP4Container container(io);
    const auto track = container.tracks().at(1);
    const auto stored = container.codec_parameters(1);
    {
        auto incompatible = avc_decoder_pipeline();
        incompatible.input_caps.strings = {{"stream-format", "byte-stream"}, {"alignment", "au"}};
        auto decoder = mpds::test::make_gstreamer_codec(std::move(incompatible));
        bool rejected = false;
        try {
            decoder->configure_input(stored);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("GStreamer accepted incompatible MP4 packet format");
    }
    auto decoder = mpds::test::make_gstreamer_codec(minimal ? avc_decoder_pipeline(workers)
                                                            : decoder_pipeline());
    decoder->configure_input(stored);
    for (std::size_t i = 0; i < container.count(1); ++i) {
        auto sample = container.read_sample(1, i);
        auto payload = std::move(sample.payload);
        const auto pts = mpds::utils::Fraction(sample.timestamp, track.timescale);
        const auto dts = mpds::utils::Fraction(sample.dts.value(), track.timescale);
        decoder->submit({std::move(payload), pts, dts, std::nullopt, sample.keyframe});
    }
    decoder->finish();
    const auto frames = collect(*decoder);
    if (frames.size() != container.count(1))
        throw std::runtime_error("MP4 codec bridge lost H.264 frames");
    for (std::size_t i = 1; i < frames.size(); ++i)
        if (frames[i].pts < frames[i - 1].pts)
            throw std::runtime_error("MP4 decoder output not in presentation order");
}

void test_dataset_codec_read(std::size_t track_index, mpds::test::Pipeline pipeline) {
    std::ifstream file(std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    const mpds::av::Bytes bytes(std::istreambuf_iterator<char>{file}, {});
    auto io = std::make_shared<mpds::utils::MemoryFile>();
    io->write_at(0, bytes);
    auto container = std::make_shared<mpds::av::MP4Container>(io);
    const auto timescale = container->tracks().at(track_index).timescale;
    const auto times = container->timestamps(track_index);
    mpds::test::DatasetFixture dataset(container, test_schedule());
    dataset
        .attach_codec("video", track_index,
                      std::shared_ptr<mpds::test::CodecCollector>(
                          mpds::test::make_gstreamer_codec(std::move(pipeline))))
        .get();
    for (const auto i : {std::size_t{4}, std::size_t{8}, std::size_t{2}, times.size() - 1}) {
        const mpds::Timestamp timestamp(times.at(i), timescale);
        const auto row = dataset.read(timestamp).get();
        if (!std::holds_alternative<mpds::Bytes>(row.at("video")) ||
            std::get<mpds::Bytes>(row.at("video")).empty())
            throw std::runtime_error("Dataset codec decode returned empty frame");
    }
    dataset.close().get();
}

// Independent pixel-exact oracle: the MP4 fixture contains VFR H.264 with
// three B-frames and open GOPs. Its presentation-order raw output is decoded
// by the FFmpeg command-line decoder, not by MPDS or GStreamer. Exercise
// arbitrary seeks through Dataset and compare all Y, U, and V bytes.
void test_direct_ffmpeg_reference(const std::string& filename = std::string(MPDS_FIXTURE_DIR) +
                                                                "/multi_codec.mp4",
                                  std::size_t track_index = 1, int random_queries = 80) {
#ifdef MPDS_TEST_FFMPEG
    const std::string command = std::string("\"") + MPDS_TEST_FFMPEG +
                                "\" -nostdin -hide_banner -loglevel error -i \"" + filename +
                                "\" -map 0:" + std::to_string(track_index) +
                                " -fps_mode passthrough -pix_fmt yuv420p -f rawvideo -";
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
    auto storage = std::make_shared<mpds::av::MP4Container>(io);
    const auto track = storage->tracks().at(track_index);
    const auto ticks = storage->timestamps(track_index);
    const std::size_t frame_size = track.width * track.height * 3 / 2;
    if (ticks.size() < 12 || bytes.size() != ticks.size() * frame_size)
        throw std::runtime_error("independent FFmpeg reference is incomplete");

    // Verify both paths: queued is a control, direct is the optimized path.
    for (const auto mode :
         {mpds::av::detail::GStreamerInputMode::Queued, mpds::av::detail::GStreamerInputMode::Direct}) {
        // Use independent container readers for independent codec sessions;
        // this also tests reopen behavior without sharing a GPAC cursor.
        auto session_storage = std::make_shared<mpds::av::MP4Container>(io);
        mpds::test::DatasetFixture dataset(session_storage, test_schedule());
        auto pipeline = avc_decoder_pipeline(4);
        pipeline.input_mode = mode;
        dataset
            .attach_codec("video", track_index,
                          std::shared_ptr<mpds::test::CodecCollector>(
                              mpds::test::make_gstreamer_codec(std::move(pipeline))))
            .get();
        auto verify = [&](std::size_t i) {
            const auto timestamp = mpds::Timestamp(ticks.at(i), track.timescale);
            const auto row = dataset.read(timestamp).get();
            if (!row.contains("video"))
                throw std::runtime_error(
                    std::string("missing reference frame ") + std::to_string(i) + " mode=" +
                    (mode == mpds::av::detail::GStreamerInputMode::Direct ? "direct" : "queued"));
            const auto& pixels = std::get<mpds::Bytes>(row.at("video"));
            const auto expected = bytes.begin() + i * frame_size;
            if (pixels.size() != frame_size ||
                !std::equal(pixels.begin(), pixels.end(), expected)) {
                std::size_t diff = 0;
                int max_delta = 0;
                for (std::size_t j = 0; j < std::min(pixels.size(), frame_size); ++j) {
                    const int delta = std::abs(static_cast<int>(pixels[j]) - expected[j]);
                    diff += delta != 0;
                    max_delta = std::max(max_delta, delta);
                }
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
                    std::to_string(i) + ", pixel differences=" + std::to_string(diff) +
                    ", max delta=" + std::to_string(max_delta) +
                    ", closest frame=" + std::to_string(closest));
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
        {"testsrc2=size=1280x720:rate=30:duration=1.5", 24, 24},
        {"testsrc2=size=1920x1080:rate=30000/1001:duration=1.3", 28, 18},
    };
    if (std::getenv("MPDS_TEST_4K"))
        cases.push_back({"testsrc2=size=3840x2160:rate=30:duration=0.7", 16, 8});
    for (const auto& item : cases) {
        char path[] = "/tmp/mpds-direct-h264-XXXXXX";
        const int fd = mkstemp(path);
        if (fd < 0)
            throw std::runtime_error("could not create temporary H264 fixture");
        close(fd);

        struct Cleanup {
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
        mpds::test::DatasetFixture dataset(file, mpds::av::MP4Container::Mode::Write,
                                           test_schedule());
        mpds::av::TrackInfo track;
        track.timescale = 30000;
        // Dimensions arrive with the negotiated encoder parameters.
        track.width = 0;
        track.height = 0;
        dataset
            .add_track("camera", track,
                       std::shared_ptr<mpds::test::CodecCollector>(
                           mpds::test::make_gstreamer_codec(encoder_pipeline(bframes, 30))))
            .get();
        for (int i = 0; i < frames; ++i)
            dataset
                .write(
                    mpds::Timestamp(i + first_frame, 25),
                    {{"camera", mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 17))}})
                .get();
        dataset.close().get();
    }
    mpds::av::MP4Container check(file);
    if (check.count(0) != frames || check.codec_parameters(0).codec != mpds::av::CodecId::H264 ||
        check.tracks().at(0).width != 64 || check.tracks().at(0).height != 64)
        throw std::runtime_error("Dataset deferred H264 track creation failed");
    const auto times = check.timestamps(0);
    for (std::size_t i = 0; i < times.size(); ++i)
        if (times[i] != (static_cast<std::int64_t>(i) + first_frame) * 1200)
            throw std::runtime_error("Dataset encoded H264 PTS changed at frame " +
                                     std::to_string(i) + " bframes=" + std::to_string(bframes));
    if (bframes > 0 && first_frame == 0 && check.read_sample(0, 0).dts.value() >= 0)
        throw std::runtime_error("B-frame initial negative DTS was not preserved");
    bool reordered = false;
    auto decoder = mpds::test::make_gstreamer_codec(minimal ? avc_decoder_pipeline(workers)
                                                            : decoder_pipeline());
    const auto stored = check.codec_parameters(0);
    decoder->configure_input(stored);
    for (std::size_t i = 0; i < check.count(0); ++i) {
        auto sample = check.read_sample(0, i);
        reordered |= sample.dts.has_value() && sample.timestamp != sample.dts.value();
        decoder->submit({sample.payload, mpds::utils::Fraction(sample.timestamp, 30000),
                         mpds::utils::Fraction(sample.dts.value_or(sample.timestamp), 30000),
                         std::nullopt, sample.keyframe});
    }
    if (bframes > 0 && !reordered)
        throw std::runtime_error("MP4 encoder did not preserve B-frame reordering");
    decoder->finish();
    if (collect(*decoder).size() != frames)
        throw std::runtime_error("MP4 encoder output could not be decoded");
    auto reopened = std::make_shared<mpds::av::MP4Container>(file);
    mpds::test::DatasetFixture reader(reopened, test_schedule());
    reader
        .attach_codec("camera", 0,
                      std::shared_ptr<mpds::test::CodecCollector>(mpds::test::make_gstreamer_codec(
                          minimal ? avc_decoder_pipeline(workers) : decoder_pipeline())))
        .get();
    auto check_frame = [&](int i) {
        const auto row = reader.read(mpds::Timestamp(i + first_frame, 25)).get();
        const auto& pixels = std::get<mpds::Bytes>(row.at("camera"));
        if (pixels.size() != 64 * 64 * 3 / 2 ||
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
        mpds::av::Bytes pixels(64 * 64 * 3 / 2, 128);
        std::fill(pixels.begin(), pixels.begin() + 64 * 64, static_cast<std::uint8_t>(i * 12));
        mpds::test::MediaBuffer input;
        input.image = mpds::av::image_from_i420(64, 64, std::move(pixels));
        input.pts = mpds::utils::Fraction(i, 25);
        input.duration = N(40'000'000);
        encoder->submit(std::move(input));
    }
    encoder->finish();
    const auto packets = collect(*encoder);
    if (packets.size() != 12)
        throw std::runtime_error("typed Image encoder lost frames");
    const auto params = encoder->output_parameters();
    if (!params || params->codec != mpds::av::CodecId::H264)
        throw std::runtime_error("typed Image H.264 output negotiation failed");
    auto decoder = mpds::test::make_gstreamer_codec(decoder_pipeline());
    decoder->configure_input(*params);
    for (const auto& packet : packets)
        decoder->submit({packet.data, packet.pts, packet.dts, packet.duration, packet.keyframe});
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
        mpds::test::DatasetFixture dataset(file, mpds::av::MP4Container::Mode::Write,
                                           test_schedule());
        mpds::av::TrackInfo track;
        track.timescale = 30000;
        dataset
            .add_track("camera", track,
                       std::shared_ptr<mpds::test::CodecCollector>(
                           mpds::test::make_gstreamer_codec(encoder_pipeline(bframes, 12))))
            .get();
        for (int i = 0; i < frames; ++i)
            dataset
                .write(
                    mpds::Timestamp(i, 25),
                    {{"camera", mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 17))}})
                .get();
        dataset.close().get();
        return file;
    };
    mpds::av::MP4Container a(make_file(0)), b(make_file(2));
    const auto a_codec = a.codec_parameters(0);
    const auto b_codec = b.codec_parameters(0);
    if (a_codec.extradata.empty() || b_codec.extradata.empty() ||
        a_codec.extradata == b_codec.extradata)
        throw std::runtime_error("direct codec test lacks distinct AVC headers");
    auto codec = mpds::test::make_gstreamer_codec(avc_decoder_pipeline(4));
    std::vector<mpds::test::MediaBuffer> reference;
    for (auto* input : {&a, &b, &a, &b}) {
        codec->reset();
        const auto stored = input->codec_parameters(0);
        codec->configure_input(stored);
        for (std::size_t i = 0; i < input->count(0); ++i) {
            const auto sample = input->read_sample(0, i);
            codec->submit({sample.payload, mpds::utils::Fraction(sample.timestamp, 30000),
                           mpds::utils::Fraction(sample.dts.value_or(sample.timestamp), 30000),
                           std::nullopt, sample.keyframe});
        }
        codec->finish();
        const auto output = collect(*codec);
        if (output.size() != frames)
            throw std::runtime_error("direct codec reconfiguration lost frames");
        for (int i = 0; i < frames; ++i)
            if (output[i].pts != mpds::utils::Fraction(i, 25) ||
                output[i].data.size() != 64 * 64 * 3 / 2 ||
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
    codec->configure_input(b_codec);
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

    for (std::size_t i = 0; i < b.count(0); ++i) {
        const auto sample = b.read_sample(0, i);
        codec->submit({sample.payload, mpds::utils::Fraction(sample.timestamp, 30000),
                       mpds::utils::Fraction(sample.dts.value_or(sample.timestamp), 30000),
                       std::nullopt, sample.keyframe});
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
    auto typed = mpds::av::detail::make_gstreamer_decoder(avc_decoder_pipeline(4), test_schedule());
    for (auto* source : {&a, &b, &a, &b}) {
        const auto parameters = source->codec_parameters(0);
        typed->decode({mpds::av::decoder_config(parameters), {}});
        for (std::size_t i = 0; i < source->count(0); ++i) {
            const auto sample = source->read_sample(0, i);
            typed->decode({{}, mpds::av::Packet{sample.payload, mpds::utils::Fraction(sample.timestamp, 30000),
                           std::nullopt,
                           sample.keyframe ? mpds::av::PacketType::Key
                                           : mpds::av::PacketType::Delta,
                           mpds::utils::Fraction(sample.dts.value_or(sample.timestamp), 30000)}});
        }
        typed->flush().get();
        int count = 0;
        while (auto frame = typed->try_receive()) {
            const auto timestamp = mpds::utils::Fraction(count, 25);
            const auto pixels = mpds::av::pack_i420(frame->image());
            if (frame->timestamp != timestamp || pixels.size() != 64 * 64 * 3 / 2 ||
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
            file, mpds::av::MP4Container::Mode::Write, test_schedule(),
            [](const mpds::FeatureInfo& feature) {
                const auto front = feature.name == "front";
                return std::shared_ptr<mpds::test::CodecCollector>(mpds::test::make_gstreamer_codec(
                    encoder_pipeline(front ? 0 : 2, front ? 5 : 7)));
            });
        writer
            .set_metadata(
                R"({"features":{"front":{"type":"video/h264","index":0,"time_base":"1/30000"},"rear":{"type":"video/h264","index":1,"time_base":"1/30000"}}})")
            .get();
        for (int i = 0; i < frames; ++i) {
            mpds::Row row{
                {"front", mpds::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 5))}};
            if (i >= rear_origin)
                row.emplace("rear", mpds::Bytes(64 * 64 * 3 / 2,
                                                static_cast<std::uint8_t>((i - rear_origin) * 7)));
            writer.write(mpds::Timestamp(i, 25), std::move(row)).get();
        }
        writer.close().get();
    }
    auto storage = std::make_shared<mpds::av::MP4Container>(file);
    if (storage->count(0) != frames || storage->count(1) != frames - rear_origin)
        throw std::runtime_error("two-track H264 sample counts differ from submitted rows");
    bool different_sync_boundaries = false;
    for (int i = rear_origin; i < frames; ++i)
        different_sync_boundaries |= storage->read_sample(0, i).keyframe !=
                                     storage->read_sample(1, i - rear_origin).keyframe;
    if (!different_sync_boundaries)
        throw std::runtime_error("two-track H264 test lacks mismatched GOP boundaries");

    mpds::test::DatasetFixture reader(
        storage, test_schedule(), [minimal, workers](const mpds::FeatureInfo&) {
            return std::shared_ptr<mpds::test::CodecCollector>(mpds::test::make_gstreamer_codec(
                minimal ? avc_decoder_pipeline(workers) : decoder_pipeline()));
        });
    auto verify = [&](const mpds::Row& row, int i) {
        const auto check = [&](const char* name, int marker) {
            const auto& pixels = std::get<mpds::Bytes>(row.at(name));
            if (pixels.size() != 64 * 64 * 3 / 2 ||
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
        verify(reader.read(mpds::Timestamp(2 * i + 1, 50), mpds::ReadMode::Previous).get(), i);
    }
    reader.close().get();
}

void test_decoder_caps_change(bool queued) {
    // Distinct H.264 encoder configurations must actually renegotiate caps,
    // even though seeks within the same stream retain FFmpeg's worker pool.
    struct EncodedStream {
        mpds::av::CodecParameters parameters;
        std::vector<mpds::test::MediaBuffer> packets;
    };

    std::vector<EncodedStream> streams;
    for (const int bframes : {0, 2}) {
        auto encoder = mpds::test::make_gstreamer_codec(encoder_pipeline(bframes, 5 + bframes));
        for (int i = 0; i < 18; ++i) {
            const auto marker = static_cast<std::uint8_t>(i * 8 + bframes);
            encoder->submit({mpds::av::Bytes(64 * 64 * 3 / 2, marker), mpds::utils::Fraction(i, 25),
                             std::nullopt, N(40'000'000), true});
        }
        encoder->finish();
        auto packets = collect(*encoder);
        const auto parameters = encoder->output_parameters();
        if (!parameters || parameters->extradata.empty() || packets.size() != 18)
            throw std::runtime_error("direct H264 reconfiguration fixture could not be encoded");
        streams.push_back({*parameters, std::move(packets)});
    }
    if (streams[0].parameters.extradata == streams[1].parameters.extradata)
        throw std::runtime_error("direct H264 reconfiguration fixture has identical codec data");

    auto pipeline = avc_decoder_pipeline(4);
    if (queued)
        pipeline.input_mode = mpds::av::detail::GStreamerInputMode::Queued;
    auto decoder = mpds::test::make_gstreamer_codec(std::move(pipeline));
    for (int generation = 0; generation < 6; ++generation) {
        const auto& stream = streams[generation % 2];
        decoder->reset();
        decoder->configure_input(stream.parameters);
        for (const auto& packet : stream.packets)
            decoder->submit(packet);
        decoder->finish();
        const auto decoded = collect(*decoder);
        if (decoded.size() != stream.packets.size())
            throw std::runtime_error("direct H264 decoder lost frames after changing codec data");
        for (int i = 0; i < static_cast<int>(decoded.size()); ++i) {
            const auto& frame = decoded[i];
            if (frame.pts != mpds::utils::Fraction(i, 25) || frame.data.size() != 64 * 64 * 3 / 2 ||
                std::abs(static_cast<int>(frame.data.front()) - (i * 8 + (generation % 2) * 2)) >
                    24)
                throw std::runtime_error("direct H264 decoder leaked or misdecoded a generation");
        }
    }
    decoder->reset();
    decoder->configure_input(streams[0].parameters);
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
    encoder_config.elements[0].properties.push_back({"byte-stream", 1});
    encoder_config.elements[1].properties.push_back({"config-interval", -1});
    encoder_config.output_caps = encoded_caps("video/x-h264", "byte-stream");
    auto encoder = mpds::test::make_gstreamer_codec(std::move(encoder_config));

    for (int i = 0; i < frames; ++i) {
        mpds::av::Bytes pixels(width * height * 3 / 2, static_cast<std::uint8_t>(i * 17));
        encoder->submit(
            {std::move(pixels), mpds::utils::Fraction(i, 25), std::nullopt, period, true});
    }
    encoder->finish();
    const auto encoded = collect(*encoder);
    const auto description = encoder->output_parameters();
    if (!description.has_value() || description->codec != mpds::av::CodecId::H264 ||
        description->bitstream_format != mpds::av::BitstreamFormat::AnnexB)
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
        if (decoded[i].data.size() != width * height * 3 / 2)
            throw std::runtime_error("unexpected decoded frame size");
    }
}

// Opt-in on hosts with real NVIDIA hardware. Exercise the public Dataset API
// end-to-end rather than merely testing that GStreamer factories are present.
// Keep this separate from portable software-decoder tests.
void test_nvidia_dataset_roundtrip(
    int bframes, mpds::av::detail::GStreamerInputMode mode,
    const std::shared_ptr<mpds::av::GStreamerCudaContext>& shared_context = {}, bool v4l2 = false) {
    constexpr int width = 320, height = 180, frames = 18, origin = 11;
    constexpr auto frame_size = width * height * 3 / 2;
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

    const mpds::av::detail::GStreamerCaps raw{"video/x-raw",
                                      {{"format", "NV12"}},
                                      {{"width", width}, {"height", height}},
                                      std::pair{25, 1}};
    mpds::test::Pipeline encoder{
        raw,
        {{"nvh264enc", {{"bframes", bframes}, {"gop-size", 8}}}, {"h264parse", {}}},
        encoded_caps()};
    mpds::test::Pipeline decoder{
        encoded_caps(),
        {{"h264parse", {}}, {"nvh264dec", {}}, {"cudadownload", {}}, {"videoconvert", {}}},
        mpds::av::detail::GStreamerCaps{"video/x-raw", {{"format", "I420"}}}};
    decoder.input_mode = mode;
    if (v4l2) {
        // H.264 Baseline (V4L2 default profile=0) forbids B-frames.
        // Thor R38.2 otherwise accepts num-B-Frames>0 and stalls on EOS.
        const std::vector<std::pair<std::string, int>> h264_properties =
            bframes ? std::vector<std::pair<std::string, int>>{{"iframeinterval", 8},
                                                               {"idrinterval", 8},
                                                               {"num-B-Frames", bframes},
                                                               {"profile", 2}}
                    : std::vector<std::pair<std::string, int>>{
                          {"iframeinterval", 8}, {"idrinterval", 8}, {"num-B-Frames", 0}};
        encoder.elements = {
            {"nvvidconv",
             {},
             mpds::av::detail::GStreamerCaps{
                 "video/x-raw", {{"format", "NV12"}}, {}, std::nullopt, "memory:NVMM"}},
            {"nvv4l2h264enc", h264_properties},
            {"h264parse", {}}};
        decoder.elements = {
            {"h264parse", {}},
            {"nvv4l2decoder", {}},
            {"nvvidconv", {}, mpds::av::detail::GStreamerCaps{"video/x-raw", {{"format", "I420"}}}}};
    } else {
        encoder.cuda_context = shared_context;
        decoder.cuda_context = shared_context;
    }

    auto file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::test::DatasetFixture writer(file, mpds::av::MP4Container::Mode::Write,
                                          test_schedule());
        mpds::av::TrackInfo track;
        track.timescale = 25000;
        writer
            .add_track("camera", track,
                       std::shared_ptr<mpds::test::CodecCollector>(
                           mpds::test::make_gstreamer_codec(encoder)))
            .get();
        for (int i = 0; i < frames; ++i) {
            mpds::Bytes pixels(frame_size, 128);
            std::fill_n(pixels.begin(), width * height, static_cast<std::uint8_t>(25 + i * 9));
            writer.write(mpds::Timestamp(i + origin, 25), {{"camera", std::move(pixels)}}).get();
        }
        writer.close().get();
    }

    auto container = std::make_shared<mpds::av::MP4Container>(file);
    if (container->count(0) != frames || container->codec_parameters(0).extradata.empty())
        throw std::runtime_error("NVENC did not produce an MP4 AVC stream");
    if (bframes > 0) {
        bool reordered = false;
        for (std::size_t i = 0; i < frames; ++i) {
            const auto sample = container->read_sample(0, i);
            reordered |= sample.dts.has_value() && *sample.dts != sample.timestamp;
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
        mpds::test::DatasetFixture software(std::make_shared<mpds::av::MP4Container>(file),
                                            test_schedule());
        mpds::test::Pipeline sw_decoder{
            encoded_caps(),
            {{"h264parse", {}}, {"avdec_h264", {}}, {"videoconvert", {}}},
            mpds::av::detail::GStreamerCaps{"video/x-raw", {{"format", "I420"}}}};
        software
            .attach_codec("camera", 0,
                          std::shared_ptr<mpds::test::CodecCollector>(
                              mpds::test::make_gstreamer_codec(std::move(sw_decoder))))
            .get();
        for (int i = 0; i < frames; ++i) {
            const auto row = software.read(mpds::Timestamp(i + origin, 25)).get();
            reference.push_back(std::get<mpds::Bytes>(row.at("camera")));
        }
        software.close().get();
    }
    mpds::test::DatasetFixture reader(container, test_schedule());
    reader
        .attach_codec(
            "camera", 0,
            std::shared_ptr<mpds::test::CodecCollector>(mpds::test::make_gstreamer_codec(decoder)))
        .get();
    const auto check = [&](int i) {
        const auto row = reader.read(mpds::Timestamp(i + origin, 25)).get();
        const auto& pixels = std::get<mpds::Bytes>(row.at("camera"));
        if (pixels.size() != frame_size || reference[i].size() != pixels.size())
            throw std::runtime_error("NVDEC frame size mismatch at " + std::to_string(i));
        const auto mismatch = std::mismatch(pixels.begin(), pixels.end(), reference[i].begin());
        if (mismatch.first != pixels.end())
            throw std::runtime_error("NVDEC differs from independent software H264 frame " +
                                     std::to_string(i) + " at byte " +
                                     std::to_string(mismatch.first - pixels.begin()));
    };
    for (int i = 0; i < frames; ++i)
        check(i);
    for (int i : {frames - 1, 0, 8, 3, 14, 1, frames - 2})
        check(i);
    reader.close().get();
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--native-image") {
        test_native_image_output();
        test_native_padded_image_input();
        test_native_nv12_input();
        return 0;
    }
    if (argc == 2) {
        auto arg = std::string_view(argv[1]);
        const bool b0_only = arg.ends_with("-b0");
        const bool b2_only = arg.ends_with("-b2");
        if (b0_only || b2_only)
            arg.remove_suffix(3);
        if (arg == "--jetson-v4l2" || arg == "--jetson-v4l2-direct" || arg == "--nvidia" ||
            arg == "--nvidia-direct" || arg == "--nvidia-shared" ||
            arg == "--nvidia-direct-shared") {
            const auto mode = arg.find("direct") != std::string_view::npos
                                  ? mpds::av::detail::GStreamerInputMode::Direct
                                  : mpds::av::detail::GStreamerInputMode::Queued;
            const auto v4l2 = arg.find("v4l2") != std::string_view::npos;
            const auto context = arg.find("shared") != std::string_view::npos
                                     ? mpds::av::make_gstreamer_cuda_context()
                                     : std::shared_ptr<mpds::av::GStreamerCudaContext>{};
            if (!b2_only)
                test_nvidia_dataset_roundtrip(0, mode, context, v4l2);
            if (!b0_only)
                test_nvidia_dataset_roundtrip(2, mode, context, v4l2);
            return 0;
        }
    }
    // Programmatic construction must validate factories and typed properties
    // without leaking elements from a partially assembled pipeline.
    for (auto config : {
             mpds::test::Pipeline{{"video/x-h264"}, {{"nonexistent-codec-factory", {}}}},
             mpds::test::Pipeline{{"video/x-h264"}, {{"identity", {{"nonexistent-property", 1}}}}},
             mpds::test::Pipeline{{"video/x-h264"}, {{"identity", {{"error-after", -2}}}}},
             mpds::test::Pipeline{{"video/x-raw", {}, {}, std::pair{25, 0}}, {{"identity", {}}}},
         }) {
        bool rejected_config = false;
        try {
            if (config.input_caps.media_type == "video/x-raw") {
                auto codec = mpds::av::detail::make_gstreamer_encoder(std::move(config), test_schedule());
                codec->configure({"avc1.4d001f", 64, 64});
            } else {
                auto codec = mpds::av::detail::make_gstreamer_decoder(std::move(config), test_schedule());
                codec->decode({mpds::av::VideoDecoderConfig{"avc1.4d001f"}, {}});
            }
        } catch (const std::exception&) {
            rejected_config = true;
        }
        if (!rejected_config)
            throw std::runtime_error("invalid programmatic GStreamer pipeline was accepted");
    }
    test_native_lifecycle();
    test_typed_pending_flush_cancellation();
    test_typed_native_flush();
    test_parallel_direct_encoders();
    test_typed_ordered_reconfigure();
    test_typed_decoder_reuse(false);
    test_typed_decoder_reuse(true);
    test_reset_changes_decoder_codec(false);
    test_reset_changes_decoder_codec(true);
    test_bframes();
    test_typed_image_encoder();
    test_mp4_decoder_bridge();
    test_mp4_decoder_bridge(true);
    test_dataset_h264_write(0);
    test_dataset_h264_write(2);
    test_dataset_h264_write(2, 25);
    test_dataset_two_h264_tracks();
    // The optimized AVC path must also handle negative DTS, nonzero origins,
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
    test_native_padded_image_input();
    test_native_nv12_input();
    test_direct_codec_reconfigure();
    test_async_backend_error();
    test_decoder_caps_change(false);
    test_decoder_caps_change(true);
    auto frame_threaded = decoder_pipeline();
    frame_threaded.elements[1].properties = {{"max-threads", 4}, {"thread-type", 1}};
    test_dataset_codec_read(1, std::move(frame_threaded));
    if (gst_element_factory_find("avdec_h265") && gst_element_factory_find("h265parse"))
        test_dataset_codec_read(2, decoder_pipeline(true));
    // AVC-formatted output must expose the extradata record required by MP4.
    if (gst_element_factory_find("x264enc") && gst_element_factory_find("h264parse")) {
        auto avc_encoder = mpds::test::make_gstreamer_codec(encoder_pipeline(0, 12));
        for (int i = 0; i < 8; ++i)
            avc_encoder->submit(
                {mpds::av::Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(i * 13)),
                 mpds::utils::Fraction(i, 25), std::nullopt, N(40'000'000), true});
        avc_encoder->finish();
        const auto packets = collect(*avc_encoder);
        if (packets.size() != 8)
            throw std::runtime_error("GStreamer AVC encoder lost output");
        const auto description = avc_encoder->output_parameters();
        if (!description.has_value() || description->codec != mpds::av::CodecId::H264 ||
            description->bitstream_format != mpds::av::BitstreamFormat::LengthPrefixedNAL ||
            description->extradata.empty())
            throw std::runtime_error("GStreamer AVC configuration was not negotiated");
    }
}
