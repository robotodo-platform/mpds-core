// SPDX-License-Identifier: Apache-2.0
#include "../../support/codec_collector.hpp"
#include "../../support/dataset_fixture.hpp"
#include "../../support/test_executor.hpp"
#include "../../support/test_image.hpp"
#include "mpds/codecs/common.hpp"
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"

#include <algorithm>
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

namespace {
mpds::codecs::detail::GStreamerCaps encoded_caps(const char* codec = "video/x-h264",
                                                 const char* format = "avc") {
    return {.media_type = codec, .strings = {{"stream-format", format}, {"alignment", "au"}}};
}

void test_typed_pending_flush_cancellation() {
    using namespace mpds::codecs;
    TestExecutor executor;
    auto encoder = make_gstreamer_encoder({}, {}, executor.schedule());
    if (encoder->state() != CodecState::Unconfigured)
        throw std::runtime_error("new encoder is not unconfigured");
    encoder->configure({.codec_id = "", .width = 64, .height = 64});
    if (encoder->state() != CodecState::Configured)
        throw std::runtime_error("configured encoder has the wrong state");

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
    if (!canceled)
        throw std::runtime_error("reset did not cancel a queued native encoder flush");
    if (encoder->state() != CodecState::Unconfigured || encoder->encode_queue_size() != 0)
        throw std::runtime_error("encoder reset did not return to an empty unconfigured state");

    encoder->configure({.codec_id = "", .width = 64, .height = 64});
    encoder->encode({
        .image = mpds::test::image_from_luma(64, 64, Bytes(64 * 64 * 3 / 2, 128)),
        .timestamp = mpds::utils::Fraction(0, 25),
    });
    encoder->flush().get();
    auto output = encoder->try_receive();
    if (!output || !output->packet || !output->config)
        throw std::runtime_error("reconfigured encoder failed after canceled flush");

    auto waiting = make_gstreamer_encoder({}, {}, executor.schedule());
    waiting->configure({.codec_id = "", .width = 64, .height = 64});
    auto pending_wait = waiting->wait_for_output();
    pending_wait.start();
    waiting->close();
    bool wait_canceled = false;
    try {
        pending_wait.get();
    } catch (const std::exception&) {
        wait_canceled = true;
    }
    if (!wait_canceled || waiting->state() != CodecState::Closed ||
        waiting->encode_queue_size() != 0)
        throw std::runtime_error(
            "encoder close did not cancel pending output wait and clear state");
    waiting->close();
}

// Decoder input must not depend on the MPDS executor making progress.
void test_parallel_direct_encoders() {
    using namespace mpds::codecs;
    TestExecutor first_executor, second_executor;
    auto make = [](TestExecutor& executor) {
        auto encoder = make_gstreamer_encoder(
            "x264enc", {.properties = {{"bframes", "2"}, {"key-int-max", "12"}}},
            executor.schedule());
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

void test_reordered_variable_timestamps() {
    using namespace mpds::codecs;
    using mpds::utils::Fraction;

    auto encoder = make_gstreamer_encoder(
        "x264enc", {.properties = {{"bframes", "2"}, {"key-int-max", "12"}}}, test_schedule());
    encoder->configure({.codec_id = "", .width = 64, .height = 64});

    std::vector<Fraction> expected;
    for (int i = 0; i < 12; ++i) {
        const auto pts = Fraction(5, 7) + Fraction(3 * i + i / 3, 75);
        expected.push_back(pts);
        auto pixels = Bytes(64 * 64 * 3 / 2, 128);
        std::fill_n(pixels.begin(), 64 * 64, static_cast<std::uint8_t>(40 + i * 10));
        encoder->encode(
            {.image = mpds::test::image_from_luma(64, 64, std::move(pixels)), .timestamp = pts});
    }
    encoder->flush().get();

    auto decoder = make_gstreamer_decoder({}, {}, test_schedule());
    std::vector<Fraction> encoded;
    bool reordered = false;
    while (auto sample = encoder->try_receive()) {
        if (!sample->packet)
            throw std::runtime_error("x264enc omitted encoded packet");
        encoded.push_back(sample->packet->timestamp);
        reordered |= sample->packet->decode_timestamp &&
                     *sample->packet->decode_timestamp != sample->packet->timestamp;
        decoder->decode(std::move(*sample));
    }
    std::sort(encoded.begin(), encoded.end());
    if (encoded != expected || !reordered)
        throw std::runtime_error("x264enc changed variable presentation times or lost B-frames");

    decoder->flush().get();
    std::vector<Fraction> decoded;
    while (auto frame = decoder->try_receive())
        decoded.push_back(frame->timestamp);
    if (decoded != expected)
        throw std::runtime_error("GStreamer decoder changed variable presentation times");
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
                                .input_format = mpds::ImageFormat::GRAY8});
        auto pixels = Bytes(64 * 64 * 3 / 2, 128);
        std::fill_n(pixels.begin(), 64 * 64, static_cast<std::uint8_t>(32 + i * 9));
        std::shared_ptr<const mpds::Image> image;
        if (i < 6)
            image = mpds::test::image_from_luma(64, 64, std::move(pixels));
        else {
            pixels.resize(64 * 64);
            image = std::make_shared<mpds::TensorImage>(
                64, 64, mpds::ImageFormat::GRAY8, mpds::Buffer::from_vector(std::move(pixels)));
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
    auto decoder = make_gstreamer_decoder({}, {}, test_schedule());
    std::size_t encoded = 0;
    while (auto sample = encoder->try_receive()) {
        decoder->decode(std::move(*sample));
        ++encoded;
    }
    if (encoded != 12)
        throw std::runtime_error("reconfigured encoder lost input frames");
    try {
        decoder->flush().get();
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("reconfigure decoder flush: ") + e.what());
    }
    std::array<bool, 12> seen{};
    std::size_t decoded = 0;
    while (auto frame = decoder->try_receive()) {
        int index = 0;
        while (index < 12 && frame->timestamp != mpds::utils::Fraction(index, 25))
            ++index;
        if (index < 0 || index >= 12 || seen[static_cast<std::size_t>(index)])
            throw std::runtime_error("reconfigured decoder changed timestamps");
        seen[static_cast<std::size_t>(index)] = true;
        const auto pixels = mpds::test::image_bytes(*frame->image);
        if (pixels.size() != 64 * 64 * 3 ||
            std::abs(int(pixels.front()) - (32 + index * 9)) > 24)
            throw std::runtime_error("reconfigured decoder lost frame content");
        ++decoded;
    }
    if (decoded != 12)
        throw std::runtime_error("reconfigured decoder lost frames");
}

// Strided input images must preserve visible pixels through encoding.
void test_native_padded_image_input() {
    using namespace mpds::codecs;
    constexpr std::uint32_t width = 66, height = 34;
    constexpr std::size_t pitch = 208;

    auto encoder = make_gstreamer_encoder(
        "x264enc", {.properties = {{"bframes", "0"}}}, test_schedule());
    encoder->configure({.codec_id = "", .width = width, .height = height});
    for (int i = 0; i < 8; ++i) {
        Bytes storage(pitch * height, 0xe7);
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x)
                std::fill_n(storage.data() + y * pitch + 3 * x, 3,
                            static_cast<std::uint8_t>(i * 8 + x + 3 * y));
        encoder->encode({
            .image = std::make_shared<mpds::TensorImage>(
                width, height, mpds::ImageFormat::RGB24,
                mpds::Buffer::from_vector(std::move(storage)), pitch),
            .timestamp = mpds::utils::Fraction(i, 25),
        });
    }
    encoder->flush().get();

    auto decoder = make_gstreamer_decoder("avdec_h264", {}, test_schedule());
    decoder->set_output_format(mpds::ImageFormat::RGB24);
    std::size_t submitted = 0;
    while (auto sample = encoder->try_receive()) {
        decoder->decode(std::move(*sample));
        ++submitted;
    }
    if (submitted != 8)
        throw std::runtime_error("strided encoder lost frames");
    decoder->flush().get();

    std::size_t decoded = 0;
    while (auto frame = decoder->try_receive()) {
        if (!frame->image || frame->image->width() != width ||
            frame->image->height() != height ||
            frame->timestamp != mpds::utils::Fraction(decoded, 25))
            throw std::runtime_error("strided image lost dimensions or timestamp");
        const auto pixels = mpds::test::image_bytes(*frame->image);
        const auto expected = static_cast<int>(decoded * 8 + 10 + 3 * 10);
        if (pixels.size() != width * height * 3 ||
            std::abs(static_cast<int>(pixels[(10 * width + 10) * 3]) - expected) > 25)
            throw std::runtime_error("strided image roundtrip corrupted visible pixels");
        ++decoded;
    }
    if (decoded != 8)
        throw std::runtime_error("strided decoder lost frames");
}


void test_native_nv12_input() {
    using namespace mpds::codecs;
    for (const auto* raw : {"I420", "NV12", "Y444"}) {
        auto encoder = make_gstreamer_encoder(
            "x264enc", {.properties = {{"bframes", "0"}}, .pixel_format = raw, .framerate = std::pair{30, 1}}, test_schedule());
        encoder->configure({.codec_id = "", .width = 64, .height = 64});
        for (int i = 0; i < 8; ++i)
            encoder->encode({
                .image = mpds::test::image_from_luma(64, 64, mpds::Bytes(64 * 64, i * 11)),
                .timestamp = mpds::utils::Fraction(i, 30),
                .duration = mpds::utils::Fraction(i + 1, 300),
            });
        encoder->flush().get();
        std::vector<VideoSample> samples;
        while (auto sample = encoder->try_receive())
            samples.push_back(std::move(*sample));
        if (samples.size() != 8 || !samples[0].config)
            throw std::runtime_error("requested encoder input format failed");
        auto decoder = make_gstreamer_decoder({}, {}, test_schedule());
        int index = 0;
        for (auto& sample : samples) {
            if (!sample.packet ||
                sample.packet->duration != mpds::utils::Fraction(++index, 300))
                throw std::runtime_error("encoder lost exact presentation duration");
            decoder->decode(std::move(sample));
        }
        decoder->flush().get();
        int received = 0;
        while (auto frame = decoder->try_receive()) {
            if (frame->timestamp != mpds::utils::Fraction(received, 30) ||
                frame->duration != mpds::utils::Fraction(received + 1, 300))
                throw std::runtime_error("decoder lost exact frame timing");
            if (!frame->image || frame->image->format() != mpds::ImageFormat::RGB)
                throw std::runtime_error("decoder did not return RGB logical Image");
            ++received;
        }
        if (received != 8)
            throw std::runtime_error("requested encoder format did not round-trip");
    }
}

void test_native_planar_images() {
    using namespace mpds::codecs;
    // Non-4-byte-aligned chroma strides exercise native GstVideoMeta layouts.
    constexpr std::uint32_t width = 66, height = 34;
    for (const auto format : {mpds::ImageFormat::YUV420P, mpds::ImageFormat::NV12}) {
        auto encoder = make_gstreamer_encoder(
            "x264enc",
            {.properties = {{"bframes", "0"}},
             .pixel_format = format == mpds::ImageFormat::YUV420P ? "I420" : "NV12"},
            test_schedule());
        encoder->configure(
            {.codec_id = "", .width = width, .height = height, .input_format = format});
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
        decoder->set_output_format(format);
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
            if (!image || image->format() != format || image->width() != width ||
                image->height() != height)
                throw std::runtime_error("decoded planar Image has wrong format/dimensions");
            bool rejected = false;
            try {
                (void)image->tensor();
            } catch (const std::logic_error&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("planar tensor access implicitly converted image format");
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
             .pixel_format = format == mpds::ImageFormat::YUV420P ? "I420" : "NV12"},
            test_schedule());
        passthrough->configure(
            {.codec_id = "", .width = width, .height = height, .input_format = format});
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

void test_nvenc_rgb_gray_inputs(bool v4l2 = false) {
    using namespace mpds::codecs;
    constexpr std::uint32_t width = 320, height = 180;
    constexpr std::array<int, 3> rgb_color{40, 110, 190};
    for (const auto format : {mpds::ImageFormat::RGB24, mpds::ImageFormat::GRAY8}) {
        GStreamerEncoderOptions options;
        if (!v4l2)
            options.device = mpds::Device{.type = mpds::DeviceType::CUDA, .index = 0};
        auto encoder = make_gstreamer_encoder(v4l2 ? "nvv4l2h264enc" : "nvh264enc",
                                              std::move(options), test_schedule());
        encoder->configure(
            {.codec_id = "", .width = width, .height = height, .input_format = format});
        for (int i = 0; i < 4; ++i) {
            const auto channels = format == mpds::ImageFormat::RGB24 ? 3u : 1u;
            auto pixels =
                mpds::Bytes(width * height * channels, static_cast<std::uint8_t>(30 + i * 30));
            if (v4l2 && format == mpds::ImageFormat::RGB24)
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
            if (frame->timestamp != mpds::utils::Fraction(decoded, 25))
                throw std::runtime_error("NVENC changed input presentation timestamps");
            if (!frame->image || frame->image->format() != mpds::ImageFormat::RGB24)
                throw std::runtime_error("NVENC RGB/Gray input decoded incorrectly");
            const auto tensor = frame->image->tensor();
            const auto& view = tensor->view();
            if (view.ndim != 3 || view.shape[0] != height || view.shape[1] != width ||
                view.shape[2] != 3)
                throw std::runtime_error("NVENC decoded tensor shape mismatch");
            if (v4l2 && format == mpds::ImageFormat::RGB24) {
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
    for (const auto format : {mpds::ImageFormat::NV12, mpds::ImageFormat::RGB24}) {
        const bool rgb = format == mpds::ImageFormat::RGB24;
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
                if (tensor->view().device.device_type != kDLCUDA ||
                    tensor->view().device.device_id != 0)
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
            {.codec_id = "", .width = width, .height = height, .input_format = format});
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
            if (!frame->image || frame->image->format() != mpds::ImageFormat::RGB24)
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
    bool v4l2 = false, bool irregular = false) {
    constexpr int width = 320, height = 180, frames = 18, origin = 11;
    const auto timestamp = [irregular](int i) {
        return mpds::Timestamp(i + origin, 25) +
               (irregular && i % 2 ? mpds::Timestamp(1, 1001) : mpds::Timestamp{});
    };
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
                                                         {"num-Ref-Frames", "2"},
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
        track.timescale = irregular ? 25025 : 25000;
        writer
            .add_track("camera", track,
                       std::shared_ptr<mpds::test::CodecCollector>(
                           mpds::test::make_gstreamer_codec(encoder)))
            .get();
        for (int i = 0; i < frames; ++i) {
            mpds::Bytes pixels(frame_size, 128);
            std::fill_n(pixels.begin(), width * height, static_cast<std::uint8_t>(25 + i * 9));
            writer
                .write(timestamp(i),
                       {{"camera", mpds::test::image_from_luma(width, height, std::move(pixels))}})
                .get();
        }
        writer.close().get();
    }

    auto container = std::make_shared<mpds::container::MP4Container>(file);
    if (container->count_samples(0) != frames ||
        std::get<mpds::codecs::VideoConfig>(*container->read(0, 0).config).codec_privdata.empty())
        throw std::runtime_error("NVENC did not produce a complete MP4 AVC stream: " +
                                 std::to_string(container->count_samples(0)) + " / " +
                                 std::to_string(frames) + " samples");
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
    if (!v4l2) {
        // Check the decoder independently of the color-conversion algorithm.
        // NV12 -> I420 only rearranges chroma planes; decoded YUV must match
        // the independent software decoder exactly, including B-frame order.
        auto decode_yuv = [&](const char* plugin) {
            auto codec = mpds::codecs::make_gstreamer_decoder(plugin, {}, test_schedule());
            codec->set_output_format(mpds::ImageFormat::YUV420P);
            for (int i = 0; i < frames; ++i) {
                auto stored = container->read(0, i, i == 0);
                mpds::codecs::VideoSample sample{.packet = std::move(stored.packet)};
                if (stored.config)
                    sample.config = std::get<mpds::codecs::VideoConfig>(*stored.config);
                codec->decode(std::move(sample));
            }
            codec->flush().get();
            std::vector<mpds::Bytes> values;
            while (auto frame = codec->try_receive())
                values.push_back(mpds::test::image_bytes(frame->image));
            codec->close();
            return values;
        };
        const auto software_yuv = decode_yuv("avdec_h264");
        const auto hardware_yuv = decode_yuv("nvh264dec");
        if (software_yuv.size() != frames || hardware_yuv != software_yuv)
            throw std::runtime_error("NVDEC YUV differs from independent software H264");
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
            const auto row = software.read(timestamp(i)).get();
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
        const auto row = reader.read(timestamp(i)).get();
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

    // Exercise the selected public encoder and decoder as an actual roundtrip.
    auto encoder = make_gstreamer_encoder(
        "x264enc", GStreamerEncoderOptions{.properties = {{"bframes", "0"}}}, schedule);
    if (encoder->state() != CodecState::Unconfigured)
        throw std::runtime_error("new encoder is not unconfigured");
    encoder->configure({.codec_id = "", .width = 64, .height = 64});
    if (encoder->state() != CodecState::Configured)
        throw std::runtime_error("encoder configure did not enter Configured");
    for (int i = 0; i < 3; ++i) {
        encoder->encode(
            VideoFrame{
                .image = mpds::test::image_from_luma(
                    64, 64, Bytes(64 * 64 * 3 / 2, static_cast<std::uint8_t>(60 + i * 50))),
                .timestamp = mpds::utils::Fraction(i, 25),
            },
            i == 0);
    }
    encoder->flush().get();
    if (encoder->state() != CodecState::Configured)
        throw std::runtime_error("encoder flush changed its configured state");

    std::vector<VideoSample> encoded;
    std::size_t packets = 0;
    while (auto sample = encoder->try_receive()) {
        if (sample->packet)
            ++packets;
        encoded.push_back(std::move(*sample));
    }
    encoder->close();
    if (encoder->state() != CodecState::Closed || encoder->encode_queue_size() != 0)
        throw std::runtime_error("encoder close did not enter Closed");
    if (packets != 3)
        throw std::runtime_error("GStreamer encoder lost pictures");

    auto decoder = make_gstreamer_decoder(
        "avdec_h264",
        GStreamerDecoderOptions{.device = mpds::Device{.type = mpds::DeviceType::CPU, .index = 0}},
        schedule);
    if (decoder->state() != CodecState::Unconfigured)
        throw std::runtime_error("new decoder is not unconfigured");
    decoder->set_output_format(mpds::ImageFormat::L);
    if (encoded.empty() || !encoded.front().config)
        throw std::runtime_error("encoder omitted initial decoder configuration");
    decoder->decode({.config = encoded.front().config, .packet = std::nullopt});
    if (decoder->state() != CodecState::Configured)
        throw std::runtime_error("decoder configuration did not enter Configured");
    decoder->reset();
    if (decoder->state() != CodecState::Unconfigured || decoder->decode_queue_size() != 0)
        throw std::runtime_error("decoder reset did not return to an empty unconfigured state");
    for (auto& sample : encoded)
        decoder->decode(std::move(sample));
    if (decoder->state() != CodecState::Configured)
        throw std::runtime_error("decoder input did not enter Configured");
    decoder->flush().get();
    if (decoder->state() != CodecState::Configured)
        throw std::runtime_error("decoder flush changed its configured state");
    std::array<bool, 3> seen{};
    std::size_t decoded = 0;
    while (auto frame = decoder->try_receive()) {
        int i = 0;
        while (i < 3 && frame->timestamp != mpds::utils::Fraction(i, 25))
            ++i;
        if (i < 0 || i >= 3 || seen[static_cast<std::size_t>(i)])
            throw std::runtime_error("GStreamer decoder returned an unexpected frame");
        seen[static_cast<std::size_t>(i)] = true;
        const auto bytes = mpds::test::image_bytes(frame->image);
        if (bytes.size() != 64 * 64 || std::abs(int(bytes.front()) - (60 + i * 50)) > 24)
            throw std::runtime_error("GStreamer decoder returned incorrect pixels");
        ++decoded;
    }
    decoder->close();
    if (decoder->state() != CodecState::Closed || decoder->decode_queue_size() != 0)
        throw std::runtime_error("decoder close did not enter Closed");
    if (decoded != 3)
        throw std::runtime_error("GStreamer decoder lost pictures");

    // An invalid backend plugin must fail rather than silently fall back.
    bool rejected = false;
    try {
        auto missing = make_gstreamer_encoder("mpds-invalid-plugin", {}, schedule);
        missing->configure({.codec_id = "", .width = 64, .height = 64});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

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
    if (argc == 2 && std::string_view(argv[1]) == "--jetson-v4l2-vfr") {
        test_nvidia_dataset_roundtrip(0, {}, true, true);
        return;
    }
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
    test_gstreamer_codec_backend();
    test_typed_pending_flush_cancellation();
    test_parallel_direct_encoders();
    test_reordered_variable_timestamps();
    test_typed_ordered_reconfigure();
}
