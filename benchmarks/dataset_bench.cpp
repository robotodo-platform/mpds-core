#include "../tests/support/codec_collector.hpp"
#include "../tests/support/dataset_fixture.hpp"
#include "../tests/support/test_executor.hpp"
#include "../tests/support/test_image.hpp"
#include "mpds/codecs/gstreamer.hpp"
#include "mpds/dataset.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gst/gst.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <time.h>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
using mpds::Timestamp;

namespace {
struct Measurement {
    std::string name;
    double ns_per_op;
    std::size_t operations;
};

constexpr int width = 64, height = 64, fps = 25;
constexpr std::size_t frame_bytes = width * height * 3 / 2;

void ensure_plugins() {
    gst_init(nullptr, nullptr);
    for (const char* plugin : {"x264enc", "h264parse", "avdec_h264"}) {
        if (auto* factory = gst_element_factory_find(plugin))
            gst_object_unref(factory);
        else
            throw std::runtime_error(std::string("video benchmark requires GStreamer plugin: ") +
                                     plugin);
    }
}

mpds::Bytes frame(std::size_t n) {
    mpds::Bytes bytes(frame_bytes);
    // Nontrivial, deterministic luma; stable chroma and a per-frame motion pattern.
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            bytes[y * width + x] =
                static_cast<std::uint8_t>((x * 3 + y * 5 + n * 11 + (x * y) % 29) & 255);
    std::fill(bytes.begin() + width * height, bytes.end(), 128);
    return bytes;
}

std::shared_ptr<mpds::test::CodecCollector> encoder(int bframes) {
    mpds::test::Pipeline config{
        mpds::av::detail::GStreamerCaps{
            .media_type = "video/x-raw",
            .strings = {{"format", "RGB"}},
            .integers = {{"width", 64}, {"height", 64}},
            .framerate = std::pair{25, 1},
        },
        {mpds::av::detail::GStreamerElement{
             .factory = "x264enc",
             .properties = {{"bframes", std::to_string(bframes)},
                            {"key-int-max", "12"},
                            {"speed-preset", "1"}}},
         mpds::av::detail::GStreamerElement{.factory = "h264parse"}},
        mpds::av::detail::GStreamerCaps{
            .media_type = "video/x-h264",
            .strings = {{"stream-format", "avc"}, {"alignment", "au"}}}};
    return std::shared_ptr<mpds::test::CodecCollector>(
        mpds::test::make_gstreamer_codec(std::move(config)));
}

std::shared_ptr<mpds::test::CodecCollector> decoder() {
    // Profiled MP4 AVC access units are already decoder-ready, and avdec_h264
    // emits I420 for this fixture. Enforce output caps without conversion.
    mpds::test::Pipeline config{mpds::av::detail::GStreamerCaps{
                                    .media_type = "video/x-h264",
                                    .strings = {{"stream-format", "avc"}, {"alignment", "au"}},
                                },
                                {mpds::av::detail::GStreamerElement{.factory = "avdec_h264"}},
                                mpds::av::detail::GStreamerCaps{.media_type = "video/x-raw",
                                                                .strings = {{"format", "I420"}}}};
    // Default to one worker for thread-matched cross-library comparisons.
    // Zero requests FFmpeg's automatic count; override for a separate
    // within-MPDS throughput study on a given CPU.
    const auto* threads = std::getenv("MPDS_BENCH_DECODER_THREADS");
    config.elements[0].properties.insert_or_assign(
        "max-threads", std::to_string(threads ? std::atoi(threads) : 1));
    return std::shared_ptr<mpds::test::CodecCollector>(
        mpds::test::make_gstreamer_codec(std::move(config)));
}

void verify_video_frame(const mpds::Row& row, unsigned expected_width, unsigned expected_height) {
    const auto& image = std::get<std::shared_ptr<const mpds::Image>>(row.at("video"));
    const auto bytes = mpds::test::image_bytes(image);
    if (image->width() != expected_width || image->height() != expected_height ||
        bytes.size() != static_cast<std::size_t>(expected_width) * expected_height * 3)
        throw std::runtime_error("video benchmark returned an incorrect decoded frame size");
}

void verify_video_frame(const mpds::Row& row, std::size_t index) {
    const auto bytes = mpds::test::image_bytes(row.at("video"));
    if (bytes.size() != width * height * 3 ||
        std::abs(static_cast<int>(bytes.front()) - static_cast<int>((index * 11) & 255)) > 36)
        throw std::runtime_error("video benchmark returned a different frame than requested");
}

template <class F> double elapsed_ns_per_frame(std::size_t frames, F&& f) {
    const auto start = Clock::now();
    f();
    return static_cast<double>(
               std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count()) /
           frames;
}

void measure_video(std::vector<Measurement>& metrics, bool smoke) {
    ensure_plugins();
    const std::size_t frames = smoke ? 16 : 96;
    for (int bframes : {0, 2}) {
        auto file = std::make_shared<mpds::utils::MemoryFile>();
        mpds::test::DatasetFixture writer(file, mpds::av::MP4Container::Mode::Write,
                                          test_schedule(),
                                          [bframes](std::string_view) { return encoder(bframes); });
        writer
            .set_spec(
                mpds::DatasetSpec{
                    .columns = {{"video",
                                 mpds::ImageSpec{.shape =
                                                     std::vector<std::size_t>{height, width, 3},
                                                 .pixel_format = mpds::PixelFormat::RGB}}}},
                mpds::CreateOptions{.columns = {{"video", {.timescale = 30000}}}})
            .get();
        const auto elapsed = elapsed_ns_per_frame(frames, [&] {
            for (std::size_t i = 0; i < frames; ++i)
                writer
                    .write(Timestamp(static_cast<std::int64_t>(i), fps),
                           {{"video", mpds::test::image_from_luma(width, height, frame(i))}})
                    .get();
            writer.close().get();
        });
        auto reopened = std::make_shared<mpds::av::MP4Container>(file);
        if (reopened->count_samples(0) != frames)
            throw std::runtime_error("video encoding lost MP4 samples");
        const auto* export_dir = std::getenv("MPDS_BENCH_EXPORT_DIR");
        if (export_dir) {
            std::filesystem::create_directories(export_dir);
            std::ofstream output(std::filesystem::path(export_dir) /
                                     ("h264_b" + std::to_string(bframes) + ".mp4"),
                                 std::ios::binary);
            const auto& bytes = file->bytes();
            output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            if (!output)
                throw std::runtime_error("could not export TorchCodec comparison fixture");
        }
        metrics.push_back({
            .name = "video_write_encode_bframes" + std::to_string(bframes),
            .ns_per_op = elapsed,
            .operations = frames,
        });
        // Decode the exact MP4 just written. An encoder that shifts the
        // submitted presentation clock must fail this workload, even if all
        // samples exist in the container.
        {
            mpds::test::DatasetFixture reader(reopened, test_schedule());
            reader.attach_codec("video", 0, decoder()).get();
            reader.prepare().get();
            // Codec construction is excluded, but GStreamer initializes
            // libavcodec workers on first packet submission. Separate this
            // first-frame cost from the steady decode path for a comparable
            // TorchCodec profile (which initializes workers in its constructor).
            const auto first_read = elapsed_ns_per_frame(
                1, [&] { verify_video_frame(reader.read(Timestamp(0, fps)).get(), 0); });
            const auto steady_read = elapsed_ns_per_frame(frames - 1, [&] {
                for (std::size_t i = 1; i < frames; ++i)
                    verify_video_frame(
                        reader.read(Timestamp(static_cast<std::int64_t>(i), fps)).get(), i);
            });
            const auto elapsed_read = (first_read + steady_read * (frames - 1)) / frames;
            metrics.push_back({
                .name = "video_read_decode_encoded_bframes" + std::to_string(bframes),
                .ns_per_op = elapsed_read,
                .operations = frames,
            });
            metrics.push_back({
                .name = "video_read_first_encoded_bframes" + std::to_string(bframes),
                .ns_per_op = first_read,
                .operations = 1,
            });
            metrics.push_back({
                .name = "video_read_steady_encoded_bframes" + std::to_string(bframes),
                .ns_per_op = steady_read,
                .operations = frames - 1,
            });
            reader.close().get();
        }
        {
            auto independent = std::make_shared<mpds::av::MP4Container>(file);
            mpds::test::DatasetFixture reader(independent, test_schedule());
            reader.attach_codec("video", 0, decoder()).get();
            reader.prepare().get();
            std::mt19937 rng(0x53454544);
            std::uniform_int_distribution<std::size_t> draw(0, frames - 1);
            const std::size_t queries = smoke ? 8 : 64;
            std::vector<std::size_t> indices;
            indices.reserve(queries);
            for (std::size_t i = 0; i < queries; ++i)
                indices.push_back(draw(rng));
            if (export_dir) {
                std::ofstream output(std::filesystem::path(export_dir) /
                                     ("h264_b" + std::to_string(bframes) + "_indices.json"));
                output << '[';
                for (std::size_t i = 0; i < indices.size(); ++i)
                    output << (i ? "," : "") << indices[i];
                output << ']';
                if (!output)
                    throw std::runtime_error("could not export TorchCodec comparison indices");
            }
            const auto elapsed_seek = elapsed_ns_per_frame(queries, [&] {
                const bool profile = std::getenv("MPDS_PROFILE_RANDOM") != nullptr;
                for (auto i : indices) {
                    struct timespec before_cpu{}, after_cpu{};
                    struct rusage before_usage{}, after_usage{};
                    if (profile) {
                        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &before_cpu);
                        getrusage(RUSAGE_SELF, &before_usage);
                    }
                    const auto before_wall = Clock::now();
                    auto row = reader.read(Timestamp(static_cast<std::int64_t>(i), fps)).get();
                    const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          Clock::now() - before_wall)
                                          .count();
                    if (profile) {
                        getrusage(RUSAGE_SELF, &after_usage);
                        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &after_cpu);
                        const auto cpu = 1'000'000'000LL * (after_cpu.tv_sec - before_cpu.tv_sec) +
                                         after_cpu.tv_nsec - before_cpu.tv_nsec;
                        std::fprintf(stderr,
                                     "MPDS_REQUEST b=%d index=%zu wall_ns=%lld cpu_ns=%lld "
                                     "voluntary=%ld involuntary=%ld\n",
                                     bframes, i, static_cast<long long>(wall), cpu,
                                     after_usage.ru_nvcsw - before_usage.ru_nvcsw,
                                     after_usage.ru_nivcsw - before_usage.ru_nivcsw);
                    }
                    verify_video_frame(row, i);
                }
            });
            metrics.push_back({
                .name = "video_read_seek_encoded_bframes" + std::to_string(bframes),
                .ns_per_op = elapsed_seek,
                .operations = queries,
            });
            reader.close().get();
            // The Dataset batch API sorts timestamps, reuses decoder state,
            // and restores the caller's order. Keep the same random indices.
            auto batched = std::make_shared<mpds::av::MP4Container>(file);
            mpds::test::DatasetFixture batch_reader(batched, test_schedule());
            batch_reader.attach_codec("video", 0, decoder()).get();
            batch_reader.prepare().get();
            std::vector<Timestamp> requested;
            requested.reserve(indices.size());
            for (auto i : indices)
                requested.emplace_back(static_cast<std::int64_t>(i), fps);
            const auto elapsed_batch = elapsed_ns_per_frame(queries, [&] {
                const auto rows = batch_reader.read_batch(requested).get();
                if (rows.size() != requested.size())
                    throw std::runtime_error("H264 Dataset batch lost requested rows");
                for (std::size_t i = 0; i < rows.size(); ++i)
                    verify_video_frame(rows[i], indices[i]);
            });
            metrics.push_back({
                .name = "video_read_batch_encoded_bframes" + std::to_string(bframes),
                .ns_per_op = elapsed_batch,
                .operations = queries,
            });
            batch_reader.close().get();
        }
    }

    // Independently produced fixture checks that decoding is not only correct
    // for MP4s emitted by our own writer.
    std::ifstream input(std::string(MPDS_FIXTURE_DIR) + "/multi_codec.mp4", std::ios::binary);
    if (!input)
        throw std::runtime_error("H264 benchmark fixture missing");
    const mpds::Bytes contents(std::istreambuf_iterator<char>{input}, {});
    auto source = std::make_shared<mpds::utils::MemoryFile>();
    source->write_at(0, contents);
    auto storage = std::make_shared<mpds::av::MP4Container>(source);
    const auto timestamps = storage->presentation_times(1);
    const auto video_format = std::get<mpds::codecs::VideoConfig>(*storage->read(1, 0).config);
    if (timestamps.empty())
        throw std::runtime_error("H264 fixture has no samples");
    {
        mpds::test::DatasetFixture reader(storage, test_schedule());
        reader.attach_codec("video", 1, decoder()).get();
        reader.prepare().get();
        const auto elapsed = elapsed_ns_per_frame(timestamps.size(), [&] {
            for (auto t : timestamps) {
                const auto row = reader.read(t).get();
                verify_video_frame(row, video_format.width, video_format.height);
            }
        });
        metrics.push_back({
            .name = "video_read_decode_sequential",
            .ns_per_op = elapsed,
            .operations = timestamps.size(),
        });
        reader.close().get();
    }
    {
        auto independent = std::make_shared<mpds::av::MP4Container>(source);
        mpds::test::DatasetFixture reader(independent, test_schedule());
        reader.attach_codec("video", 1, decoder()).get();
        reader.prepare().get();
        std::mt19937 rng(0x53454544);
        std::uniform_int_distribution<std::size_t> draw(0, timestamps.size() - 1);
        const std::size_t queries = smoke ? 8 : 64;
        const auto elapsed = elapsed_ns_per_frame(queries, [&] {
            for (std::size_t i = 0; i < queries; ++i) {
                const auto row = reader.read(timestamps[draw(rng)]).get();
                verify_video_frame(row, video_format.width, video_format.height);
            }
        });
        metrics.push_back({
            .name = "video_read_decode_random_seek",
            .ns_per_op = elapsed,
            .operations = queries,
        });
        reader.close().get();
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc > 1 && std::string(argv[1]) == "--smoke";
    std::vector<Measurement> metrics;
    measure_video(metrics, smoke);

    std::cout << std::fixed << std::setprecision(2) << "{\"suite\":\"dataset_video\",\"mode\":\""
              << (smoke ? "smoke" : "full") << "\",\"setup\":{"
              << "\"build_type\":\"" << MPDS_BENCH_BUILD_TYPE << "\","
              << "\"compiler\":\"" << MPDS_BENCH_COMPILER_ID << "\","
              << "\"compiler_version\":\"" << MPDS_BENCH_COMPILER_VERSION << "\","
              << "\"processor\":\"" << MPDS_BENCH_PROCESSOR << "\","
              << "\"hardware_threads\":" << std::thread::hardware_concurrency() << ","
              << "\"storage\":\"GPAC MP4 (MemoryFile)\","
              << "\"codec\":\"GStreamer H.264\","
              << "\"video_width\":64,\"video_height\":64,\"pixel_format\":\"RGB24\","
              << "\"video_fps\":25,\"video_time_base\":\"1/30000\","
              << "\"video_frames\":" << (smoke ? 16 : 96)
              << ",\"video_gop\":12,\"video_bframes\":[0,2]},\"metrics\":{";
    for (std::size_t i = 0; i < metrics.size(); ++i) {
        if (i)
            std::cout << ',';
        std::cout << '"' << metrics[i].name << "\":{" << "\"ns_per_op\":" << metrics[i].ns_per_op
                  << ",\"operations\":" << metrics[i].operations << '}';
    }
    std::cout << "}}\n";
}
