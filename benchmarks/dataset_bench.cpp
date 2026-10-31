#include "../tests/codec_collector.hpp"
#include "../tests/dataset_fixture.hpp"
#include "mpds/codecs/gstreamer.hpp"
#include "mpds/dataset.hpp"
#include "test_executor.hpp"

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
#include <iterator>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <time.h>
#include <tuple>
#include <vector>

using Clock = std::chrono::steady_clock;
using mpds::Timestamp;
using mpds::utils::Fraction;

namespace {
struct Measurement {
    std::string name;
    double ns_per_op;
    std::size_t operations;
};

template <typename F>
void measure(std::vector<Measurement>& results, const char* name, std::size_t count, F&& fn) {
    const auto begin = Clock::now();
    fn();
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin);
    results.push_back({name, static_cast<double>(elapsed.count()) / count, count});
}

mpds::Bytes opaque(std::string_view text) {
    return {text.begin(), text.end()};
}

std::int64_t row_number(const mpds::Row& row) {
    const auto& bytes = std::get<mpds::Bytes>(row.at("json"));
    return std::stoll(std::string(bytes.begin(), bytes.end()));
}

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
        {"video/x-raw", {{"format", "I420"}}, {{"width", 64}, {"height", 64}}, std::pair{25, 1}},
        {{"x264enc", {{"bframes", bframes}, {"key-int-max", 12}, {"speed-preset", 1}}},
         {"h264parse", {}}},
        mpds::av::detail::GStreamerCaps{"video/x-h264", {{"stream-format", "avc"}, {"alignment", "au"}}}};
    return std::shared_ptr<mpds::test::CodecCollector>(
        mpds::test::make_gstreamer_codec(std::move(config)));
}

std::shared_ptr<mpds::test::CodecCollector> decoder() {
    // Profiled MP4 AVC access units are already decoder-ready, and avdec_h264
    // emits I420 for this fixture. Enforce output caps without conversion.
    mpds::test::Pipeline config{{"video/x-h264", {{"stream-format", "avc"}, {"alignment", "au"}}},
                                {{"avdec_h264", {}}},
                                mpds::av::detail::GStreamerCaps{"video/x-raw", {{"format", "I420"}}},
                                mpds::av::detail::GStreamerInputMode::Direct};
    if (const auto* mode = std::getenv("MPDS_BENCH_DECODER_FEED")) {
        if (std::string(mode) == "queued")
            config.input_mode = mpds::av::detail::GStreamerInputMode::Queued;
        else if (std::string(mode) != "direct")
            throw std::invalid_argument("MPDS_BENCH_DECODER_FEED must be direct or queued");
    }
    // Four decoder workers were profiled as optimal for this small MP4 AVC
    // fixture on the benchmark host. Zero requests FFmpeg's automatic count;
    // override this when comparing CPUs (e.g. embedded targets).
    const auto* threads = std::getenv("MPDS_BENCH_DECODER_THREADS");
    config.elements[0].properties.push_back({"max-threads", threads ? std::atoi(threads) : 4});
    return std::shared_ptr<mpds::test::CodecCollector>(
        mpds::test::make_gstreamer_codec(std::move(config)));
}

void verify_video_frame(const mpds::Row& row) {
    const auto& bytes = std::get<mpds::Bytes>(row.at("video"));
    if (bytes.size() != frame_bytes)
        throw std::runtime_error("video benchmark returned invalid decoded frame size");
}

void verify_video_frame(const mpds::Row& row, std::size_t index) {
    verify_video_frame(row);
    const auto& bytes = std::get<mpds::Bytes>(row.at("video"));
    if (std::abs(static_cast<int>(bytes.front()) - static_cast<int>((index * 11) & 255)) > 36)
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
        mpds::test::DatasetFixture writer(
            file, mpds::av::MP4Container::Mode::Write, test_schedule(),
            [bframes](const mpds::FeatureInfo&) { return encoder(bframes); });
        writer
            .set_metadata(
                R"({"features":{"video":{"type":"video/h264","index":0,"time_base":"1/30000"}}})")
            .get();
        const auto elapsed = elapsed_ns_per_frame(frames, [&] {
            for (std::size_t i = 0; i < frames; ++i)
                writer.write(Timestamp(static_cast<std::int64_t>(i), fps), {{"video", frame(i)}})
                    .get();
            writer.close().get();
        });
        auto reopened = std::make_shared<mpds::av::MP4Container>(file);
        if (reopened->count(0) != frames)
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
        metrics.push_back(
            {"video_write_encode_bframes" + std::to_string(bframes), elapsed, frames});
        // Decode the exact MP4 just written. An encoder that shifts the
        // submitted presentation clock must fail this workload, even if all
        // samples exist in the container.
        {
            mpds::test::DatasetFixture reader(reopened, test_schedule());
            reader.attach_codec("video", 0, decoder()).get();
            reader.prepare();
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
            metrics.push_back({"video_read_decode_encoded_bframes" + std::to_string(bframes),
                               elapsed_read, frames});
            metrics.push_back(
                {"video_read_first_encoded_bframes" + std::to_string(bframes), first_read, 1});
            metrics.push_back({"video_read_steady_encoded_bframes" + std::to_string(bframes),
                               steady_read, frames - 1});
            reader.close().get();
        }
        {
            auto independent = std::make_shared<mpds::av::MP4Container>(file);
            mpds::test::DatasetFixture reader(independent, test_schedule());
            reader.attach_codec("video", 0, decoder()).get();
            reader.prepare();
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
            metrics.push_back({"video_read_seek_encoded_bframes" + std::to_string(bframes),
                               elapsed_seek, queries});
            reader.close().get();
            // The Dataset batch API sorts timestamps, reuses decoder state,
            // and restores the caller's order. Keep the same random indices.
            auto batched = std::make_shared<mpds::av::MP4Container>(file);
            mpds::test::DatasetFixture batch_reader(batched, test_schedule());
            batch_reader.attach_codec("video", 0, decoder()).get();
            batch_reader.prepare();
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
            metrics.push_back({"video_read_batch_encoded_bframes" + std::to_string(bframes),
                               elapsed_batch, queries});
            batch_reader.close().get();
        }
    }

    // Decode video alongside separately indexed MPDS JSON metadata. This
    // exercises mixed-track persistence, selection, and independent seeking.
    {
        auto file = std::make_shared<mpds::utils::MemoryFile>();
        mpds::test::DatasetFixture writer(file, mpds::av::MP4Container::Mode::Write,
                                          test_schedule(), [](const mpds::FeatureInfo& spec) {
                                              return spec.name == "video" ? encoder(2) : nullptr;
                                          });
        writer
            .set_metadata(
                R"({"features":{"video":{"type":"video/h264","index":0,"time_base":"1/30000"},"json":{"type":"application/json","index":1,"time_base":"1/30000"}}})")
            .get();
        const auto write_elapsed = elapsed_ns_per_frame(frames, [&] {
            for (std::size_t i = 0; i < frames; ++i) {
                mpds::Row row{{"video", frame(i)}};
                if (i % 3 == 0)
                    row.emplace("json", opaque(std::to_string(i)));
                writer.write(Timestamp(static_cast<std::int64_t>(i), fps), std::move(row)).get();
            }
            writer.close().get();
        });
        metrics.push_back({"mixed_write_h264_opaque_bframes2", write_elapsed, frames});
        auto persisted = std::make_shared<mpds::av::MP4Container>(file);
        if (persisted->count(0) != frames || persisted->count(1) != (frames + 2) / 3)
            throw std::runtime_error("mixed MPDS lost video or sparse metadata samples");

        auto verify_mixed = [](const mpds::Row& row, std::size_t index) {
            verify_video_frame(row);
            const auto& pixels = std::get<mpds::Bytes>(row.at("video"));
            // H.264 is lossy: compare a deterministic luma marker with a
            // generous tolerance rather than requiring bytewise equality.
            const auto expected = static_cast<int>((index * 11) & 255);
            if (std::abs(static_cast<int>(pixels.front()) - expected) > 36)
                throw std::runtime_error("mixed Dataset video does not match requested frame");
            if (index % 3 != 0) {
                if (row.contains("json"))
                    throw std::runtime_error("mixed Dataset filled a sparse JSON gap");
            } else if (row_number(row) != static_cast<std::int64_t>(index)) {
                throw std::runtime_error("mixed H264/JSON Dataset returned wrong metadata row");
            }
        };
        auto reopen = [&] {
            return mpds::test::DatasetFixture(std::make_shared<mpds::av::MP4Container>(file),
                                              test_schedule(), [](const mpds::FeatureInfo& spec) {
                                                  return spec.name == "video" ? decoder() : nullptr;
                                              });
        };
        {
            auto reader = reopen();
            reader.prepare();
            const auto read_elapsed = elapsed_ns_per_frame(frames, [&] {
                for (std::size_t i = 0; i < frames; ++i)
                    verify_mixed(reader.read(Timestamp(static_cast<std::int64_t>(i), fps)).get(),
                                 i);
            });
            metrics.push_back({"mixed_read_h264_opaque_bframes2", read_elapsed, frames});
            reader.close().get();
        }
        {
            auto reader = reopen();
            reader.prepare();
            std::mt19937 rng(0x53454544);
            std::uniform_int_distribution<std::size_t> draw(0, frames - 1);
            const std::size_t queries = smoke ? 8 : 64;
            const auto seek_elapsed = elapsed_ns_per_frame(queries, [&] {
                for (std::size_t i = 0; i < queries; ++i) {
                    const auto index = draw(rng);
                    verify_mixed(
                        reader.read(Timestamp(static_cast<std::int64_t>(index), fps)).get(), index);
                }
            });
            metrics.push_back({"mixed_seek_h264_opaque_bframes2", seek_elapsed, queries});
            reader.close().get();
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
    if (timestamps.empty())
        throw std::runtime_error("H264 fixture has no samples");
    {
        mpds::test::DatasetFixture reader(storage, test_schedule());
        reader.attach_codec("video", 1, decoder()).get();
        reader.prepare();
        const auto elapsed = elapsed_ns_per_frame(timestamps.size(), [&] {
            for (auto t : timestamps) {
                const auto row = reader.read(t).get();
                const auto& bytes = std::get<mpds::Bytes>(row.at("video"));
                if (bytes.empty())
                    throw std::runtime_error("H264 sequential decode returned empty frame");
            }
        });
        metrics.push_back({"video_read_decode_sequential", elapsed, timestamps.size()});
        reader.close().get();
    }
    {
        auto independent = std::make_shared<mpds::av::MP4Container>(source);
        mpds::test::DatasetFixture reader(independent, test_schedule());
        reader.attach_codec("video", 1, decoder()).get();
        reader.prepare();
        std::mt19937 rng(0x53454544);
        std::uniform_int_distribution<std::size_t> draw(0, timestamps.size() - 1);
        const std::size_t queries = smoke ? 8 : 64;
        const auto elapsed = elapsed_ns_per_frame(queries, [&] {
            for (std::size_t i = 0; i < queries; ++i) {
                const auto row = reader.read(timestamps[draw(rng)]).get();
                const auto& bytes = std::get<mpds::Bytes>(row.at("video"));
                if (bytes.empty())
                    throw std::runtime_error("H264 random decode returned empty frame");
            }
        });
        metrics.push_back({"video_read_decode_random_seek", elapsed, queries});
        reader.close().get();
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool smoke = argc > 1 && std::string(argv[1]) == "--smoke";
    const std::size_t samples = smoke ? 64 : 1024;
    const std::size_t queries = samples * (smoke ? 2 : 8);
    std::vector<Measurement> metrics;
    std::uint64_t checksum = 0;
    auto file = std::make_shared<mpds::utils::MemoryFile>();
    const mpds::Bytes blob(256, 42);
    {
        mpds::test::DatasetFixture writer(file, mpds::av::MP4Container::Mode::Write,
                                          test_schedule());
        writer
            .set_metadata(
                R"({"features":{"json":{"type":"application/json","time_base":"1/1000"},"blob":{"type":"application/octet-stream","time_base":"1/1000"}}})")
            .get();
        measure(metrics, "write_row", samples, [&] {
            for (std::size_t i = 0; i < samples; ++i)
                writer
                    .write(Fraction(static_cast<std::int64_t>(i + 1), 1000),
                           {{"json", opaque(std::to_string(i))}, {"blob", blob}})
                    .get();
        });
        writer.close().get();
    }
    auto container = std::make_shared<mpds::av::MP4Container>(file);
    mpds::test::DatasetFixture reader(container, test_schedule());
    reader.prepare();
    std::vector<Timestamp> random_times;
    random_times.reserve(queries);
    constexpr std::uint32_t seed = 0x53454544;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> draw(0, samples - 1);
    for (std::size_t i = 0; i < queries; ++i)
        random_times.emplace_back(static_cast<std::int64_t>(draw(rng) + 1), 1000);

    measure(metrics, "read_exact_sequential", samples, [&] {
        for (std::size_t i = 0; i < samples; ++i) {
            auto row = reader.read(Fraction(static_cast<std::int64_t>(i + 1), 1000)).get();
            if (row_number(row) != static_cast<std::int64_t>(i))
                throw std::runtime_error("sequential benchmark read incorrect");
            checksum += std::get<mpds::Bytes>(row.at("blob")).size();
        }
    });
    measure(metrics, "read_exact_random", queries, [&] {
        for (auto t : random_times) {
            const auto row = reader.read(t).get();
            if (row_number(row) != t.ticks_exact(1000) - 1)
                throw std::runtime_error("random benchmark read incorrect");
            checksum += static_cast<std::uint64_t>(row_number(row));
        }
    });
    measure(metrics, "read_batch_random", queries, [&] {
        const auto rows = reader.read_batch(random_times).get();
        if (rows.size() != random_times.size())
            throw std::runtime_error("batch benchmark returned wrong row count");
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (row_number(rows[i]) != random_times[i].ticks_exact(1000) - 1)
                throw std::runtime_error("batch benchmark returned wrong value");
            checksum += static_cast<std::uint64_t>(row_number(rows[i]));
        }
    });
    measure(metrics, "read_previous_sparse", samples, [&] {
        for (std::size_t i = 1; i <= samples; ++i) {
            auto t = Fraction(static_cast<std::int64_t>(2 * i + 1), 2000);
            auto row = reader.read(t, mpds::ReadMode::Previous).get();
            if (row_number(row) != static_cast<std::int64_t>(i - 1))
                throw std::runtime_error("previous benchmark read incorrect");
            checksum += static_cast<std::uint64_t>(row_number(row));
        }
    });
    measure(metrics, "iterate_samples", samples, [&] {
        auto iterator = reader.iterate();
        std::size_t count = 0;
        while (auto sample = iterator.next().get()) {
            if (row_number(sample->second) != static_cast<std::int64_t>(count++))
                throw std::runtime_error("iteration benchmark read incorrect");
            ++checksum;
        }
        if (count != samples)
            throw std::runtime_error("iteration benchmark missed samples");
    });
    reader.close().get();

    // Exercise MP4 seeking with one random-access point per 16 packets.
    // This is a synthetic GOP workload, not actual video decoding.
    constexpr std::size_t gop_interval = 16;
    auto gop_file = std::make_shared<mpds::utils::MemoryFile>();
    {
        mpds::av::MP4Container writer(gop_file, mpds::av::MP4Container::Mode::Write);
        const auto track = writer.add_data_track(1000);
        writer.set_metadata(
            "mpds_metadata",
            R"({"features":{"gop":{"type":"application/x-benchmark-gop","index":0,"time_base":"1/1000"}}})");
        for (std::size_t i = 0; i < samples; ++i) {
            const auto tick = static_cast<mpds::av::Timestamp>(1000 + i);
            const mpds::Bytes payload{static_cast<std::uint8_t>(i & 255),
                                      static_cast<std::uint8_t>((i >> 8) & 255)};
            writer.write_sample(track, {tick, payload, i % gop_interval == 0, tick});
        }
        writer.finalize();
    }
    auto gop_storage = std::make_shared<mpds::av::MP4Container>(gop_file);
    mpds::test::DatasetFixture gop_dataset(gop_storage, test_schedule());
    gop_dataset.prepare();
    measure(metrics, "read_random_synthetic_gop16", queries, [&] {
        for (auto t : random_times) {
            const auto expected = static_cast<std::size_t>(t.ticks_exact(1000) - 1);
            // random_times uses (index + 1)/1000; this track starts at
            // 1000/1000, so offset by 999 ticks, not 1000.
            const auto row = gop_dataset.read(t + Fraction(999, 1000)).get();
            const auto& bytes = std::get<mpds::Bytes>(row.at("gop"));
            if (bytes.size() != 2 ||
                static_cast<std::size_t>(bytes[0]) + (static_cast<std::size_t>(bytes[1]) << 8) !=
                    expected)
                throw std::runtime_error("synthetic GOP benchmark returned wrong sample");
            checksum += expected;
        }
    });
    gop_dataset.close().get();

    measure_video(metrics, smoke);

    std::cout << std::fixed << std::setprecision(2) << "{\"suite\":\"dataset\",\"mode\":\""
              << (smoke ? "smoke" : "full") << "\",\"samples\":" << samples
              << ",\"bytes\":" << file->size() << ",\"checksum\":" << checksum << ",\"setup\":{"
              << "\"build_type\":\"" << MPDS_BENCH_BUILD_TYPE << "\","
              << "\"compiler\":\"" << MPDS_BENCH_COMPILER_ID << "\","
              << "\"compiler_version\":\"" << MPDS_BENCH_COMPILER_VERSION << "\","
              << "\"processor\":\"" << MPDS_BENCH_PROCESSOR << "\","
              << "\"hardware_threads\":" << std::thread::hardware_concurrency() << ","
              << "\"storage\":\"GPAC MP4 (MemoryFile)\","
              << "\"codec\":\"Opaque bytes + GStreamer H264 encoder/decoder\","
              << "\"video_width\":64,\"video_height\":64,\"pixel_format\":\"I420\","
              << "\"video_fps\":25,\"video_time_base\":\"1/30000\","
              << "\"video_frames\":" << (smoke ? 16 : 96)
              << ",\"video_gop\":12,\"video_bframes\":[0,2],"
              << "\"mixed_track_features\":[\"video/h264\",\"application/json\"],"
              << "\"mixed_opaque_stride\":3,"
              << "\"features\":{"
              << "\"json\":{\"type\":\"application/json\",\"value\":\"opaque-bytes\"},"
              << "\"blob\":{\"type\":\"application/octet-stream\","
              << "\"value\":\"opaque-bytes\",\"payload_bytes\":256}"
              << "},\"synthetic_gop\":{\"type\":\"application/x-benchmark-gop\","
              << "\"keyframe_interval\":16,\"payload_bytes\":2,"
              << "\"time_base\":\"1/1000\",\"origin\":\"1/1\",\"bytes\":" << gop_file->size()
              << "},\"time_base\":\"1/1000\","
              << "\"samples_per_feature\":" << samples << ","
              << "\"json_pattern\":\"monotonic integers 0..samples-1\","
              << "\"blob_pattern\":\"opaque 256 bytes each equal to 42\","
              << "\"random_seed\":" << seed << ",\"random_queries\":" << queries
              << "},\"metrics\":{";
    for (std::size_t i = 0; i < metrics.size(); ++i) {
        if (i)
            std::cout << ',';
        std::cout << '"' << metrics[i].name << "\":{" << "\"ns_per_op\":" << metrics[i].ns_per_op
                  << ",\"operations\":" << metrics[i].operations << '}';
    }
    std::cout << "}}\n";
}
