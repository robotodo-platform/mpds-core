#include "../tests/support/codec_collector.hpp"
#include "../tests/support/dataset_fixture.hpp"
#include "../tests/support/test_executor.hpp"
#include "../tests/support/test_image.hpp"
#include "mpds/codecs/av_gstreamer.hpp"
#include "mpds/dataset.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gst/gst.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using mpds::Timestamp;
using mpds::codecs::detail::GStreamerCaps;
using mpds::test::Pipeline;

namespace {
constexpr int fps = 25;

double ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

GStreamerCaps avc_caps() {
    return {
        .media_type = "video/x-h264",
        .strings = {{"stream-format", "avc"}, {"alignment", "au"}},
    };
}

std::shared_ptr<mpds::test::CodecCollector>
encoder(bool gpu, int w, int h, int bf,
        const std::shared_ptr<mpds::codecs::GStreamerCudaContext>& shared_context, bool v4l2) {
    const GStreamerCaps in{
        .media_type = "video/x-raw",
        .strings = {{"format", "RGB"}},
        .integers = {{"width", w}, {"height", h}},
        .framerate = std::pair{fps, 1},
    };
    Pipeline pipeline{
        in,
        gpu ? std::vector<mpds::codecs::detail::GStreamerElement>{
                  {.factory = "nvh264enc",
                   .properties = {{"bframes", std::to_string(bf)}, {"gop-size", "16"}}},
                  {.factory = "h264parse"}}
            : std::vector<mpds::codecs::detail::GStreamerElement>{
                  {.factory = "x264enc",
                   .properties = {{"bframes", std::to_string(bf)},
                                  {"key-int-max", "16"},
                                  {"speed-preset", "1"}}},
                  {.factory = "h264parse"}},
        avc_caps(),
    };
    if (gpu && v4l2) {
        pipeline.elements = {{.factory = "nvvidconv",
                              .output_caps =
                                  GStreamerCaps{
                                      .media_type = "video/x-raw",
                                      .strings = {{"format", "NV12"}},
                                      .memory_feature = "memory:NVMM",
                                  }},
                             {.factory = "nvv4l2h264enc",
                              .properties = {{"iframeinterval", "16"}, {"idrinterval", "16"}}},
                             {.factory = "h264parse"}};
    } else if (gpu) {
        pipeline.cuda_context = shared_context;
    }
    return std::shared_ptr<mpds::test::CodecCollector>(
        mpds::test::make_gstreamer_codec(std::move(pipeline)));
}

std::shared_ptr<mpds::test::CodecCollector>
decoder(bool gpu,
        const std::shared_ptr<mpds::codecs::GStreamerCudaContext>& shared_context, bool v4l2) {
    Pipeline pipeline{
        avc_caps(),
        gpu ? std::vector<mpds::codecs::detail::GStreamerElement>{
                  {.factory = "h264parse"},
                  {.factory = "nvh264dec"},
                  {.factory = "cudadownload"},
                  {.factory = "videoconvert"}}
            : std::vector<mpds::codecs::detail::GStreamerElement>{
                  {.factory = "h264parse"},
                  {.factory = "avdec_h264", .properties = {{"max-threads", "4"}}},
                  {.factory = "videoconvert"}},
        GStreamerCaps{
            .media_type = "video/x-raw",
            .strings = {{"format", "I420"}},
        },
    };
    if (gpu && v4l2) {
        pipeline.elements = {
            {.factory = "h264parse"},
            {.factory = "nvv4l2decoder"},
            {.factory = "nvvidconv",
             .output_caps =
                 GStreamerCaps{
                     .media_type = "video/x-raw",
                     .strings = {{"format", "I420"}},
                 }},
        };
    } else if (gpu) {
        pipeline.cuda_context = shared_context;
    }
    return std::shared_ptr<mpds::test::CodecCollector>(
        mpds::test::make_gstreamer_codec(std::move(pipeline)));
}

std::vector<mpds::Bytes> generate(int w, int h, int n) {
    std::vector<mpds::Bytes> out;
    out.reserve(n);
    const auto ysize = static_cast<std::size_t>(w) * h;
    for (int f = 0; f < n; ++f) {
        mpds::Bytes data(ysize * 3 / 2, 128);
        // Smooth motion plus moderate spatial texture: same bytes are valid
        // for I420/NV12 because U and V are both 128.
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                data[static_cast<std::size_t>(y) * w + x] = static_cast<std::uint8_t>(
                    (20 + ((x + f * 4) / 7 + y / 9 + (x * y / 251) % 67) % 205));
        out.push_back(std::move(data));
    }
    return out;
}

struct Case {
    std::shared_ptr<mpds::utils::MemoryFile> file;
    double write_ms = 0;
    double setup_ms = 0;
    double first_ms = 0;
    double steady_ms = 0;
    double random_ms = 0;
    double batch_ms = 0;
    std::size_t encoded_bytes = 0;
};

std::shared_ptr<mpds::utils::MemoryFile>
write_mp4(const std::vector<mpds::Bytes>& frames, int w, int h, int bframes, bool gpu,
          double& elapsed, double& setup,
          const std::shared_ptr<mpds::codecs::GStreamerCudaContext>& shared_context, bool v4l2) {
    const auto setup_begin = Clock::now();
    auto file = std::make_shared<mpds::utils::MemoryFile>();
    mpds::test::DatasetFixture dataset(file, mpds::container::MP4Container::Mode::Write);
    mpds::container::TrackInfo track;
    track.timescale = 25000;
    dataset.add_track("video", track, encoder(gpu, w, h, bframes, shared_context, v4l2)).get();
    setup = ms(setup_begin, Clock::now());
    const auto begin = Clock::now();
    for (std::size_t i = 0; i < frames.size(); ++i)
        dataset
            .write(Timestamp(static_cast<std::int64_t>(i), fps),
                   {{"video", mpds::test::image_from_luma(w, h, frames[i])}})
            .get();
    dataset.close().get();
    elapsed = ms(begin, Clock::now());
    auto check = std::make_shared<mpds::container::MP4Container>(file);
    if (check->count_samples(0) != frames.size())
        throw std::runtime_error("encoder produced wrong MP4 frame count");
    return file;
}

Case measure_decode(std::shared_ptr<mpds::utils::MemoryFile> file,
                    const std::vector<mpds::Bytes>& originals, int w, int h, bool gpu,
                    int queries, std::uint32_t seed,
                    const std::shared_ptr<mpds::codecs::GStreamerCudaContext>& shared_context,
                    bool v4l2) {
    Case result;
    const int n = static_cast<int>(originals.size());
    auto make_reader = [&]() {
        return std::make_unique<mpds::test::DatasetFixture>(
            std::make_shared<mpds::container::MP4Container>(file));
    };
    auto check = [&](const mpds::Row& row, int f) {
        const auto pixels = mpds::test::image_bytes(row.at("video"));
        if (pixels.size() != static_cast<std::size_t>(w) * h * 3)
            throw std::runtime_error("incorrect decoded I420 dimensions");
        // A tolerant pixel check catches stale or grossly wrong decoded frames.
        // H264 encoders are lossy; do not demand exact bytes.
        // Top-left luma varies gradually without crossing the generator's
        // modulo discontinuity, which makes it a more stable lossy marker.
        const std::size_t offset = 0;
        if (std::abs(static_cast<int>(pixels[offset]) - static_cast<int>(originals.at(f)[offset])) >
            35)
            throw std::runtime_error("decoded frame marker mismatch at " + std::to_string(f) +
                                     " pixel=" + std::to_string(pixels[offset]) +
                                     " expected=" + std::to_string(originals.at(f)[offset]) +
                                     " backend=" + (gpu ? "NVDEC" : "avdec") +
                                     " direct");
    };
    {
        const auto setup_begin = Clock::now();
        auto ds = make_reader();
        ds->attach_codec("video", 0, decoder(gpu, shared_context, v4l2)).get();
        ds->prepare().get();
        result.setup_ms += ms(setup_begin, Clock::now()) / 3;
        auto start = Clock::now();
        check(ds->read(Timestamp(0, fps)).get(), 0);
        result.first_ms = ms(start, Clock::now());
        start = Clock::now();
        for (int i = 1; i < n; ++i)
            check(ds->read(Timestamp(i, fps)).get(), i);
        result.steady_ms = ms(start, Clock::now()) / (n - 1);
        ds->close().get();
    }
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(0, n - 1);
    std::vector<int> indices;
    indices.reserve(queries);
    for (int i = 0; i < queries; ++i)
        indices.push_back(pick(rng));
    {
        const auto setup_begin = Clock::now();
        auto ds = make_reader();
        ds->attach_codec("video", 0, decoder(gpu, shared_context, v4l2)).get();
        ds->prepare().get();
        result.setup_ms += ms(setup_begin, Clock::now()) / 3;
        const auto start = Clock::now();
        for (int i : indices)
            check(ds->read(Timestamp(i, fps)).get(), i);
        result.random_ms = ms(start, Clock::now()) / queries;
        ds->close().get();
    }
    {
        const auto setup_begin = Clock::now();
        auto ds = make_reader();
        ds->attach_codec("video", 0, decoder(gpu, shared_context, v4l2)).get();
        ds->prepare().get();
        result.setup_ms += ms(setup_begin, Clock::now()) / 3;
        std::vector<Timestamp> request;
        request.reserve(queries);
        for (int i : indices)
            request.emplace_back(i, fps);
        const auto start = Clock::now();
        auto rows = ds->read_batch(request).get();
        result.batch_ms = ms(start, Clock::now()) / queries;
        if (rows.size() != request.size())
            throw std::runtime_error("random batch size mismatch");
        for (std::size_t i = 0; i < rows.size(); ++i)
            check(rows[i], indices[i]);
        ds->close().get();
    }
    return result;
}

void print(const std::string& label, const char* step, double ms_value) {
    std::cout << label << '\t' << step << '\t' << std::fixed << std::setprecision(4) << ms_value
              << '\n';
}

void run(int w, int h, int frames, int queries, int bf) {
    const auto originals = generate(w, h, frames);
    const bool v4l2 = std::getenv("MPDS_BENCH_JETSON_V4L2") != nullptr;
    std::shared_ptr<mpds::codecs::GStreamerCudaContext> shared_context;
    if (!v4l2 && std::getenv("MPDS_BENCH_SHARE_CUDA_CONTEXT")) {
        const auto begin = Clock::now();
        shared_context = mpds::codecs::make_gstreamer_cuda_context();
        print("configuration", "cuda_context_initialization_ms", ms(begin, Clock::now()));
    }
    for (bool hwenc : {false, true}) {
        double write_ms = 0, setup_ms = 0;
        auto file = write_mp4(originals, w, h, bf, hwenc, write_ms, setup_ms, shared_context, v4l2);
        const std::string base = std::to_string(w) + "x" + std::to_string(h) + "_b" +
                                 std::to_string(bf) +
                                 (hwenc ? (v4l2 ? "_v4l2enc" : "_nvenc") : "_x264");
        print(base, "encode_ms/frame_incl_finish", write_ms / frames);
        print(base, "encoder_setup_ms", setup_ms);
        print(base, "compressed_bytes/frame", static_cast<double>(file->bytes().size()) / frames);
        for (const bool hwdec : {false, true}) {
            auto measurement = measure_decode(file, originals, w, h, hwdec, queries,
                                              0x53454544, shared_context, v4l2);
            const auto label = base + (hwdec ? (v4l2 ? "_v4l2dec" : "_nvdec") : "_avdec");
            print(label, "first_ms", measurement.first_ms);
            print(label, "decoder_setup_ms", measurement.setup_ms);
            print(label, "steady_ms/frame", measurement.steady_ms);
            print(label, "random_ms/read", measurement.random_ms);
            print(label, "batch_ms/frame", measurement.batch_ms);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        bool smoke = false;
        int w = 1280, h = 720, frames = 96, queries = 48;
        int bf = 2;
        if (argc > 1) {
            if (std::string(argv[1]) == "--smoke") {
                smoke = true;
                w = 320;
                h = 180;
                frames = 24;
                queries = 12;
            } else if (argc == 6) {
                w = std::atoi(argv[1]);
                h = std::atoi(argv[2]);
                frames = std::atoi(argv[3]);
                queries = std::atoi(argv[4]);
                bf = std::atoi(argv[5]);
            } else {
                throw std::invalid_argument("usage: mpds_nvidia_dataset_bench [--smoke | width "
                                            "height frames queries bframes]");
            }
        }
        if (w <= 0 || h <= 0 || (w & 1) || (h & 1) || frames < 2 || queries < 1 ||
            (bf != 0 && bf != 2))
            throw std::invalid_argument("invalid benchmark dimensions or settings");
        gst_init(nullptr, nullptr);
        const bool v4l2 = std::getenv("MPDS_BENCH_JETSON_V4L2") != nullptr;
        const std::vector<const char*> plugins =
            v4l2
                ? std::vector<const char*>{"x264enc",       "avdec_h264", "nvv4l2h264enc",
                                           "nvv4l2decoder", "nvvidconv",  "h264parse"}
                : std::vector<const char*>{"x264enc",      "avdec_h264",   "nvh264enc", "nvh264dec",
                                           "cudadownload", "videoconvert", "h264parse"};
        for (const auto* plugin : plugins) {
            auto* factory = gst_element_factory_find(plugin);
            if (!factory)
                throw std::runtime_error(std::string("missing plugin ") + plugin);
            gst_object_unref(factory);
        }
        std::cout << "configuration\tstep\tvalue\n";
        run(w, h, frames, queries, bf);
        (void)smoke;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "BENCHMARK ERROR: " << error.what() << '\n';
        return 1;
    }
}
