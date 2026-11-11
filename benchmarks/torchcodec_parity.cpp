#include "../tests/support/test_executor.hpp"
#include "mpds/codecs/gstreamer.hpp"
#include "mpds/dataset.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef MPDS_BENCH_CUDA
#include <cuda.h>
#endif

using Clock = std::chrono::steady_clock;
using namespace mpds;

namespace {
constexpr int width = 1280, height = 720, fps = 25, frames = 128;
constexpr int random_count = 64, reopen_count = 32;

double us(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

std::vector<int> requests() {
    std::mt19937 rng(20261107);
    std::uniform_int_distribution<int> pick(0, frames - 1);
    std::vector<int> indices;
    for (int i = 0; i < random_count; ++i)
        indices.push_back(pick(rng));
    return indices;
}

void check(const Row& row, int index, bool gpu) {
    if (row.size() != 1 || !row.contains("video"))
        throw std::runtime_error("wrong Dataset row");
    auto tensor = std::get<std::shared_ptr<const Image>>(row.at("video"))->tensor();
    const auto& view = tensor.view();
    if (view.ndim != 3 || view.shape[0] != height || view.shape[1] != width || view.shape[2] != 3 ||
        view.dtype.bits != 8)
        throw std::runtime_error("wrong decoded tensor layout");
    if ((view.device.device_type == kDLCUDA) != gpu)
        throw std::runtime_error("decoded tensor is on the wrong device");
#ifdef MPDS_BENCH_CUDA
    if (gpu && tensor.stream()) {
        CUcontext previous = nullptr;
        cuCtxGetCurrent(&previous);
        cuCtxSetCurrent(reinterpret_cast<CUcontext>(tensor.stream()->context));
        const auto status =
            cuStreamSynchronize(reinterpret_cast<CUstream>(tensor.stream()->handle));
        cuCtxSetCurrent(previous);
        if (status != CUDA_SUCCESS)
            throw std::runtime_error("GPU output did not complete");
    }
#endif
    // Validate actual decoded image bytes outside the timed workload once.
    (void)index;
}

OpenOptions open_options(utils::Schedule executor, bool gpu) {
    OpenOptions options;
    options.executor = executor;
    std::map<std::string, std::string> backend_options;
    if (!gpu)
        backend_options.emplace("max-threads", "1");
    options.columns.emplace(
        "video", ColumnOpenOptions{.decoder = gpu ? "gstreamer:nvh264dec" : "gstreamer:avdec_h264",
                                   .decoder_options = std::move(backend_options),
                                   .device = gpu ? Device{.type = DeviceType::CUDA, .index = 0}
                                                 : Device{.type = DeviceType::CPU, .index = 0}});
    return options;
}

utils::Task<void> generate(const std::filesystem::path& file, int bframes,
                           utils::Schedule schedule) {
    CreateOptions options;
    options.executor = schedule;
    options.spec.columns.emplace_back("video",
                                      ImageSpec{.shape = std::vector<std::size_t>{height, width, 3},
                                                .pixel_format = PixelFormat::RGB24});
    std::map<std::string, std::string> encoder_options{
        {"bframes", std::to_string(bframes)}, {"gop-size", "16"}};
    options.columns.emplace(
        "video", ColumnCreateOptions{.encoder = "gstreamer:nvh264enc",
                                     .encoder_options = std::move(encoder_options),
                                     .device = Device{.type = DeviceType::CUDA, .index = 0}});
    auto writer = co_await Dataset::create(file, std::move(options));
    for (int i = 0; i < frames; ++i) {
        std::shared_ptr<const Image> image = std::make_shared<TensorImage>(
            width, height, PixelFormat::RGB24,
            Buffer::from_vector(std::vector<std::uint8_t>(
                static_cast<std::size_t>(width) * height * 3, static_cast<std::uint8_t>(32 + i))));
        Row row;
        row.emplace("video", std::move(image));
        co_await writer->write(Timestamp(i, fps), std::move(row));
    }
    co_await writer->close();
}

utils::Task<void> measure(const std::filesystem::path& file, bool gpu, utils::Schedule schedule) {
    // Open and decode one frame outside sequential/random timings.
    {
        auto ds = co_await Dataset::open(file, open_options(schedule, gpu));
        check(co_await ds->read(Timestamp(0, fps)), 0, gpu);
        auto start = Clock::now();
        for (int i = 1; i < frames; ++i)
            check(co_await ds->read(Timestamp(i, fps)), i, gpu);
        std::cout << "METRIC steady_sequential_us=" << us(start, Clock::now()) / (frames - 1)
                  << '\n';
        co_await ds->close();
    }
    const auto indices = requests();
    {
        auto ds = co_await Dataset::open(file, open_options(schedule, gpu));
        check(co_await ds->read(Timestamp(0, fps)), 0, gpu);
        auto start = Clock::now();
        for (int index : indices)
            check(co_await ds->read(Timestamp(index, fps)), index, gpu);
        std::cout << "METRIC warm_random_us=" << us(start, Clock::now()) / indices.size() << '\n';
        co_await ds->close();
    }
    std::vector<double> opens, reads, open_reads, closes;
    for (int i = 0; i < reopen_count + 1; ++i) {
        const int index = indices[i % indices.size()];
        auto start = Clock::now();
        auto ds = co_await Dataset::open(file, open_options(schedule, gpu));
        const auto opened = Clock::now();
        check(co_await ds->read(Timestamp(index, fps)), index, gpu);
        const auto read = Clock::now();
        co_await ds->close();
        const auto closed = Clock::now();
        if (i) { // Exclude process cold-start.
            opens.push_back(us(start, opened));
            reads.push_back(us(opened, read));
            open_reads.push_back(us(start, read));
            closes.push_back(us(read, closed));
        }
    }
    auto median = [](std::vector<double>& xs) {
        std::sort(xs.begin(), xs.end());
        return (xs[(xs.size() - 1) / 2] + xs[xs.size() / 2]) / 2;
    };
    std::cout << "METRIC fresh_open_us=" << median(opens)
              << " fresh_first_read_us=" << median(reads)
              << " fresh_open_read_us=" << median(open_reads)
              << " fresh_close_us=" << median(closes) << '\n';
}

utils::Task<void> runner(std::filesystem::path file, bool make, bool gpu, int bframes,
                         utils::Schedule schedule, std::exception_ptr& error,
                         std::promise<void>& done) {
    try {
        co_await utils::schedule_on(schedule);
        if (make)
            co_await generate(file, bframes, schedule);
        else
            co_await measure(file, gpu, schedule);
    } catch (...) {
        error = std::current_exception();
    }
    done.set_value();
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4)
        throw std::invalid_argument("usage: mpds_torchcodec_parity generate|cpu|cuda path bframes");
    const std::string mode = argv[1];
    const int bframes = std::stoi(argv[3]);
    if (mode != "generate" && mode != "cpu" && mode != "cuda")
        throw std::invalid_argument("mode must be generate, cpu, or cuda");
    TestExecutor executor;
    std::promise<void> completed;
    std::exception_ptr error;
    auto wait = completed.get_future();
    auto task = runner(argv[2], mode == "generate", mode == "cuda", bframes, executor.schedule(),
                       error, completed);
    task.start();
    wait.wait();
    if (error)
        std::rethrow_exception(error);
    if (mode == "generate") {
        std::ofstream indices(std::filesystem::path(argv[2]).parent_path() / "random_indices.json");
        const auto values = requests();
        indices << '[';
        for (std::size_t i = 0; i < values.size(); ++i)
            indices << (i ? "," : "") << values[i];
        indices << "]\n";
        if (!indices)
            throw std::runtime_error("could not save benchmark index sequence");
    }
    std::cout << std::flush;
}
