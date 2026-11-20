// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset.hpp"
#include "mpds/datatypes/tensor.hpp"
#include <array>
#include <cassert>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::vector<std::vector<std::uint8_t>> pixels(const mpds::OpenOptions& options = {}) {
    auto reader = mpds::Dataset::open(
                      std::string(MPDS_DATASET_FIXTURE_DIR) + "/dataset_av1_vfr.mpds.mp4", options)
                      .get();
    std::vector<std::shared_ptr<const mpds::Image>> images;
    auto samples = reader->read_range();
    while (auto sample = samples.next().get())
        images.push_back(std::get<std::shared_ptr<const mpds::Image>>(sample->value));
    reader->close().get();
    // Materialize after close: returned images retain their own allocations.
    std::vector<std::vector<std::uint8_t>> result;
    for (const auto& image : images) {
        auto tensor = image->tensor()->to_cpu();
        const auto& view = tensor->view();
        if (image->format() != mpds::ImageFormat::RGB24 || view.ndim != 3 ||
            view.device.device_type != kDLCPU || view.shape[2] != 3)
            throw std::runtime_error("default decoder changed the schema RGB format");
        const auto* data = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
        const auto stride = view.strides ? view.strides[0] : image->width() * 3;
        std::vector<std::uint8_t> rgb;
        for (std::uint32_t y = 0; y < image->height(); ++y)
            rgb.insert(rgb.end(), data + y * stride, data + y * stride + image->width() * 3);
        result.push_back(std::move(rgb));
    }
    return result;
}

void test_independent_video_sessions() {
    const auto reference = pixels();
    if (reference.size() != 6)
        throw std::runtime_error("reopened decoder lost reference frames");
    auto compare = [&] {
        const auto decoded = pixels();
        if (decoded.size() != reference.size())
            throw std::runtime_error("reopened decoder lost frames");
        for (std::size_t i = 0; i < decoded.size(); ++i) {
            if (decoded[i].size() != reference[i].size())
                throw std::runtime_error("reopened decoder changed dimensions");
            if (decoded[i] != reference[i])
                throw std::runtime_error("independent decoder sessions changed pixel values");
        }
    };
    compare();
    compare();
    std::vector<std::future<void>> jobs;
    for (int i = 0; i < 3; ++i)
        jobs.push_back(std::async(std::launch::async, compare));
    for (auto& job : jobs)
        job.get();
}
} // namespace

void test_main(int argc, char** argv) {
    using namespace mpds;
    const std::array<Timestamp, 6> expected{Timestamp{0, 1},  Timestamp{3, 40}, Timestamp{1, 10},
                                            Timestamp{7, 40}, Timestamp{1, 5},  Timestamp{11, 40}};
    OpenOptions options;
    if (argc == 2 && std::string_view(argv[1]) == "--cpu")
        options.column_options["camera"].device = Device{.type = DeviceType::CPU};
    if (argc == 2 && std::string_view(argv[1]) == "--cuda")
        options.column_options["camera"].device = Device{.type = DeviceType::CUDA};
    auto reader = Dataset::open(std::string(MPDS_DATASET_FIXTURE_DIR) + "/dataset_av1_vfr.mpds.mp4",
                                std::move(options))
                      .get();
    auto samples = reader->read_range();
    std::size_t index = 0;
    while (auto sample = samples.next().get()) {
        assert(index < expected.size());
        assert(sample->timestamp == expected[index++]);
        assert(sample->key == "camera");
        const auto image = std::get<std::shared_ptr<const Image>>(sample->value);
        assert(image->width() == 160 && image->height() == 128);
    }
    assert(index == expected.size());
    const auto row = reader->read(expected[1]).get();
    const auto image = std::get<std::shared_ptr<const Image>>(row.at("camera"));
    assert(image->width() == 160 && image->height() == 128);
    reader->close().get();
    if (argc == 1)
        test_independent_video_sessions();
}
