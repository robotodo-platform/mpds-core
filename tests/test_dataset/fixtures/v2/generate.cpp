// SPDX-License-Identifier: Apache-2.0
#include "mpds/dataset.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/datatypes/common.hpp"

#include <jsoncons/json.hpp>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = jsoncons::ojson;

struct Sample {
    mpds::Timestamp time;
    std::string column;
    mpds::Value value;
};

mpds::Timestamp timestamp(const Json& item) {
    const auto text = item.at("time").as<std::string>();
    const auto slash = text.find('/');
    if (slash == std::string::npos)
        throw std::invalid_argument("invalid golden timestamp");
    return {std::stoll(text.substr(0, slash)), std::stoll(text.substr(slash + 1))};
}

Json read_json(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("golden manifest missing: " + path.string());
    return Json::parse(std::string(std::istreambuf_iterator<char>{file}, {}));
}

} // namespace

int main(int argc, char** argv) {
    const auto dir = std::filesystem::path(MPDS_GOLDEN_DIR);
    const auto output =
        argc > 1 ? std::filesystem::path(argv[1]) : dir / "dataset_v2.mpds.mp4";
    const auto source = read_json(dir / "dataset_expected.json");

    const auto& description = source.at("sample_video");
    const auto& shape = description.at("shape");
    const auto height = shape.at(0).as<std::uint32_t>();
    const auto width = shape.at(1).as<std::uint32_t>();
    if (shape.size() != 3 || shape.at(2).as<unsigned>() != 3)
        throw std::invalid_argument("golden video must be RGB24");

    std::vector<Sample> samples;
    auto rng = source.at("seed").as<std::uint32_t>();
    for (const auto& entry : description.at("samples").array_range()) {
        mpds::Bytes pixels(static_cast<std::size_t>(width) * height * 3);
        for (auto& pixel : pixels) {
            rng = rng * 1664525u + 1013904223u;
            pixel = static_cast<std::uint8_t>(rng >> 24);
        }
        const auto marker = entry.at("marker").as<std::uint8_t>();
        for (std::size_t y = 12; y < 28; ++y)
            for (std::size_t x = 12; x < 28; ++x)
                for (std::size_t channel = 0; channel < 3; ++channel)
                    pixels[(y * width + x) * 3 + channel] = marker;
        auto image = std::make_shared<mpds::TensorImage>(
            width, height, mpds::ImageFormat::RGB24,
            mpds::Buffer::from_vector(std::move(pixels)));
        samples.push_back({.time = timestamp(entry), .column = "sample_video",
                           .value = std::shared_ptr<const mpds::Image>(std::move(image))});
    }
    for (const auto& entry : source.at("sample_data").at("samples").array_range())
        samples.push_back({.time = timestamp(entry), .column = "sample_data",
                           .value = mpds::Object(entry.at("json"))});
    std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) {
        if (a.time != b.time)
            return a.time < b.time;
        return a.column < b.column;
    });

    mpds::CreateOptions options;
    options.spec.v2().columns.emplace("sample_data", mpds::ScalarSpec{mpds::DataType::Object});
    options.spec.v2().columns.emplace(
        "sample_video",
        mpds::ImageSpec{.shape = std::vector<std::size_t>{height, width, 3},
                        .format = mpds::ImageFormat::RGB24});
    options.column_options["sample_video"] = {
        .encoder = "gstreamer:x264enc",
        .encoder_options = {
            {"bframes", "3"},
            {"key-int-max", "8"},
            {"speed-preset", "medium"},
            {"option-string", "open-gop=1:b-adapt=0:bframes=3:keyint=8:min-keyint=8:scenecut=0"},
        },
        .time_base = mpds::Timestamp(1, 1000000),
    };
    options.column_options["sample_data"].time_base = mpds::Timestamp(1, 10000);

    auto writer = mpds::Dataset::create(output, std::move(options)).get();
    for (auto& sample : samples)
        writer->write(sample.time, {{sample.column, std::move(sample.value)}}).get();
    writer->close().get();
    return 0;
}
