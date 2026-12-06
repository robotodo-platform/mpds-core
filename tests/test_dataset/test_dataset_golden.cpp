// SPDX-License-Identifier: Apache-2.0
#include "../support/dataset_test_support.hpp"
#include "mpds/datatypes/image.hpp"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace mpds;
using namespace mpds::test;

namespace {

using Json = nlohmann::ordered_json;

Timestamp timestamp(const Json& item) {
    const auto text = item.at("time").get<std::string>();
    const auto slash = text.find('/');
    return {std::stoll(text.substr(0, slash)), std::stoll(text.substr(slash + 1))};
}

Json read_manifest() {
    std::ifstream file(std::string(MPDS_DATASET_FIXTURE_DIR) + "/dataset_expected.json");
    return Json::parse(std::string(std::istreambuf_iterator<char>{file}, {}));
}

void check_video(const Value& value, int marker) {
    const auto& image = std::get<std::shared_ptr<const Image>>(value);
    assert(image && image->width() == 96 && image->height() == 64);
    assert(image->format() == ImageFormat::RGB24);
    const auto tensor = image->tensor();
    const auto& view = tensor->view();
    assert(view.device.device_type == kDLCPU);
    assert(view.ndim == 3 && view.shape[0] == 64 && view.shape[1] == 96 &&
           view.shape[2] == 3);
    const auto* pixels = static_cast<const std::uint8_t*>(view.data) + view.byte_offset;
    const auto row = static_cast<std::size_t>(view.strides[0]);
    const auto col = static_cast<std::size_t>(view.strides[1]);
    const auto channel = static_cast<std::size_t>(view.strides[2]);
    double sum = 0;
    int lowest = 255, highest = 0;
    for (std::size_t y = 0; y < 64; ++y)
        for (std::size_t x = 0; x < 96; ++x) {
            const auto v = pixels[y * row + x * col];
            lowest = std::min(lowest, static_cast<int>(v));
            highest = std::max(highest, static_cast<int>(v));
            if (y >= 14 && y < 26 && x >= 14 && x < 26)
                sum += pixels[y * row + x * col + channel];
        }
    assert(highest - lowest > 120); // Real spatial noise, not a solid test image.
    assert(std::abs(sum / (12 * 12) - marker) < 45); // H.264 is lossy.
}

void check_version(const std::string& version, const Json& oracle) {
    const auto path =
        std::string(MPDS_DATASET_FIXTURE_DIR) + "/dataset_" + version + ".mpds.mp4";
    auto reader = Dataset::open(path).get();
    const auto& spec = reader->spec();
    if (version == "v1") {
        assert(spec.version == DatasetVersion::parse("1.1.0"));
        assert(spec.raw_fields);
        assert(spec.raw_fields->at("version") == "1.1.0");
        assert(spec.raw_fields->at("fixture") == "golden-v1");
        assert(spec.raw_fields->at("unicode_metadata") == "帧 / π / 😀");
        assert(spec.raw_fields->at("features").contains("sample_video"));
        assert(!reader->userdata());
    } else {
        assert(spec.version == DatasetVersion::parse("2.0.0"));
        assert(!spec.raw_fields);
    }
    const auto& schema = spec.columns;
    assert(schema.size() == 2);
    assert(schema.contains("sample_video") && schema.contains("sample_data"));
    assert(schema.at("sample_data") == DataSpec{ScalarSpec{DataType::Object}});
    const auto& video_spec = std::get<ImageSpec>(schema.at("sample_video"));
    assert(video_spec.format == ImageFormat::RGB24);

    std::size_t count = 0;
    for (const auto& sample : oracle.at("sample_data").at("samples")) {
        const auto t = timestamp(sample);
        const std::vector<std::string> names{"sample_data"};
        auto row = read_at(*reader, t, names);
        assert(row.size() == 1 && row.contains("sample_data"));
        assert(std::get<Object>(row.at("sample_data")) == sample.at("json"));
        ++count;
    }
    for (const auto& sample : oracle.at("sample_video").at("samples")) {
        const auto t = timestamp(sample);
        const std::vector<std::string> names{"sample_video"};
        auto row = read_at(*reader, t, names);
        assert(row.size() == 1 && row.contains("sample_video"));
        check_video(row.at("sample_video"), sample.at("marker").get<int>());
        ++count;
    }

    const auto at_start = timestamp(oracle.at("sample_video").at("samples").at(0));
    const auto simultaneous = read_at(*reader, at_start);
    assert(simultaneous.size() == 2);
    assert(read_at(*reader, Timestamp(1, 1000)).empty());

    const std::vector<Timestamp> queries{
        timestamp(oracle.at("sample_video").at("samples").at(12)),
        at_start,
        timestamp(oracle.at("sample_video").at("samples").at(12)),
    };
    const std::vector<std::string> video_only{"sample_video"};
    auto selected = reader->read_samples({.coords = queries, .keys = video_only});
    const auto& video_samples = oracle.at("sample_video").at("samples");
    for (const auto i : {0, 12}) {
        const auto sample = selected.next().get();
        assert(sample && sample->key == "sample_video" &&
               sample->coord == timestamp(video_samples.at(i)));
        check_video(sample->value, video_samples.at(i).at("marker").get<int>());
    }
    assert(!selected.next().get());

    // Verify every persisted sample's timestamp through the Dataset API.
    // This also detects missing frames, duplicated samples and lost VFR timing.
    std::map<std::string, std::vector<Timestamp>> observed;
    auto range = reader->read_coords();
    while (auto sample = range.next().get()) {
        assert(sample->key == "sample_video" || sample->key == "sample_data");
        observed[sample->key].push_back(sample->coord);
    }
    std::size_t traversed = 0;
    for (const auto& name : {"sample_video", "sample_data"}) {
        std::vector<Timestamp> expected;
        for (const auto& sample : oracle.at(name).at("samples"))
            expected.push_back(timestamp(sample));
        assert(observed.at(name) == expected);
        traversed += expected.size();
    }
    assert(traversed == count);
    reader->close().get();
}

} // namespace

void test_main(int, char**) {
    const auto oracle = read_manifest();
    check_version("v1", oracle);
    check_version("v2", oracle);
}
