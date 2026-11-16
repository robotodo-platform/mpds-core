#include "mpds/container/mp4.hpp"
#include "mpds/dataset.hpp"
#include "mpds/datatypes/image.hpp"
#include "mpds/utils/io.hpp"

#include <jsoncons/json.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace mpds;

namespace {

using Json = jsoncons::ojson;

Timestamp timestamp(const Json& item) {
    const auto text = item.at("time").as<std::string>();
    const auto slash = text.find('/');
    assert(slash != std::string::npos);
    return {std::stoll(text.substr(0, slash)), std::stoll(text.substr(slash + 1))};
}

Json read_manifest() {
    std::ifstream file(std::string(MPDS_DATASET_FIXTURE_DIR) + "/dataset_expected.json");
    assert(file.good());
    return Json::parse(std::string(std::istreambuf_iterator<char>{file}, {}));
}

void check_video(const Value& value, int marker) {
    const auto& image = std::get<std::shared_ptr<const Image>>(value);
    assert(image && image->width() == 96 && image->height() == 64);
    assert(image->pixel_format() == PixelFormat::RGB24);
    const auto tensor = image->tensor();
    const auto& view = tensor.view();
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
    container::MP4Container mp4(std::make_shared<utils::DiskFile>(path));
    const auto tracks = mp4.tracks();
    assert(tracks.size() == 2);
    assert(tracks[0].kind == container::MP4Container::TrackKind::Data);
    assert(tracks[1].kind == container::MP4Container::TrackKind::Video);
    assert(tracks[0].timescale != tracks[1].timescale);
    assert(mp4.count_samples(0) == oracle.at("sample_data").at("samples").size());
    assert(mp4.count_samples(1) == oracle.at("sample_video").at("samples").size());
    assert(mp4.read(0, 0).config.has_value() == (version == "v2"));

    // VFR is part of the golden contract, not merely a generator option.
    const auto video_times = mp4.presentation_times(1);
    assert(video_times.size() >= 20);
    assert(video_times[1] - video_times[0] != video_times[2] - video_times[1]);

    auto reader = Dataset::open(path).get();
    const auto& schema = reader->spec().columns;
    assert(schema.size() == 2);
    assert(schema.contains("sample_video") && schema.contains("sample_data"));
    assert(schema.at("sample_data") == DType{DataType::Object});
    const auto& video_spec = std::get<ImageSpec>(schema.at("sample_video"));
    assert(video_spec.pixel_format == PixelFormat::RGB24);

    std::size_t count = 0;
    for (const auto& sample : oracle.at("sample_data").at("samples").array_range()) {
        const auto t = timestamp(sample);
        const std::array<std::string, 1> names{"sample_data"};
        auto row = reader->read(t, std::span<const std::string>(names)).get();
        assert(row.size() == 1 && row.contains("sample_data"));
        assert(std::get<Object>(row.at("sample_data")) == sample.at("json"));
        ++count;
    }
    for (const auto& sample : oracle.at("sample_video").at("samples").array_range()) {
        const auto t = timestamp(sample);
        const std::array<std::string, 1> names{"sample_video"};
        auto row = reader->read(t, std::span<const std::string>(names)).get();
        assert(row.size() == 1 && row.contains("sample_video"));
        check_video(row.at("sample_video"), sample.at("marker").as<int>());
        ++count;
    }

    const auto at_start = timestamp(oracle.at("sample_video").at("samples").at(0));
    const auto simultaneous = reader->read(at_start).get();
    assert(simultaneous.size() == 2);
    assert(reader->read(Timestamp(1, 1000)).get().empty());
    assert(reader->read(Timestamp(31, 1000), {}, ReadMode::Previous).get().size() == 2);

    const std::array<Timestamp, 3> queries{
        timestamp(oracle.at("sample_video").at("samples").at(12)),
        at_start,
        timestamp(oracle.at("sample_video").at("samples").at(12)),
    };
    const std::array<std::string, 1> video_only{"sample_video"};
    const auto batch = reader->read_batch(queries, std::span<const std::string>(video_only)).get();
    assert(batch.size() == 3);
    const auto& video_samples = oracle.at("sample_video").at("samples");
    check_video(batch[0].at("sample_video"), video_samples.at(12).at("marker").as<int>());
    check_video(batch[1].at("sample_video"), video_samples.at(0).at("marker").as<int>());
    check_video(batch[2].at("sample_video"), video_samples.at(12).at("marker").as<int>());

    std::size_t traversed = 0;
    auto range = reader->read_range();
    while (auto sample = range.next().get()) {
        assert(sample->column == "sample_video" || sample->column == "sample_data");
        ++traversed;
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
